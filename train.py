from __future__ import annotations

import argparse
import csv
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from raicom_weather.data import (
    WeatherDataset,
    discover_csv_dataset,
    discover_folder_dataset,
    make_eval_transform,
    make_train_transform,
    stratified_split,
)
from raicom_weather.metrics import classification_metrics
from raicom_weather.models import ModelEMA, build_model
from raicom_weather.utils import count_trainable_parameters, resolve_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a four-class weather image classifier.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=str, help="Directory containing one subfolder per class.")
    source.add_argument("--csv", type=str, help="CSV file containing image path and label columns.")
    parser.add_argument("--image-root", type=str, default=".", help="Root for image paths in CSV mode.")
    parser.add_argument("--image-col", type=str, default="filename")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--model", choices=["efficientnet_b0", "mobilenet_v3_large", "resnet18"], default="efficientnet_b0")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=4, help="CPU threads used when training/evaluating on CPU.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--val-ratio", type=float, default=0.20, help="Set 0 to train on all data for a fixed number of epochs.")
    parser.add_argument("--label-smoothing", type=float, default=0.10)
    parser.add_argument("--class-weight", choices=["none", "inverse", "sqrt_inverse"], default="sqrt_inverse")
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="0 disables mixup; 0.2 is a reasonable experiment.")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", type=str, default="outputs/efficientnet_b0")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def compute_class_weights(labels: list[int], num_classes: int, mode: str) -> torch.Tensor | None:
    if mode == "none":
        return None
    counts = Counter(labels)
    values = []
    for class_idx in range(num_classes):
        count = max(1, counts.get(class_idx, 0))
        value = 1.0 / count if mode == "inverse" else 1.0 / math.sqrt(count)
        values.append(value)
    weights = torch.tensor(values, dtype=torch.float32)
    return weights / weights.mean()


def mixup_batch(images: torch.Tensor, targets: torch.Tensor, alpha: float):
    if alpha <= 0:
        return images, targets, targets, 1.0
    beta = torch.distributions.Beta(alpha, alpha)
    lam = float(beta.sample().item())
    permutation = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[permutation]
    return mixed, targets, targets[permutation], lam


def autocast_context(device: torch.device, enabled: bool):
    try:
        return torch.amp.autocast(device_type=device.type, enabled=enabled)
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(model, ema, loader, criterion, optimizer, scaler, device, amp_enabled, mixup_alpha):
    model.train()
    running_loss, seen = 0.0, 0
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        images, targets_a, targets_b, lam = mixup_batch(images, targets, mixup_alpha)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_enabled):
            logits = model(images)
            loss = lam * criterion(logits, targets_a) + (1.0 - lam) * criterion(logits, targets_b)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        seen += batch_size
    return running_loss / max(1, seen)


@torch.inference_mode()
def evaluate(model, loader, criterion, device, amp_enabled, num_classes):
    model.eval()
    running_loss, seen = 0.0, 0
    y_true, y_pred = [], []
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)
        predictions = logits.argmax(dim=1)
        y_true.extend(targets.cpu().tolist())
        y_pred.extend(predictions.cpu().tolist())
        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        seen += batch_size
    return running_loss / max(1, seen), classification_metrics(y_true, y_pred, num_classes)


def make_loader(dataset, batch_size, workers, shuffle, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
        drop_last=False,
    )


def save_checkpoint(path, model, args, class_names, epoch, metric=None):
    checkpoint = {
        "format_version": 1,
        "model_name": args.model,
        "num_classes": len(class_names),
        "class_names": class_names,
        "image_size": args.image_size,
        "epoch": epoch,
        "macro_f1": None if metric is None else metric.macro_f1,
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, path)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    if device.type == "cpu" and args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.csv:
        samples, class_names = discover_csv_dataset(args.csv, args.image_root, args.image_col, args.label_col)
    else:
        samples, class_names = discover_folder_dataset(args.data_dir)

    if len(class_names) != 4:
        print(f"[WARNING] The official task has four classes, but this dataset has {len(class_names)} classes: {class_names}")
    labels = [label for _, label in samples]
    print(f"Device: {device}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Images: {len(samples)}")

    if args.val_ratio > 0:
        train_indices, val_indices = stratified_split(labels, args.val_ratio, args.seed)
        train_samples = [samples[i] for i in train_indices]
        val_samples = [samples[i] for i in val_indices]
    else:
        train_samples, val_samples = samples, []

    train_dataset = WeatherDataset(train_samples, make_train_transform(args.image_size))
    train_loader = make_loader(train_dataset, args.batch_size, args.workers, True, device)
    val_loader = None
    if val_samples:
        val_dataset = WeatherDataset(val_samples, make_eval_transform(args.image_size))
        val_loader = make_loader(val_dataset, args.batch_size, args.workers, False, device)

    model = build_model(args.model, len(class_names), pretrained=not args.no_pretrained).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01)
    class_weights = compute_class_weights([label for _, label in train_samples], len(class_names), args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)
        print(f"Class weights: {[round(float(x), 4) for x in class_weights.cpu()]}")
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
    amp_enabled = device.type == "cuda" and not args.no_amp
    scaler = make_grad_scaler(device, amp_enabled)

    save_json(vars(args), output_dir / "config.json")
    save_json({"class_names": class_names}, output_dir / "classes.json")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    print(f"Train/validation: {len(train_samples)}/{len(val_samples)}")

    history_path = output_dir / "history.csv"
    best_f1, best_epoch, epochs_without_improvement = -1.0, 0, 0
    start = time.perf_counter()
    with history_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "lr", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"])
        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model, ema, train_loader, criterion, optimizer, scaler, device, amp_enabled, args.mixup_alpha
            )
            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]

            if val_loader is None:
                save_checkpoint(output_dir / "final.pt", ema.module, args, class_names, epoch)
                writer.writerow([epoch, lr, train_loss, "", "", ""])
                f.flush()
                print(f"Epoch {epoch:03d}/{args.epochs}: train_loss={train_loss:.5f}, lr={lr:.2e}")
                continue

            val_loss, metrics = evaluate(ema.module, val_loader, criterion, device, amp_enabled, len(class_names))
            writer.writerow([epoch, lr, train_loss, val_loss, metrics.accuracy, metrics.macro_f1])
            f.flush()
            save_checkpoint(output_dir / "last.pt", ema.module, args, class_names, epoch, metrics)
            print(
                f"Epoch {epoch:03d}/{args.epochs}: train_loss={train_loss:.5f}, "
                f"val_loss={val_loss:.5f}, acc={metrics.accuracy:.5f}, macro_f1={metrics.macro_f1:.5f}"
            )

            if metrics.macro_f1 > best_f1 + 1e-6:
                best_f1 = metrics.macro_f1
                best_epoch = epoch
                epochs_without_improvement = 0
                save_checkpoint(output_dir / "best.pt", ema.module, args, class_names, epoch, metrics)
                save_json(metrics.to_dict(class_names), output_dir / "best_metrics.json")
            else:
                epochs_without_improvement += 1
                if args.patience > 0 and epochs_without_improvement >= args.patience:
                    print(f"Early stopping: no macro-F1 improvement for {args.patience} epochs.")
                    break

    elapsed = time.perf_counter() - start
    if val_loader is None:
        print(f"Full-data training complete. Final checkpoint: {output_dir / 'final.pt'}")
    else:
        print(f"Best validation macro-F1: {best_f1:.6f} at epoch {best_epoch}")
        print(f"Best checkpoint: {output_dir / 'best.pt'}")
    print(f"Elapsed: {elapsed / 60:.2f} min")


if __name__ == "__main__":
    main()

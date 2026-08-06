import argparse
import csv
import math
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from raicom_weather.data import (
    WeatherDataset,
    discover_csv_dataset,
    discover_folder_dataset,
    grouped_stratified_split,
    group_samples_by_hash,
    image_sha256,
    make_eval_transform,
    make_train_transform,
    remove_conflicting_duplicate_groups,
)
from raicom_weather.metrics import classification_metrics
from raicom_weather.models import ModelEMA, build_model
from raicom_weather.utils import count_trainable_parameters, resolve_device, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or fine-tune a four-class weather image classifier."
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--data-dir",
        type=str,
        help="Directory containing one subfolder per class.",
    )
    source.add_argument(
        "--csv",
        type=str,
        help="CSV file containing image path and label columns.",
    )

    parser.add_argument("--image-root", type=str, default=".")
    parser.add_argument("--image-col", type=str, default="filename")
    parser.add_argument("--label-col", type=str, default="label")

    parser.add_argument(
        "--model",
        choices=["efficientnet_b0", "mobilenet_v3_large", "resnet18"],
        default="efficientnet_b0",
    )
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=4,
        help="CPU threads used when training/evaluating on CPU.",
    )

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--scheduler-epochs",
        type=int,
        default=None,
        help="Cosine scheduler period. Defaults to --epochs.",
    )

    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Set 0 to train on all usable data.",
    )
    parser.add_argument("--label-smoothing", type=float, default=0.10)
    parser.add_argument(
        "--class-weight",
        choices=["none", "inverse", "sqrt_inverse"],
        default="sqrt_inverse",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=0.0,
        help="0 disables MixUp.",
    )
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--patience", type=int, default=8)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/efficientnet_b0",
    )

    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")

    parser.add_argument(
        "--init-checkpoint",
        type=str,
        default=None,
        help=(
            "Initialize the model from an existing project checkpoint. "
            "The checkpoint model, class count and class order must match."
        ),
    )
    parser.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="Save epoch_001.pt, epoch_002.pt, ... for later comparison.",
    )

    return parser.parse_args()


def compute_class_weights(
    labels: list[int],
    num_classes: int,
    mode: str,
) -> torch.Tensor | None:
    if mode == "none":
        return None

    counts = Counter(labels)
    values = []

    for class_idx in range(num_classes):
        count = max(1, counts.get(class_idx, 0))
        if mode == "inverse":
            value = 1.0 / count
        else:
            value = 1.0 / math.sqrt(count)
        values.append(value)

    weights = torch.tensor(values, dtype=torch.float32)
    return weights / weights.mean()


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
):
    if alpha <= 0:
        return images, targets, targets, 1.0

    beta = torch.distributions.Beta(alpha, alpha)
    lam = float(beta.sample().item())
    permutation = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[permutation]

    return mixed, targets, targets[permutation], lam


def autocast_context(device: torch.device, enabled: bool):
    try:
        return torch.amp.autocast(
            device_type=device.type,
            enabled=enabled,
        )
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=enabled)


def make_grad_scaler(device: torch.device, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def load_torch_file(path: str | Path):
    """
    Load checkpoints on both older and newer PyTorch versions.
    """
    try:
        return torch.load(
            str(path),
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def initialize_from_checkpoint(
    model: nn.Module,
    checkpoint_path: str | Path,
    args: argparse.Namespace,
    class_names: list[str],
) -> dict:
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Initial checkpoint does not exist: {checkpoint_path}"
        )

    checkpoint = load_torch_file(checkpoint_path)

    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError(
            "The initial checkpoint must be a project checkpoint containing "
            "a 'state_dict' field."
        )

    saved_model_name = checkpoint.get("model_name")
    if saved_model_name is not None and saved_model_name != args.model:
        raise ValueError(
            f"Model mismatch: checkpoint uses {saved_model_name!r}, "
            f"but --model is {args.model!r}."
        )

    saved_num_classes = checkpoint.get("num_classes")
    if saved_num_classes is not None and int(saved_num_classes) != len(class_names):
        raise ValueError(
            f"Class-count mismatch: checkpoint has {saved_num_classes}, "
            f"but current data has {len(class_names)}."
        )

    saved_class_names = checkpoint.get("class_names")
    if saved_class_names is not None:
        saved_class_names = list(saved_class_names)
        if saved_class_names != list(class_names):
            raise ValueError(
                "Class-order mismatch.\n"
                f"Checkpoint: {saved_class_names}\n"
                f"Current data: {class_names}"
            )

    saved_image_size = checkpoint.get("image_size")
    if saved_image_size is not None and int(saved_image_size) != args.image_size:
        print(
            f"[WARNING] Checkpoint image_size={saved_image_size}, "
            f"current --image-size={args.image_size}."
        )

    model.load_state_dict(checkpoint["state_dict"], strict=True)

    print(f"Initialized model from: {checkpoint_path}")
    if checkpoint.get("epoch") is not None:
        print(f"Source checkpoint epoch: {checkpoint['epoch']}")
    if checkpoint.get("macro_f1") is not None:
        print(f"Source checkpoint macro-F1: {checkpoint['macro_f1']}")

    return checkpoint


def train_one_epoch(
    model,
    ema,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    amp_enabled,
    mixup_alpha,
):
    model.train()
    running_loss = 0.0
    seen = 0

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        images, targets_a, targets_b, lam = mixup_batch(
            images,
            targets,
            mixup_alpha,
        )

        optimizer.zero_grad(set_to_none=True)

        with autocast_context(device, amp_enabled):
            logits = model(images)
            loss = (
                lam * criterion(logits, targets_a)
                + (1.0 - lam) * criterion(logits, targets_b)
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)

        batch_size = images.size(0)
        running_loss += float(loss.item()) * batch_size
        seen += batch_size

    return running_loss / max(1, seen)


@torch.inference_mode()
def evaluate(
    model,
    loader,
    criterion,
    device,
    amp_enabled,
    num_classes,
):
    model.eval()
    running_loss = 0.0
    seen = 0
    y_true = []
    y_pred = []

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

    metrics = classification_metrics(
        y_true,
        y_pred,
        num_classes,
    )
    return running_loss / max(1, seen), metrics


def make_loader(
    dataset,
    batch_size,
    workers,
    shuffle,
    device,
):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(workers > 0),
        drop_last=False,
    )


def save_checkpoint(
    path,
    model,
    args,
    class_names,
    epoch,
    metric=None,
):
    checkpoint = {
        "format_version": 2,
        "model_name": args.model,
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "image_size": args.image_size,
        "epoch": epoch,
        "macro_f1": None if metric is None else metric.macro_f1,
        "state_dict": model.state_dict(),
        "init_checkpoint": args.init_checkpoint,
    }
    torch.save(checkpoint, path)


def print_duplicate_summary(samples):
    groups = group_samples_by_hash(samples)
    duplicate_groups = [
        group
        for group in groups
        if len(group) > 1
    ]
    duplicate_images = sum(
        len(group)
        for group in duplicate_groups
    )

    print(f"Unique image contents: {len(groups)}")
    print(f"Exact duplicate groups: {len(duplicate_groups)}")
    print(f"Images inside duplicate groups: {duplicate_images}")


def verify_no_duplicate_leakage(
    train_samples,
    val_samples,
):
    combined_samples = list(train_samples) + list(val_samples)
    split_boundary = len(train_samples)

    for group in group_samples_by_hash(combined_samples):
        in_train = any(
            index < split_boundary
            for index in group
        )
        in_val = any(
            index >= split_boundary
            for index in group
        )

        if in_train and in_val:
            leaked_paths = [
                str(combined_samples[index][0])
                for index in group
            ]
            raise RuntimeError(
                "Duplicate leakage detected between training and "
                "validation splits:\n"
                + "\n".join(leaked_paths)
            )


def save_split_manifest(
    output_path: Path,
    train_samples,
    val_samples,
    class_names,
):
    """
    Save the exact split so every checkpoint can be evaluated on the same
    validation images.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "split",
                "path",
                "label",
                "class_name",
                "sha256",
            ],
        )
        writer.writeheader()

        for split_name, samples in (
            ("train", train_samples),
            ("val", val_samples),
        ):
            for path, label in samples:
                writer.writerow(
                    {
                        "split": split_name,
                        "path": str(path),
                        "label": int(label),
                        "class_name": class_names[int(label)],
                        "sha256": image_sha256(path),
                    }
                )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than 0.")

    if args.scheduler_epochs is not None and args.scheduler_epochs <= 0:
        raise ValueError("--scheduler-epochs must be greater than 0.")

    device = resolve_device(args.device)

    if device.type == "cpu" and args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.csv:
        samples, class_names = discover_csv_dataset(
            args.csv,
            args.image_root,
            args.image_col,
            args.label_col,
        )
    else:
        samples, class_names = discover_folder_dataset(
            args.data_dir
        )

    raw_samples = list(samples)
    samples, conflict_groups = remove_conflicting_duplicate_groups(
        raw_samples
    )

    if conflict_groups:
        removed_count = sum(
            len(group)
            for group in conflict_groups
        )
        print(
            f"[WARNING] Removed {removed_count} image(s) from "
            f"{len(conflict_groups)} conflicting exact-duplicate group(s)."
        )

        for group_number, group in enumerate(
            conflict_groups,
            start=1,
        ):
            print(
                f"Conflicting duplicate group {group_number}:"
            )
            for index in group:
                path, label = raw_samples[index]
                print(
                    f"  {path} -> {class_names[label]}"
                )

    if len(class_names) != 4:
        print(
            "[WARNING] The official task has four classes, "
            f"but this dataset has {len(class_names)} classes: "
            f"{class_names}"
        )

    print(f"Device: {device}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Raw images: {len(raw_samples)}")
    print(f"Usable images: {len(samples)}")
    print_duplicate_summary(samples)

    if args.val_ratio > 0:
        train_indices, val_indices = grouped_stratified_split(
            samples,
            args.val_ratio,
            args.seed,
        )
        train_samples = [
            samples[index]
            for index in train_indices
        ]
        val_samples = [
            samples[index]
            for index in val_indices
        ]

        verify_no_duplicate_leakage(
            train_samples,
            val_samples,
        )
        print("Duplicate leakage check: passed")
    else:
        train_samples = list(samples)
        val_samples = []

    save_split_manifest(
        output_dir / "split_manifest.csv",
        train_samples,
        val_samples,
        class_names,
    )
    print(
        f"Split manifest: {output_dir / 'split_manifest.csv'}"
    )

    train_dataset = WeatherDataset(
        train_samples,
        make_train_transform(args.image_size),
    )
    train_loader = make_loader(
        train_dataset,
        args.batch_size,
        args.workers,
        True,
        device,
    )

    val_loader = None
    if val_samples:
        val_dataset = WeatherDataset(
            val_samples,
            make_eval_transform(args.image_size),
        )
        val_loader = make_loader(
            val_dataset,
            args.batch_size,
            args.workers,
            False,
            device,
        )

    model = build_model(
        args.model,
        len(class_names),
        pretrained=(
            not args.no_pretrained
            and args.init_checkpoint is None
        ),
    )

    if args.init_checkpoint is not None:
        initialize_from_checkpoint(
            model,
            args.init_checkpoint,
            args,
            class_names,
        )

    model = model.to(device)

    # EMA must be created after checkpoint initialization so its starting
    # weights are exactly the same as the old model.
    ema = ModelEMA(
        model,
        decay=args.ema_decay,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler_epochs = (
        args.scheduler_epochs
        if args.scheduler_epochs is not None
        else args.epochs
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, scheduler_epochs),
        eta_min=args.lr * 0.01,
    )

    class_weights = compute_class_weights(
        [label for _, label in train_samples],
        len(class_names),
        args.class_weight,
    )
    if class_weights is not None:
        class_weights = class_weights.to(device)
        print(
            "Class weights: "
            f"{[round(float(x), 4) for x in class_weights.cpu()]}"
        )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=args.label_smoothing,
    )

    amp_enabled = (
        device.type == "cuda"
        and not args.no_amp
    )
    scaler = make_grad_scaler(
        device,
        amp_enabled,
    )

    save_json(
        vars(args),
        output_dir / "config.json",
    )
    save_json(
        {"class_names": class_names},
        output_dir / "classes.json",
    )

    print(
        f"Trainable parameters: "
        f"{count_trainable_parameters(model):,}"
    )
    print(
        f"Train/validation: "
        f"{len(train_samples)}/{len(val_samples)}"
    )
    print(
        f"Learning rate: {args.lr:.2e}"
    )
    print(
        f"Scheduler period: {scheduler_epochs} epoch(s)"
    )

    history_path = output_dir / "history.csv"
    best_f1 = -1.0
    best_epoch = -1
    epochs_without_improvement = 0
    start = time.perf_counter()

    with history_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "epoch",
                "lr",
                "train_loss",
                "val_loss",
                "val_accuracy",
                "val_macro_f1",
            ]
        )

        # For fine-tuning, evaluate and save the unmodified source model as
        # epoch 0. This prevents fine-tuning from silently replacing a better
        # initial model.
        if args.init_checkpoint is not None and val_loader is not None:
            initial_val_loss, initial_metrics = evaluate(
                ema.module,
                val_loader,
                criterion,
                device,
                amp_enabled,
                len(class_names),
            )

            writer.writerow(
                [
                    0,
                    optimizer.param_groups[0]["lr"],
                    "",
                    initial_val_loss,
                    initial_metrics.accuracy,
                    initial_metrics.macro_f1,
                ]
            )
            file.flush()

            save_checkpoint(
                output_dir / "initial.pt",
                ema.module,
                args,
                class_names,
                0,
                initial_metrics,
            )
            save_json(
                initial_metrics.to_dict(class_names),
                output_dir / "initial_metrics.json",
            )

            best_f1 = initial_metrics.macro_f1
            best_epoch = 0

            save_checkpoint(
                output_dir / "best.pt",
                ema.module,
                args,
                class_names,
                0,
                initial_metrics,
            )
            save_json(
                initial_metrics.to_dict(class_names),
                output_dir / "best_metrics.json",
            )

            print(
                "Epoch 000 initial: "
                f"val_loss={initial_val_loss:.5f}, "
                f"acc={initial_metrics.accuracy:.5f}, "
                f"macro_f1={initial_metrics.macro_f1:.5f}"
            )

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model,
                ema,
                train_loader,
                criterion,
                optimizer,
                scaler,
                device,
                amp_enabled,
                args.mixup_alpha,
            )

            scheduler.step()
            lr = optimizer.param_groups[0]["lr"]

            if val_loader is None:
                save_checkpoint(
                    output_dir / "final.pt",
                    ema.module,
                    args,
                    class_names,
                    epoch,
                )

                if args.save_every_epoch:
                    save_checkpoint(
                        output_dir / f"epoch_{epoch:03d}.pt",
                        ema.module,
                        args,
                        class_names,
                        epoch,
                    )

                writer.writerow(
                    [epoch, lr, train_loss, "", "", ""]
                )
                file.flush()

                print(
                    f"Epoch {epoch:03d}/{args.epochs}: "
                    f"train_loss={train_loss:.5f}, "
                    f"lr={lr:.2e}"
                )
                continue

            val_loss, metrics = evaluate(
                ema.module,
                val_loader,
                criterion,
                device,
                amp_enabled,
                len(class_names),
            )

            writer.writerow(
                [
                    epoch,
                    lr,
                    train_loss,
                    val_loss,
                    metrics.accuracy,
                    metrics.macro_f1,
                ]
            )
            file.flush()

            save_checkpoint(
                output_dir / "last.pt",
                ema.module,
                args,
                class_names,
                epoch,
                metrics,
            )

            if args.save_every_epoch:
                save_checkpoint(
                    output_dir / f"epoch_{epoch:03d}.pt",
                    ema.module,
                    args,
                    class_names,
                    epoch,
                    metrics,
                )

            print(
                f"Epoch {epoch:03d}/{args.epochs}: "
                f"train_loss={train_loss:.5f}, "
                f"val_loss={val_loss:.5f}, "
                f"acc={metrics.accuracy:.5f}, "
                f"macro_f1={metrics.macro_f1:.5f}, "
                f"lr={lr:.2e}"
            )

            if metrics.macro_f1 > best_f1 + 1e-6:
                best_f1 = metrics.macro_f1
                best_epoch = epoch
                epochs_without_improvement = 0

                save_checkpoint(
                    output_dir / "best.pt",
                    ema.module,
                    args,
                    class_names,
                    epoch,
                    metrics,
                )
                save_json(
                    metrics.to_dict(class_names),
                    output_dir / "best_metrics.json",
                )
            else:
                epochs_without_improvement += 1

                if (
                    args.patience > 0
                    and epochs_without_improvement >= args.patience
                ):
                    print(
                        "Early stopping: no macro-F1 improvement "
                        f"for {args.patience} epoch(s)."
                    )
                    break

    elapsed = time.perf_counter() - start

    if val_loader is None:
        print(
            "Full-data training complete. "
            f"Final checkpoint: {output_dir / 'final.pt'}"
        )
    else:
        print(
            f"Best validation macro-F1: "
            f"{best_f1:.6f} at epoch {best_epoch}"
        )
        print(
            f"Best checkpoint: {output_dir / 'best.pt'}"
        )

    print(
        f"Elapsed: {elapsed / 60:.2f} min"
    )


if __name__ == "__main__":
    main()

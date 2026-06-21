from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from raicom_weather.data import PredictionDataset, discover_prediction_images, make_eval_transform
from raicom_weather.models import build_model
from raicom_weather.utils import resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description="Batch inference for the RAICOM weather classifier.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-csv", default="submission.csv")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4, help="CPU inference threads; tune this on the scoring machine.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--output-label", choices=["class_name", "class_index"], default="class_name")
    parser.add_argument("--path-mode", choices=["name", "relative", "absolute"], default="name")
    parser.add_argument("--image-column", default="filename")
    parser.add_argument("--label-column", default="label")
    parser.add_argument("--save-probabilities", action="store_true")
    parser.add_argument("--tta-hflip", action="store_true", help="Average original and horizontal-flip predictions; doubles inference compute.")
    return parser.parse_args()


def load_checkpoint(path: str, device: torch.device):
    checkpoint = torch.load(path, map_location=device)
    required = {"model_name", "num_classes", "class_names", "image_size", "state_dict"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Checkpoint is missing keys: {sorted(missing)}")
    model = build_model(checkpoint["model_name"], checkpoint["num_classes"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.to(device).eval(), checkpoint


def format_path(path: Path, root: Path, mode: str) -> str:
    if mode == "absolute":
        return str(path.resolve())
    if mode == "relative":
        return str(path.relative_to(root))
    return path.name


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device)
    input_root = Path(args.input_dir)
    image_paths = discover_prediction_images(input_root)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    dataset = PredictionDataset(image_paths, make_eval_transform(int(checkpoint["image_size"])), input_root)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
    )

    rows = []
    class_names = list(checkpoint["class_names"])
    start = time.perf_counter()
    with torch.inference_mode():
        for images, paths in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            if args.tta_hflip:
                flipped_logits = model(torch.flip(images, dims=[3]))
                logits = (logits + flipped_logits) * 0.5
            probabilities = torch.softmax(logits, dim=1)
            predictions = probabilities.argmax(dim=1).cpu().tolist()
            probabilities = probabilities.cpu().tolist()
            for raw_path, prediction, probs in zip(paths, predictions, probabilities):
                path = Path(raw_path)
                label = class_names[prediction] if args.output_label == "class_name" else prediction
                row = {
                    args.image_column: format_path(path, input_root, args.path_mode),
                    args.label_column: label,
                }
                if args.save_probabilities:
                    for i, name in enumerate(class_names):
                        row[f"prob_{name}"] = f"{probs[i]:.8f}"
                rows.append(row)

    elapsed = time.perf_counter() - start
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Predicted {len(rows)} images in {elapsed:.3f} s ({elapsed / len(rows):.6f} s/image).")
    print(f"Saved: {output_path}")
    print(f"Class order: {class_names}")


if __name__ == "__main__":
    main()

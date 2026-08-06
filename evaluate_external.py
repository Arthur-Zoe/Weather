import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from predict import load_checkpoint
from raicom_weather.data import WeatherDataset, is_image_file, make_eval_transform
from raicom_weather.metrics import classification_metrics
from raicom_weather.utils import resolve_device, save_json


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint on a labeled external weather dataset."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args()


def discover_labeled_external(
    data_dir: str | Path,
    class_names: list[str],
) -> list[tuple[Path, int]]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"External dataset does not exist: {data_dir}")

    samples = []
    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing external class directory: {class_dir}"
            )

        class_paths = sorted(
            path
            for path in class_dir.rglob("*")
            if is_image_file(path)
        )
        if not class_paths:
            raise ValueError(f"No images found under {class_dir}")

        samples.extend(
            (path, label)
            for path in class_paths
        )

    if not samples:
        raise ValueError(f"No supported images found under {data_dir}")

    return samples


@torch.inference_mode()
def run_evaluation(
    model,
    loader,
    device,
    num_classes,
):
    y_true = []
    y_pred = []

    for images, targets, _ in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        predictions = logits.argmax(dim=1)

        y_true.extend(targets.tolist())
        y_pred.extend(predictions.cpu().tolist())

    return classification_metrics(
        y_true,
        y_pred,
        num_classes,
    )


def print_metrics(metrics, class_names):
    print(f"Accuracy: {metrics.accuracy:.6f}")
    print(f"Macro-F1: {metrics.macro_f1:.6f}")
    print()
    print("Per-class metrics:")
    print(
        f"{'Class':<12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1':>12}"
        f"{'Support':>10}"
    )

    for index, class_name in enumerate(class_names):
        print(
            f"{class_name:<12}"
            f"{metrics.per_class_precision[index]:>12.6f}"
            f"{metrics.per_class_recall[index]:>12.6f}"
            f"{metrics.per_class_f1[index]:>12.6f}"
            f"{metrics.support[index]:>10d}"
        )

    print()
    print("Confusion matrix: rows=true, columns=predicted")
    print(
        f"{'true/pred':<12}"
        + "".join(
            f"{name:>10}"
            for name in class_names
        )
    )

    for row_name, row in zip(class_names, metrics.confusion_matrix):
        print(
            f"{row_name:<12}"
            + "".join(
                f"{value:>10d}"
                for value in row
            )
        )


def main():
    args = parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = resolve_device(args.device)
    model, checkpoint = load_checkpoint(
        args.checkpoint,
        device,
    )

    class_names = list(checkpoint["class_names"])
    samples = discover_labeled_external(
        args.data_dir,
        class_names,
    )

    dataset = WeatherDataset(
        samples,
        make_eval_transform(
            int(checkpoint["image_size"])
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        drop_last=False,
    )

    print(f"Device: {device}")
    print(f"Images: {len(samples)}")

    metrics = run_evaluation(
        model,
        loader,
        device,
        len(class_names),
    )

    print_metrics(
        metrics,
        class_names,
    )

    if args.output:
        output_path = Path(args.output)
        save_json(
            metrics.to_dict(class_names),
            output_path,
        )
        print()
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()

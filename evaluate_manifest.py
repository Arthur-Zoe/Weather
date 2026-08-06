import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from predict import load_checkpoint
from raicom_weather.data import WeatherDataset, make_eval_transform
from raicom_weather.metrics import classification_metrics
from raicom_weather.utils import resolve_device, save_json


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a checkpoint on an exact train/validation split "
            "recorded by train.py."
        )
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="val",
    )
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


def read_manifest(
    manifest_path: str | Path,
    requested_split: str,
    checkpoint_class_names: list[str],
):
    manifest_path = Path(manifest_path)

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest does not exist: {manifest_path}"
        )

    samples = []

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        reader = csv.DictReader(file)

        required_columns = {
            "split",
            "path",
            "label",
            "class_name",
        }
        missing = required_columns.difference(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing)}"
            )

        for row in reader:
            if (
                requested_split != "all"
                and row["split"] != requested_split
            ):
                continue

            path = Path(row["path"])
            label = int(row["label"])
            class_name = row["class_name"]

            if not path.exists():
                raise FileNotFoundError(
                    f"Image listed in manifest does not exist: {path}"
                )

            if not 0 <= label < len(checkpoint_class_names):
                raise ValueError(
                    f"Invalid label {label} for image {path}"
                )

            expected_name = checkpoint_class_names[label]
            if class_name != expected_name:
                raise ValueError(
                    "Manifest class order does not match checkpoint.\n"
                    f"Image: {path}\n"
                    f"Manifest: label={label}, class={class_name}\n"
                    f"Checkpoint expects: {expected_name}"
                )

            samples.append((path, label))

    if not samples:
        raise ValueError(
            f"No rows found for split={requested_split!r}."
        )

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
    print("各类别指标：")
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
    print("混淆矩阵：行=真实类别，列=预测类别")
    print(
        f"{'true/pred':<12}"
        + "".join(
            f"{name:>10}"
            for name in class_names
        )
    )

    for row_name, row in zip(
        class_names,
        metrics.confusion_matrix,
    ):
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
    samples = read_manifest(
        args.manifest,
        args.split,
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
    print(f"Split: {args.split}")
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
        print(f"结果已保存：{output_path}")


if __name__ == "__main__":
    main()

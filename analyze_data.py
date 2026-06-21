from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from raicom_weather.data import discover_csv_dataset, discover_folder_dataset
from raicom_weather.utils import save_json


def main():
    parser = argparse.ArgumentParser(description="Inspect class counts, image sizes and damaged files.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir")
    source.add_argument("--csv")
    parser.add_argument("--image-root", default=".")
    parser.add_argument("--image-col", default="filename")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--output-dir", default="outputs/data_analysis")
    args = parser.parse_args()

    if args.csv:
        samples, class_names = discover_csv_dataset(args.csv, args.image_root, args.image_col, args.label_col)
    else:
        samples, class_names = discover_folder_dataset(args.data_dir)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter(label for _, label in samples)
    sizes = defaultdict(list)
    damaged = []
    rows = []
    for path, label in samples:
        try:
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
            sizes[label].append((width, height))
            rows.append([str(path), class_names[label], width, height, width / max(1, height), mode])
        except Exception as exc:
            damaged.append({"path": str(path), "error": repr(exc)})

    with (output_dir / "images.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "class", "width", "height", "aspect_ratio", "mode"])
        writer.writerows(rows)

    summary = {"total_images": len(samples), "damaged_images": damaged, "classes": {}}
    for i, name in enumerate(class_names):
        class_sizes = sizes[i]
        widths = [x[0] for x in class_sizes]
        heights = [x[1] for x in class_sizes]
        summary["classes"][name] = {
            "count": counts[i],
            "min_width": min(widths) if widths else None,
            "max_width": max(widths) if widths else None,
            "min_height": min(heights) if heights else None,
            "max_height": max(heights) if heights else None,
        }
    save_json(summary, output_dir / "summary.json")
    print(f"Saved analysis to: {output_dir}")
    print(summary)


if __name__ == "__main__":
    main()

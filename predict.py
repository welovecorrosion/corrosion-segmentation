"""Batch corrosion segmentation CLI using corrosion.core."""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from corrosion.core import ACCURATE, FAST, analyze

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_CHOICES = {
    "lite": FAST,
    "basic": ACCURATE,
    "auto": "auto",
}
CSV_COLUMNS = ["filename", "model", "detections", "corroded_area_pct", "severity"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run corrosion segmentation on a folder of images and export a CSV."
    )
    parser.add_argument("--input", required=True, type=Path, help="Folder containing images.")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES.keys(),
        default="auto",
        help="Model to run: lite, basic, or auto (default: auto).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.2,
        help="Confidence threshold (default: 0.2).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results.csv"),
        help="Output CSV path (default: results.csv).",
    )
    parser.add_argument(
        "--save-images",
        type=Path,
        default=None,
        help="Optional folder to save annotated images.",
    )
    return parser.parse_args()


def collect_images(folder: Path) -> list[Path]:
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def main() -> None:
    args = parse_args()
    if not args.input.is_dir():
        raise SystemExit(f"Input folder not found: {args.input}")

    images = collect_images(args.input)
    if not images:
        raise SystemExit(f"No supported images found in: {args.input}")

    if args.save_images is not None:
        args.save_images.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    model_name = MODEL_CHOICES[args.model]
    rows = []
    for image_path in images:
        with Image.open(image_path) as img:
            image_rgb = np.array(img.convert("RGB"))

        result = analyze(image_rgb, model_name=model_name, conf=args.conf)
        rows.append(
            {
                "filename": image_path.name,
                "model": result["model"],
                "detections": len(result["detections"]),
                "corroded_area_pct": result["corroded_area_pct"],
                "severity": result.get("severity", ""),
            }
        )

        if args.save_images is not None:
            annotated = np.ascontiguousarray(result["annotated"])
            Image.fromarray(annotated).save(args.save_images / image_path.name)

    with args.out.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Processed {len(rows)} image(s). Results saved to {args.out}")
    if args.save_images is not None:
        print(f"Annotated images saved to {args.save_images}")


if __name__ == "__main__":
    main()
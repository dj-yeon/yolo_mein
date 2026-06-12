from __future__ import annotations

import argparse
import shutil
from pathlib import Path


SPLITS = {
    "train": "VisDrone2019-DET-train",
    "val": "VisDrone2019-DET-val",
    "test": "VisDrone2019-DET-test-dev",
}


def _link_or_copy(source: Path, destination: Path, copy_images: bool) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    if copy_images:
        shutil.copy2(source, destination)
    else:
        destination.symlink_to(source.resolve())


def convert_annotation(annotation: Path, image_width: int, image_height: int) -> list[str]:
    labels: list[str] = []
    for raw in annotation.read_text(encoding="utf-8-sig").splitlines():
        if not raw.strip():
            continue
        values = [int(float(value)) for value in raw.split(",")[:8]]
        x, y, width, height, score, category, _, _ = values
        if score == 0 or category < 1 or category > 10 or width <= 0 or height <= 0:
            continue
        x1 = min(max(x, 0), image_width)
        y1 = min(max(y, 0), image_height)
        x2 = min(max(x + width, 0), image_width)
        y2 = min(max(y + height, 0), image_height)
        clipped_width = x2 - x1
        clipped_height = y2 - y1
        if clipped_width <= 0 or clipped_height <= 0:
            continue
        center_x = (x1 + x2) / 2 / image_width
        center_y = (y1 + y2) / 2 / image_height
        norm_width = clipped_width / image_width
        norm_height = clipped_height / image_height
        labels.append(
            f"{category - 1} {center_x:.8f} {center_y:.8f} "
            f"{norm_width:.8f} {norm_height:.8f}"
        )
    return labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw VisDrone DET annotations to YOLO format")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--copy-images", action="store_true")
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()

    try:
        from PIL import Image
    except ImportError as error:
        raise SystemExit("Pillow is required; install the project dependencies first") from error

    splits = ["train", "val"] + (["test"] if args.include_test else [])
    for split in splits:
        raw_root = args.source / SPLITS[split]
        images = raw_root / "images"
        annotations = raw_root / "annotations"
        if not images.exists():
            raise FileNotFoundError(images)
        converted = 0
        for image_path in sorted(images.iterdir()):
            if not image_path.is_file():
                continue
            destination_image = args.output / "images" / split / image_path.name
            _link_or_copy(image_path, destination_image, args.copy_images)
            label_path = args.output / "labels" / split / f"{image_path.stem}.txt"
            label_path.parent.mkdir(parents=True, exist_ok=True)
            annotation_path = annotations / f"{image_path.stem}.txt"
            labels: list[str] = []
            if annotation_path.exists():
                with Image.open(image_path) as image:
                    labels = convert_annotation(annotation_path, image.width, image.height)
            label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="ascii")
            converted += 1
        print(f"{split}: converted {converted} images")
    print(f"Set VISDRONE_ROOT={args.output.resolve()}")


if __name__ == "__main__":
    main()


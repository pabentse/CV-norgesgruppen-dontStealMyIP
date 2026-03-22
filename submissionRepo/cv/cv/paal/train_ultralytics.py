#!/usr/bin/env python3
"""Prepare a COCO dataset for Ultralytics YOLO and train a detector.

This script expects the *shelf-image COCO dataset* from the competition, not the
product-reference image pack. It will:

1. Load a COCO annotations file.
2. Randomly split images into train/val using an 85/15 split.
3. Convert COCO boxes to YOLO labels.
4. Build a generated Ultralytics dataset layout.
5. Train `yolo26m.pt` with the requested defaults.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from ultralytics import YOLO


DEFAULT_MODEL = "yolo26x.pt"
DEFAULT_IMGSZ = 2000
DEFAULT_BATCH = 4
DEFAULT_EPOCHS = 300
DEFAULT_SPLIT = 0.15
DEFAULT_SEED = 42
DEFAULT_DEVICE = "1"

ANNOTATION_CANDIDATES = (
    "annotations.json",
    "annotations/annotations.json",
    "coco/annotations.json",
    "instances.json",
)

IMAGE_ROOT_CANDIDATES = (
    "images",
    "imgs",
    "train",
    "shelf_images",
    "data",
    ".",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Randomly split a COCO dataset and train Ultralytics YOLO."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parent / "dataset",
        help="Root directory of the COCO shelf dataset.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="Optional explicit path to the COCO annotations JSON.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parent / "generated_yolo_dataset",
        help="Where to write the generated YOLO dataset.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=DEFAULT_SPLIT,
        help="Validation split fraction. 0.15 means 85/15 train/val.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed used for the train/val split.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ultralytics model checkpoint to train.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help="Training image size.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help="Batch size. Use -1 for Ultralytics autobatch.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--project",
        default="runs/ngd",
        help="Ultralytics output project directory.",
    )
    parser.add_argument(
        "--name",
        default="yolo26x_2000_85_15",
        help="Ultralytics run name.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Dataloader workers for training.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Ultralytics device string, for example '1', '0', or 'cpu'.",
    )
    parser.add_argument(
        "--copy-images",
        action="store_true",
        help="Copy images into the generated dataset instead of symlinking them.",
    )
    return parser.parse_args()


def ensure_valid_fraction(val_fraction: float) -> None:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1.")


def resolve_annotations_path(dataset_root: Path, explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        if explicit_path.exists():
            return explicit_path.resolve()
        raise FileNotFoundError(f"Annotations file does not exist: {explicit_path}")

    for candidate in ANNOTATION_CANDIDATES:
        candidate_path = dataset_root / candidate
        if candidate_path.exists():
            return candidate_path.resolve()

    raise FileNotFoundError(
        "Could not find a COCO annotations file. Expected one of: "
        + ", ".join(ANNOTATION_CANDIDATES)
        + f"\nCurrent dataset root: {dataset_root}"
        + "\nThe folder you pointed to looks like the product-image pack, not the "
        "COCO shelf dataset, if it only contains barcode-named product folders."
    )


def load_coco(annotations_path: Path) -> dict:
    with annotations_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_image_path(dataset_root: Path, file_name: str) -> Path:
    raw_path = Path(file_name)
    if raw_path.is_absolute() and raw_path.exists():
        return raw_path.resolve()

    candidate_paths = [dataset_root / raw_path]
    candidate_paths.extend(
        (dataset_root / root / raw_path) for root in IMAGE_ROOT_CANDIDATES
    )

    for candidate in candidate_paths:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Could not resolve image '{file_name}' under dataset root '{dataset_root}'."
    )


def split_image_ids(
    image_ids: List[int], val_fraction: float, seed: int
) -> Tuple[set[int], set[int]]:
    shuffled = list(image_ids)
    random.Random(seed).shuffle(shuffled)

    val_count = max(1, int(round(len(shuffled) * val_fraction)))
    if val_count >= len(shuffled):
        val_count = len(shuffled) - 1

    val_ids = set(shuffled[:val_count])
    train_ids = set(shuffled[val_count:])

    if not train_ids or not val_ids:
        raise ValueError(
            f"Split produced an empty subset: train={len(train_ids)}, val={len(val_ids)}"
        )

    return train_ids, val_ids


def convert_bbox_to_yolo(
    bbox: Iterable[float], image_width: float, image_height: float
) -> Tuple[float, float, float, float]:
    x, y, w, h = bbox
    x_center = (x + w / 2.0) / image_width
    y_center = (y + h / 2.0) / image_height
    width = w / image_width
    height = h / image_height
    return x_center, y_center, width, height


def link_or_copy(source: Path, destination: Path, copy_images: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        destination.unlink()

    if copy_images:
        shutil.copy2(source, destination)
        return

    try:
        destination.symlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def write_dataset_yaml(output_root: Path, class_names: List[str]) -> Path:
    yaml_path = output_root / "dataset.yaml"
    names_lines = "\n".join(
        f"  {idx}: {json.dumps(name, ensure_ascii=False)}"
        for idx, name in enumerate(class_names)
    )
    yaml_text = (
        f"path: {output_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"nc: {len(class_names)}\n"
        "names:\n"
        f"{names_lines}\n"
    )
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def build_yolo_dataset(
    coco: dict,
    dataset_root: Path,
    output_root: Path,
    val_fraction: float,
    seed: int,
    copy_images: bool,
) -> Tuple[Path, Dict[str, int]]:
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = coco.get("categories", [])

    if not images or not categories:
        raise ValueError(
            "COCO JSON must include non-empty 'images' and 'categories' arrays."
        )

    category_ids = sorted(category["id"] for category in categories)
    category_id_to_index = {
        category_id: idx for idx, category_id in enumerate(category_ids)
    }
    category_lookup = {category["id"]: category for category in categories}
    class_names = [category_lookup[category_id]["name"] for category_id in category_ids]

    image_by_id = {image["id"]: image for image in images}
    image_paths = {}
    for image in images:
        image_paths[image["id"]] = resolve_image_path(dataset_root, image["file_name"])

    annotations_by_image_id: Dict[int, List[dict]] = defaultdict(list)
    for annotation in annotations:
        if annotation.get("iscrowd", 0):
            continue
        image_id = annotation["image_id"]
        if image_id in image_by_id:
            annotations_by_image_id[image_id].append(annotation)

    train_ids, val_ids = split_image_ids(list(image_by_id), val_fraction, seed)

    if output_root.exists():
        shutil.rmtree(output_root)
    (output_root / "images/train").mkdir(parents=True, exist_ok=True)
    (output_root / "images/val").mkdir(parents=True, exist_ok=True)
    (output_root / "labels/train").mkdir(parents=True, exist_ok=True)
    (output_root / "labels/val").mkdir(parents=True, exist_ok=True)

    stats = {
        "train_images": 0,
        "val_images": 0,
        "train_annotations": 0,
        "val_annotations": 0,
        "classes": len(class_names),
    }

    for split_name, selected_ids in (("train", train_ids), ("val", val_ids)):
        for image_id in sorted(selected_ids):
            image = image_by_id[image_id]
            source_image_path = image_paths[image_id]
            destination_image_path = (
                output_root / "images" / split_name / source_image_path.name
            )
            label_path = output_root / "labels" / split_name / f"{source_image_path.stem}.txt"

            link_or_copy(source_image_path, destination_image_path, copy_images)

            yolo_lines: List[str] = []
            for annotation in annotations_by_image_id.get(image_id, []):
                category_id = annotation["category_id"]
                if category_id not in category_id_to_index:
                    continue

                x_center, y_center, width, height = convert_bbox_to_yolo(
                    annotation["bbox"],
                    float(image["width"]),
                    float(image["height"]),
                )
                yolo_lines.append(
                    f"{category_id_to_index[category_id]} "
                    f"{x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )

            label_path.write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )

            stats[f"{split_name}_images"] += 1
            stats[f"{split_name}_annotations"] += len(yolo_lines)

    yaml_path = write_dataset_yaml(output_root, class_names)
    return yaml_path, stats


def main() -> None:
    args = parse_args()
    ensure_valid_fraction(args.val_fraction)

    dataset_root = args.dataset_root.resolve()
    annotations_path = resolve_annotations_path(dataset_root, args.annotations)
    coco = load_coco(annotations_path)

    yaml_path, stats = build_yolo_dataset(
        coco=coco,
        dataset_root=dataset_root,
        output_root=args.output_root.resolve(),
        val_fraction=args.val_fraction,
        seed=args.seed,
        copy_images=args.copy_images,
    )

    print("Prepared Ultralytics dataset:")
    print(f"  dataset_root: {dataset_root}")
    print(f"  annotations:  {annotations_path}")
    print(f"  yaml:         {yaml_path}")
    print(f"  train_images: {stats['train_images']}")
    print(f"  val_images:   {stats['val_images']}")
    print(f"  train_boxes:  {stats['train_annotations']}")
    print(f"  val_boxes:    {stats['val_annotations']}")
    print(f"  classes:      {stats['classes']}")

    model = YOLO(args.model)
    train_kwargs = {
        "data": str(yaml_path),
        "imgsz": args.imgsz,
        "batch": args.batch,
        "epochs": args.epochs,
        "project": args.project,
        "name": args.name,
        "workers": args.workers,
        "seed": args.seed,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    model.train(**train_kwargs)


if __name__ == "__main__":
    main()

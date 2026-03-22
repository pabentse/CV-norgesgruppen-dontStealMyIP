#!/usr/bin/env python3
"""Prepare a single-class COCO dataset from the refined shelf set and train YOLO.

This collapses every annotated product category into a single detection class
named "product". The generated dataset is a standard Ultralytics YOLO dataset
with train/val image and label folders plus a `dataset.yaml`.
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

ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = ROOT / "clean_shelf_dataset_refined_v3"
DEFAULT_OUTPUT_ROOT = ROOT / "generated_yolo_dataset_single_class_refined_v3"
DEFAULT_MODEL = "yolo26l.pt"
DEFAULT_IMGSZ = 1504
DEFAULT_BATCH = -1
DEFAULT_EPOCHS = 100
DEFAULT_SPLIT = 0.15
DEFAULT_SEED = 42
DEFAULT_DEVICE = "0"
DEFAULT_PROJECT = str(ROOT / "runs" / "detect")
DEFAULT_NAME = "yolo26l_single_class_refined_v3_1504_85_15"
SINGLE_CLASS_NAME = "product"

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
        description="Create a single-class YOLO dataset from refined shelves and train YOLO."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Root directory of the refined COCO shelf dataset.",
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
        default=DEFAULT_OUTPUT_ROOT,
        help="Where to write the generated single-class YOLO dataset.",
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
        help="Ultralytics detection model checkpoint to train.",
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
        default=DEFAULT_PROJECT,
        help="Ultralytics output project directory.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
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
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only generate the single-class YOLO dataset and skip training.",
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
    )


def load_coco(annotations_path: Path) -> dict:
    with annotations_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_image_path(dataset_root: Path, file_name: str) -> Path:
    raw_path = Path(file_name)
    if raw_path.is_absolute() and raw_path.exists():
        return raw_path.resolve()

    candidate_paths = [dataset_root / raw_path]
    candidate_paths.extend((dataset_root / root / raw_path) for root in IMAGE_ROOT_CANDIDATES)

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


def write_dataset_yaml(output_root: Path) -> Path:
    yaml_path = output_root / "dataset.yaml"
    yaml_text = (
        f"path: {output_root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        f"  0: {json.dumps(SINGLE_CLASS_NAME)}\n"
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

    if not images:
        raise ValueError("COCO JSON must include a non-empty 'images' array.")

    image_by_id = {image["id"]: image for image in images}
    image_paths = {
        image["id"]: resolve_image_path(dataset_root, image["file_name"]) for image in images
    }

    annotations_by_image_id: Dict[int, List[dict]] = defaultdict(list)
    kept_annotations = 0
    for annotation in annotations:
        if annotation.get("iscrowd", 0):
            continue
        image_id = annotation["image_id"]
        if image_id in image_by_id:
            annotations_by_image_id[image_id].append(annotation)
            kept_annotations += 1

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
        "kept_annotations": kept_annotations,
    }

    for split_name, selected_ids in (("train", train_ids), ("val", val_ids)):
        for image_id in sorted(selected_ids):
            image = image_by_id[image_id]
            source_image_path = image_paths[image_id]
            destination_image_path = output_root / "images" / split_name / source_image_path.name
            label_path = output_root / "labels" / split_name / f"{source_image_path.stem}.txt"

            link_or_copy(source_image_path, destination_image_path, copy_images)

            yolo_lines: List[str] = []
            for annotation in annotations_by_image_id.get(image_id, []):
                x_center, y_center, width, height = convert_bbox_to_yolo(
                    annotation["bbox"],
                    float(image["width"]),
                    float(image["height"]),
                )
                yolo_lines.append(
                    f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )

            label_path.write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""),
                encoding="utf-8",
            )

            stats[f"{split_name}_images"] += 1
            stats[f"{split_name}_annotations"] += len(yolo_lines)

    yaml_path = write_dataset_yaml(output_root)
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

    print("Prepared single-class Ultralytics dataset:")
    print(f"  dataset_root:      {dataset_root}")
    print(f"  annotations:       {annotations_path}")
    print(f"  yaml:              {yaml_path}")
    print(f"  train_images:      {stats['train_images']}")
    print(f"  val_images:        {stats['val_images']}")
    print(f"  train_boxes:       {stats['train_annotations']}")
    print(f"  val_boxes:         {stats['val_annotations']}")
    print(f"  kept_annotations:  {stats['kept_annotations']}")
    print(f"  single_class_name: {SINGLE_CLASS_NAME}")

    if args.prepare_only:
        return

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

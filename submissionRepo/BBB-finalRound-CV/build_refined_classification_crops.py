#!/usr/bin/env python3
"""Build a cropped classification dataset from the refined shelf dataset.

The input dataset is COCO-style shelf imagery. Each annotation becomes one crop
saved under `train/<class_dir>/` or `val/<class_dir>/`. Class folder names keep
the numeric category id prefix so predictions remain easy to map back later.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
DEFAULT_IMAGES_ROOT = ROOT / "clean_shelf_dataset_refined_v3" / "images"
DEFAULT_ANNOTATIONS_JSON = ROOT / "clean_shelf_dataset_refined_v3" / "annotations.json"
DEFAULT_OUTPUT_ROOT = ROOT / "clean_shelf_dataset_refined_v3_cropped"
DEFAULT_VAL_FRACTION = 0.15
DEFAULT_SEED = 42
DEFAULT_MIN_SIDE = 20
DEFAULT_MIN_AREA = 400
DEFAULT_CROP_EXPANSION = 0.08


def print_progress(prefix: str, current: int, total: int, last_percent: int) -> int:
    if total <= 0:
        return last_percent
    percent = int(current * 100 / total)
    if percent > last_percent:
        print(f"{prefix}: {percent}% ({current}/{total})", flush=True)
    return max(last_percent, percent)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a train/val cropped classification dataset from refined COCO shelves."
    )
    parser.add_argument(
        "--images-root",
        type=Path,
        default=DEFAULT_IMAGES_ROOT,
        help="Directory containing refined shelf images.",
    )
    parser.add_argument(
        "--annotations-json",
        type=Path,
        default=DEFAULT_ANNOTATIONS_JSON,
        help="COCO annotations JSON for the refined shelf dataset.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output dataset root to create.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=DEFAULT_VAL_FRACTION,
        help="Target validation fraction per class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for per-class shuffling.",
    )
    parser.add_argument(
        "--min-side",
        type=int,
        default=DEFAULT_MIN_SIDE,
        help="Minimum crop width and height in pixels after clamping.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=DEFAULT_MIN_AREA,
        help="Minimum crop area in pixels after clamping.",
    )
    parser.add_argument(
        "--crop-expansion",
        type=float,
        default=DEFAULT_CROP_EXPANSION,
        help="Relative crop expansion on each side; 0.08 means 8%% padding.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output root first if it already exists.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_name(name: str) -> str:
    return " ".join(str(name).upper().split())


def slugify_name(name: str) -> str:
    value = unicodedata.normalize("NFC", normalize_name(name))
    chars: list[str] = []
    for char in value:
        if char.isalnum():
            chars.append(char)
        elif char in {" ", "-", "_", "&", "/"}:
            chars.append("_")
    slug = "".join(chars)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "UNKNOWN"


def class_dir_name(category_id: int, category_name: str) -> str:
    return f"{category_id:03d}_{slugify_name(category_name)}"


def ensure_empty_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output root already exists: {output_root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    (output_root / "train").mkdir(parents=True, exist_ok=True)
    (output_root / "val").mkdir(parents=True, exist_ok=True)
    (output_root / "metadata").mkdir(parents=True, exist_ok=True)


def expand_and_clamp_box(
    bbox: list[float], width: int, height: int, crop_expansion: float
) -> tuple[int, int, int, int]:
    x, y, box_w, box_h = bbox
    pad_x = box_w * crop_expansion
    pad_y = box_h * crop_expansion

    x1 = max(0, min(width, math.floor(x - pad_x)))
    y1 = max(0, min(height, math.floor(y - pad_y)))
    x2 = max(0, min(width, math.ceil(x + box_w + pad_x)))
    y2 = max(0, min(height, math.ceil(y + box_h + pad_y)))
    return x1, y1, x2, y2


def choose_split_counts(total_count: int, val_fraction: float) -> tuple[int, int]:
    if total_count <= 0:
        raise ValueError("total_count must be positive")
    if total_count == 1:
        return 1, 1
    val_count = max(1, int(round(total_count * val_fraction)))
    val_count = min(val_count, total_count - 1)
    train_count = total_count - val_count
    return val_count, train_count


def validate_split_coverage(
    categories: dict[int, str],
    candidates_by_class: dict[str, list[dict[str, object]]],
    class_counts: dict[str, Counter],
) -> tuple[list[str], list[str], list[str]]:
    expected_class_dirs = sorted(
        class_dir_name(category_id, category_name)
        for category_id, category_name in categories.items()
        if candidates_by_class.get(class_dir_name(category_id, category_name))
    )
    train_classes = set(class_counts["train"])
    val_classes = set(class_counts["val"])
    expected_classes = set(expected_class_dirs)

    missing_train_classes = sorted(expected_classes - train_classes)
    missing_val_classes = sorted(expected_classes - val_classes)
    categories_without_candidates = sorted(
        class_dir_name(category_id, category_name)
        for category_id, category_name in categories.items()
        if not candidates_by_class.get(class_dir_name(category_id, category_name))
    )
    return expected_class_dirs, missing_train_classes, missing_val_classes, categories_without_candidates


def main() -> None:
    args = parse_args()
    images_root = args.images_root.resolve()
    annotations_json = args.annotations_json.resolve()
    output_root = args.output_root.resolve()

    if not images_root.is_dir():
        raise FileNotFoundError(f"Missing images root: {images_root}")
    if not annotations_json.is_file():
        raise FileNotFoundError(f"Missing annotations JSON: {annotations_json}")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")
    if args.min_side < 1:
        raise ValueError("--min-side must be at least 1")
    if args.min_area < 1:
        raise ValueError("--min-area must be at least 1")
    if args.crop_expansion < 0.0:
        raise ValueError("--crop-expansion must be non-negative")

    ensure_empty_output_root(output_root, args.overwrite)
    coco = load_json(annotations_json)

    images_by_id = {int(item["id"]): item for item in coco["images"]}
    categories = {int(item["id"]): str(item["name"]) for item in coco["categories"]}

    candidates_by_class: dict[str, list[dict[str, object]]] = defaultdict(list)
    skipped_annotations: list[dict[str, object]] = []

    total_annotations = len(coco["annotations"])
    gather_progress = -1
    for annotation_index, annotation in enumerate(coco["annotations"], start=1):
        if annotation.get("iscrowd", 0):
            skipped_annotations.append(
                {"annotation_id": annotation["id"], "reason": "iscrowd"}
            )
            gather_progress = print_progress(
                "Gathering crops", annotation_index, total_annotations, gather_progress
            )
            continue

        image_id = int(annotation["image_id"])
        image_info = images_by_id.get(image_id)
        if image_info is None:
            skipped_annotations.append(
                {
                    "annotation_id": annotation["id"],
                    "reason": "missing_image_info",
                    "image_id": image_id,
                }
            )
            gather_progress = print_progress(
                "Gathering crops", annotation_index, total_annotations, gather_progress
            )
            continue

        category_id = int(annotation["category_id"])
        category_name = categories.get(category_id)
        if category_name is None:
            skipped_annotations.append(
                {
                    "annotation_id": annotation["id"],
                    "reason": "missing_category_info",
                    "category_id": category_id,
                }
            )
            gather_progress = print_progress(
                "Gathering crops", annotation_index, total_annotations, gather_progress
            )
            continue

        source_image = images_root / str(image_info["file_name"])
        if not source_image.is_file():
            skipped_annotations.append(
                {
                    "annotation_id": annotation["id"],
                    "reason": "missing_source_image",
                    "source_image": str(source_image),
                }
            )
            gather_progress = print_progress(
                "Gathering crops", annotation_index, total_annotations, gather_progress
            )
            continue

        x1, y1, x2, y2 = expand_and_clamp_box(
            annotation["bbox"],
            int(image_info["width"]),
            int(image_info["height"]),
            args.crop_expansion,
        )
        crop_width = x2 - x1
        crop_height = y2 - y1
        crop_area = crop_width * crop_height
        if crop_width < args.min_side or crop_height < args.min_side:
            skipped_annotations.append(
                {
                    "annotation_id": annotation["id"],
                    "reason": "below_min_side",
                    "crop_width": crop_width,
                    "crop_height": crop_height,
                }
            )
            gather_progress = print_progress(
                "Gathering crops", annotation_index, total_annotations, gather_progress
            )
            continue
        if crop_area < args.min_area:
            skipped_annotations.append(
                {
                    "annotation_id": annotation["id"],
                    "reason": "below_min_area",
                    "crop_area": crop_area,
                }
            )
            gather_progress = print_progress(
                "Gathering crops", annotation_index, total_annotations, gather_progress
            )
            continue

        class_name = class_dir_name(category_id, category_name)
        candidates_by_class[class_name].append(
            {
                "annotation_id": int(annotation["id"]),
                "image_id": image_id,
                "file_name": str(image_info["file_name"]),
                "source_image": source_image,
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_coco": annotation["bbox"],
                "category_id": category_id,
                "category_name": category_name,
                "class_name": class_name,
                "crop_name": f"{Path(image_info['file_name']).stem}_ann{annotation['id']}.jpg",
            }
        )
        gather_progress = print_progress(
            "Gathering crops", annotation_index, total_annotations, gather_progress
        )

    rng = random.Random(args.seed)
    split_notes: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    class_counts: dict[str, Counter] = {"train": Counter(), "val": Counter()}

    total_selected_crops = 0
    for candidates in candidates_by_class.values():
        if len(candidates) == 1:
            total_selected_crops += 2
        else:
            total_selected_crops += len(candidates)

    write_progress = -1
    written_crops = 0

    for class_name, candidates in sorted(candidates_by_class.items()):
        ordered = sorted(candidates, key=lambda item: (item["image_id"], item["annotation_id"]))
        shuffled = ordered[:]
        rng.shuffle(shuffled)

        val_count, train_count = choose_split_counts(len(shuffled), args.val_fraction)
        val_candidates = shuffled[:val_count]
        train_candidates = shuffled[val_count : val_count + train_count]

        if len(shuffled) == 1:
            train_candidates = [shuffled[0]]
            val_candidates = [shuffled[0]]
            split_notes.append(
                {
                    "class_name": class_name,
                    "category_id": shuffled[0]["category_id"],
                    "category_name": shuffled[0]["category_name"],
                    "note": "singleton_duplicated_into_train_and_val",
                }
            )

        for split_name, chosen in (("train", train_candidates), ("val", val_candidates)):
            out_class_dir = output_root / split_name / class_name
            out_class_dir.mkdir(parents=True, exist_ok=True)

            grouped_by_image: dict[Path, list[dict[str, object]]] = defaultdict(list)
            for candidate in chosen:
                grouped_by_image[Path(candidate["source_image"])].append(candidate)

            for source_image, grouped_candidates in grouped_by_image.items():
                with Image.open(source_image) as image_handle:
                    image = image_handle.convert("RGB")
                    for candidate in grouped_candidates:
                        x1, y1, x2, y2 = candidate["bbox_xyxy"]
                        crop = image.crop((x1, y1, x2, y2))
                        destination = out_class_dir / str(candidate["crop_name"])
                        crop.save(destination, format="JPEG", quality=95)
                        class_counts[split_name][class_name] += 1
                        written_crops += 1
                        write_progress = print_progress(
                            "Writing crops", written_crops, total_selected_crops, write_progress
                        )
                        records.append(
                            {
                                "split": split_name,
                                "class_name": class_name,
                                "category_id": candidate["category_id"],
                                "category_name": candidate["category_name"],
                                "annotation_id": candidate["annotation_id"],
                                "image_id": candidate["image_id"],
                                "source_image": str(source_image),
                                "output_image": str(destination.relative_to(output_root)),
                                "bbox_coco": candidate["bbox_coco"],
                                "bbox_xyxy": candidate["bbox_xyxy"],
                            }
                        )

    (
        expected_class_dirs,
        missing_train_classes,
        missing_val_classes,
        categories_without_candidates,
    ) = validate_split_coverage(
        categories=categories,
        candidates_by_class=candidates_by_class,
        class_counts=class_counts,
    )

    if missing_train_classes or missing_val_classes:
        problems: list[str] = []
        if missing_train_classes:
            problems.append(
                "missing train classes: " + ", ".join(missing_train_classes[:10])
            )
        if missing_val_classes:
            problems.append("missing val classes: " + ", ".join(missing_val_classes[:10]))
        raise ValueError("Split coverage check failed: " + " | ".join(problems))

    summary = {
        "images_root": str(images_root),
        "annotations_json": str(annotations_json),
        "output_root": str(output_root),
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "min_side": args.min_side,
        "min_area": args.min_area,
        "crop_expansion": args.crop_expansion,
        "classes_total": len(categories),
        "classes_with_crops": len(expected_class_dirs),
        "classes_without_crops": len(categories_without_candidates),
        "train_classes": len(class_counts["train"]),
        "val_classes": len(class_counts["val"]),
        "train_images": sum(class_counts["train"].values()),
        "val_images": sum(class_counts["val"].values()),
        "singleton_classes_duplicated_into_both_splits": sum(
            note["note"] == "singleton_duplicated_into_train_and_val" for note in split_notes
        ),
        "skipped_annotations": len(skipped_annotations),
        "skip_reasons": dict(Counter(item["reason"] for item in skipped_annotations)),
    }

    (output_root / "metadata" / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "records.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "class_counts.json").write_text(
        json.dumps(
            {split: dict(sorted(counter.items())) for split, counter in class_counts.items()},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "split_notes.json").write_text(
        json.dumps(split_notes, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "skipped_annotations.json").write_text(
        json.dumps(skipped_annotations, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "missing_classes.json").write_text(
        json.dumps(
            {
                "categories_without_crops": categories_without_candidates,
                "missing_train_classes_after_build": missing_train_classes,
                "missing_val_classes_after_build": missing_val_classes,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import math
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
CV_ROOT = ROOT.parent
PAAL_ROOT = CV_ROOT / "paal"
PAAL2_ROOT = CV_ROOT / "paal2"

AUTOLABEL_ROOT = PAAL2_ROOT / "product_image_autolabel_dataset"
AUTOLABEL_CLASSIFICATION_ROOT = AUTOLABEL_ROOT / "classification"
AUTOLABEL_RECORDS_JSON = AUTOLABEL_ROOT / "metadata" / "records.json"

SHELF_DATASET_ROOT = PAAL_ROOT / "train"
SHELF_ANNOTATIONS_JSON = SHELF_DATASET_ROOT / "annotations.json"
SHELF_YOLO_ROOT = PAAL_ROOT / "generated_yolo_dataset"
SHELF_SPLIT_ROOT = SHELF_YOLO_ROOT / "labels"

IMAGE_ROOT_CANDIDATES = (
    "images",
    "imgs",
    "train",
    "shelf_images",
    "data",
    ".",
)

EXCLUDED_CLASS_NAMES = {"", "unknown_product"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a copied classification dataset in paal3."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
        help="Destination root for the generated paal3 dataset.",
    )
    parser.add_argument(
        "--min-side",
        type=int,
        default=20,
        help="Minimum crop width and height in pixels for shelf crops.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=400,
        help="Minimum crop area in pixels for shelf crops.",
    )
    parser.add_argument(
        "--shelf-val-fraction",
        type=float,
        default=0.15,
        help="Target validation fraction for crop-level shelf classification splits.",
    )
    return parser.parse_args()


def normalize_name(name: str) -> str:
    return " ".join(name.upper().split())


def slugify_name(name: str) -> str:
    name = unicodedata.normalize("NFC", name.upper())
    keep: list[str] = []
    for char in name.upper():
        if char.isalnum():
            keep.append(char)
        elif char in {" ", "-", "_"}:
            keep.append("_")
    slug = "".join(keep)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "UNKNOWN"


def class_dir_name(category_id: int, category_name: str) -> str:
    return f"{category_id:03d}_{slugify_name(category_name)}"


def load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as handle:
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


def copy2(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def reset_output_root(output_root: Path) -> dict[str, Path]:
    paths = {
        "autolabel_classification": output_root / "autolabel_classification",
        "shelf_classification": output_root / "shelf_classification",
        "merged": output_root / "classification_merged",
        "metadata": output_root / "metadata",
    }

    for path in paths.values():
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)

    (paths["autolabel_classification"] / "train").mkdir(parents=True, exist_ok=True)
    (paths["shelf_classification"] / "train").mkdir(parents=True, exist_ok=True)
    (paths["shelf_classification"] / "val").mkdir(parents=True, exist_ok=True)
    (paths["merged"] / "train").mkdir(parents=True, exist_ok=True)
    (paths["merged"] / "val").mkdir(parents=True, exist_ok=True)
    return paths


def load_autolabel_records() -> list[dict]:
    return load_json(AUTOLABEL_RECORDS_JSON)


def build_autolabel_image_lookup() -> dict[str, Path]:
    lookup: dict[str, Path] = {}
    for path in AUTOLABEL_CLASSIFICATION_ROOT.rglob("*.jpg"):
        if path.name in lookup:
            raise ValueError(f"Duplicate autolabel filename detected: {path.name}")
        lookup[path.name] = path
    return lookup


def load_shelf_splits() -> tuple[set[str], set[str]]:
    train_stems = {path.stem for path in (SHELF_SPLIT_ROOT / "train").glob("*.txt")}
    val_stems = {path.stem for path in (SHELF_SPLIT_ROOT / "val").glob("*.txt")}
    overlap = train_stems & val_stems
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(f"Shelf split overlap detected: {sample}")
    return train_stems, val_stems


def is_excluded_category(name: str) -> bool:
    return normalize_name(name).lower() in EXCLUDED_CLASS_NAMES


def add_count(
    count_map: dict[str, Counter],
    split_name: str,
    class_name: str,
) -> None:
    count_map.setdefault(split_name, Counter())[class_name] += 1


def clamp_box(
    bbox: list[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x, y, box_w, box_h = bbox
    x1 = max(0, min(width, math.floor(x)))
    y1 = max(0, min(height, math.floor(y)))
    x2 = max(0, min(width, math.ceil(x + box_w)))
    y2 = max(0, min(height, math.ceil(y + box_h)))
    return x1, y1, x2, y2


def choose_class_split_counts(
    total_count: int, val_fraction: float
) -> tuple[int, int]:
    if total_count <= 0:
        raise ValueError("total_count must be positive")
    if total_count == 1:
        return 1, 0

    val_count = max(1, int(round(total_count * val_fraction)))
    val_count = min(val_count, total_count - 1)
    train_count = total_count - val_count
    return val_count, train_count


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    output_paths = reset_output_root(output_root)

    coco = load_json(SHELF_ANNOTATIONS_JSON)
    autolabel_records_source = load_autolabel_records()
    autolabel_image_lookup = build_autolabel_image_lookup()

    categories = {item["id"]: item["name"] for item in coco["categories"]}
    excluded_category_ids = sorted(
        category_id
        for category_id, name in categories.items()
        if is_excluded_category(name)
    )

    autolabel_records: list[dict] = []
    shelf_records: list[dict] = []
    skipped_annotations: list[dict] = []

    count_map: dict[str, Counter] = {}
    source_totals = Counter()
    split_notes: list[dict] = []

    for metadata in sorted(
        autolabel_records_source,
        key=lambda item: (item["category_id"], item["product_code"], item["image_type"]),
    ):
        classification_crop = metadata["classification_crop"]
        source_path = autolabel_image_lookup.get(Path(classification_crop).name)
        if source_path is None:
            raise FileNotFoundError(
                f"Could not resolve autolabel source image for {classification_crop}"
            )
        canonical_class_dir = class_dir_name(
            metadata["category_id"], metadata["category_name"]
        )
        destination_autolabel = (
            output_paths["autolabel_classification"]
            / "train"
            / canonical_class_dir
            / source_path.name
        )
        destination_merged = (
            output_paths["merged"] / "train" / canonical_class_dir / source_path.name
        )
        copy2(source_path, destination_autolabel)
        copy2(source_path, destination_merged)

        record = {
            "source_dataset": "autolabel",
            "source_split": Path(classification_crop).parts[-3],
            "category_id": metadata["category_id"],
            "category_name": metadata["category_name"],
            "class_dir": canonical_class_dir,
            "source_image": str(source_path),
            "autolabel_output": str(destination_autolabel.relative_to(output_root)),
            "merged_output": str(destination_merged.relative_to(output_root)),
            "product_code": metadata.get("product_code"),
            "product_name": metadata.get("product_name"),
            "image_type": metadata.get("image_type"),
        }
        autolabel_records.append(record)

        add_count(count_map, "autolabel_train", canonical_class_dir)
        add_count(count_map, "merged_train", canonical_class_dir)
        source_totals["autolabel_copies"] += 1

    autolabel_class_dirs = set(count_map.get("autolabel_train", Counter()))

    annotations_by_image_id: dict[int, list[dict]] = defaultdict(list)
    for annotation in coco["annotations"]:
        annotations_by_image_id[annotation["image_id"]].append(annotation)

    shelf_candidates: list[dict] = []
    candidates_by_class: dict[str, list[dict]] = defaultdict(list)
    candidates_by_image_id: dict[int, list[dict]] = defaultdict(list)

    for image_info in coco["images"]:
        image_id = image_info["id"]
        source_image_path = resolve_image_path(SHELF_DATASET_ROOT, image_info["file_name"])
        with Image.open(source_image_path) as image_handle:
            image = image_handle.convert("RGB")
            width, height = image.size

            for annotation in annotations_by_image_id.get(image_id, []):
                annotation_id = annotation["id"]
                category_id = annotation["category_id"]
                category_name = categories.get(category_id, "")

                if annotation.get("iscrowd", 0):
                    skipped_annotations.append(
                        {
                            "source_dataset": "shelf",
                            "annotation_id": annotation_id,
                            "image_id": image_id,
                            "file_name": image_info["file_name"],
                            "category_id": category_id,
                            "category_name": category_name,
                            "reason": "iscrowd",
                        }
                    )
                    continue

                if category_id not in categories:
                    skipped_annotations.append(
                        {
                            "source_dataset": "shelf",
                            "annotation_id": annotation_id,
                            "image_id": image_id,
                            "file_name": image_info["file_name"],
                            "category_id": category_id,
                            "reason": "unknown_category_id",
                        }
                    )
                    continue

                if category_id in excluded_category_ids:
                    skipped_annotations.append(
                        {
                            "source_dataset": "shelf",
                            "annotation_id": annotation_id,
                            "image_id": image_id,
                            "file_name": image_info["file_name"],
                            "category_id": category_id,
                            "category_name": category_name,
                            "reason": "excluded_category",
                        }
                    )
                    continue

                x1, y1, x2, y2 = clamp_box(annotation["bbox"], width, height)
                crop_width = x2 - x1
                crop_height = y2 - y1
                crop_area = crop_width * crop_height

                if crop_width <= 0 or crop_height <= 0:
                    skipped_annotations.append(
                        {
                            "source_dataset": "shelf",
                            "annotation_id": annotation_id,
                            "image_id": image_id,
                            "file_name": image_info["file_name"],
                            "category_id": category_id,
                            "category_name": category_name,
                            "bbox": annotation["bbox"],
                            "reason": "invalid_clamped_bbox",
                        }
                    )
                    continue

                if crop_width < args.min_side or crop_height < args.min_side:
                    skipped_annotations.append(
                        {
                            "source_dataset": "shelf",
                            "annotation_id": annotation_id,
                            "image_id": image_id,
                            "file_name": image_info["file_name"],
                            "category_id": category_id,
                            "category_name": category_name,
                            "bbox": annotation["bbox"],
                            "crop_width": crop_width,
                            "crop_height": crop_height,
                            "reason": "crop_below_min_side",
                        }
                    )
                    continue

                if crop_area < args.min_area:
                    skipped_annotations.append(
                        {
                            "source_dataset": "shelf",
                            "annotation_id": annotation_id,
                            "image_id": image_id,
                            "file_name": image_info["file_name"],
                            "category_id": category_id,
                            "category_name": category_name,
                            "bbox": annotation["bbox"],
                            "crop_width": crop_width,
                            "crop_height": crop_height,
                            "crop_area": crop_area,
                            "reason": "crop_below_min_area",
                        }
                    )
                    continue

                class_name = class_dir_name(category_id, category_name)
                candidate = {
                    "source_dataset": "shelf",
                    "image_id": image_id,
                    "annotation_id": annotation_id,
                    "file_name": image_info["file_name"],
                    "source_image": str(source_image_path),
                    "category_id": category_id,
                    "category_name": category_name,
                    "class_dir": class_name,
                    "bbox_xyxy": [x1, y1, x2, y2],
                    "bbox_coco": annotation["bbox"],
                    "crop_width": crop_width,
                    "crop_height": crop_height,
                    "crop_file_name": f"{Path(image_info['file_name']).stem}_ann{annotation_id}.jpg",
                    "assigned_splits": [],
                }
                shelf_candidates.append(candidate)
                candidates_by_class[class_name].append(candidate)
                candidates_by_image_id[image_id].append(candidate)

    duplicated_singleton_classes: list[dict] = []
    for class_name, class_candidates in sorted(candidates_by_class.items()):
        ordered = sorted(
            class_candidates,
            key=lambda item: (item["image_id"], item["annotation_id"]),
        )
        val_count, train_count = choose_class_split_counts(
            len(ordered), args.shelf_val_fraction
        )
        val_candidates = ordered[:val_count]
        train_candidates = ordered[val_count:]

        for candidate in val_candidates:
            candidate["assigned_splits"].append("val")

        for candidate in train_candidates:
            candidate["assigned_splits"].append("train")

        if not train_candidates and class_name not in autolabel_class_dirs:
            val_candidates[0]["assigned_splits"].append("train")
            duplicated_singleton_classes.append(
                {
                    "class_dir": class_name,
                    "category_id": val_candidates[0]["category_id"],
                    "category_name": val_candidates[0]["category_name"],
                    "reason": "single_shelf_crop_and_no_autolabel_coverage",
                }
            )
            split_notes.append(
                {
                    "class_dir": class_name,
                    "annotation_id": val_candidates[0]["annotation_id"],
                    "note": "duplicated_same_shelf_crop_into_train_and_val",
                }
            )

    for image_info in coco["images"]:
        image_id = image_info["id"]
        image_candidates = candidates_by_image_id.get(image_id, [])
        if not image_candidates:
            continue

        source_image_path = Path(image_candidates[0]["source_image"])
        with Image.open(source_image_path) as image_handle:
            image = image_handle.convert("RGB")
            for candidate in image_candidates:
                x1, y1, x2, y2 = candidate["bbox_xyxy"]
                crop = image.crop((x1, y1, x2, y2))
                for split in candidate["assigned_splits"]:
                    shelf_destination = (
                        output_paths["shelf_classification"]
                        / split
                        / candidate["class_dir"]
                        / candidate["crop_file_name"]
                    )
                    shelf_destination.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(shelf_destination, format="JPEG")

                    record = {
                        **candidate,
                        "split": split,
                        "split_assignment_reason": (
                            "duplicated_singleton_for_train_coverage"
                            if len(candidate["assigned_splits"]) > 1 and split == "train"
                            else "class_aware_crop_split"
                        ),
                        "shelf_output": str(shelf_destination.relative_to(output_root)),
                    }
                    shelf_records.append(record)
                    add_count(count_map, f"shelf_{split}", candidate["class_dir"])
                    source_totals[f"shelf_{split}_crops"] += 1

    for record in shelf_records:
        if record["split"] != "train":
            continue

        source_path = output_root / record["shelf_output"]
        merged_destination = output_paths["merged"] / "train" / record["class_dir"] / Path(
            source_path
        ).name
        copy2(source_path, merged_destination)
        record["merged_output"] = str(merged_destination.relative_to(output_root))
        add_count(count_map, "merged_train", record["class_dir"])

    merged_train_classes = set(count_map.get("merged_train", Counter()))
    shelf_val_counter = count_map.get("shelf_val", Counter())
    uncovered_val_classes = sorted(
        class_name for class_name in shelf_val_counter if class_name not in merged_train_classes
    )
    if uncovered_val_classes:
        raise ValueError(
            "Merged train is missing coverage for shelf validation classes: "
            + ", ".join(uncovered_val_classes[:10])
        )

    dropped_val_only_classes: list[dict] = []
    dropped_class_ids: set[int] = set()

    for record in shelf_records:
        if record["split"] != "val":
            continue

        source_path = output_root / record["shelf_output"]
        merged_destination = output_paths["merged"] / "val" / record["class_dir"] / Path(
            source_path
        ).name
        copy2(source_path, merged_destination)
        record["merged_output"] = str(merged_destination.relative_to(output_root))
        add_count(count_map, "merged_val", record["class_dir"])

    summary = {
        "output_root": str(output_root),
        "split_strategy": "crop_level_class_aware",
        "shelf_val_fraction": args.shelf_val_fraction,
        "excluded_category_ids": excluded_category_ids,
        "excluded_category_names": [categories[category_id] for category_id in excluded_category_ids],
        "autolabel_records": len(autolabel_records),
        "shelf_candidate_records": len(shelf_candidates),
        "shelf_records": len(shelf_records),
        "shelf_train_records": sum(record["split"] == "train" for record in shelf_records),
        "shelf_val_records": sum(record["split"] == "val" for record in shelf_records),
        "shelf_supported_classes": len(candidates_by_class),
        "shelf_train_classes": len(count_map.get("shelf_train", Counter())),
        "shelf_val_classes": len(count_map.get("shelf_val", Counter())),
        "merged_train_records": sum(count_map.get("merged_train", Counter()).values()),
        "merged_val_records": sum(count_map.get("merged_val", Counter()).values()),
        "merged_train_classes": len(count_map.get("merged_train", Counter())),
        "merged_val_classes": len(count_map.get("merged_val", Counter())),
        "dropped_val_only_classes": len(dropped_val_only_classes),
        "dropped_val_only_class_ids": sorted(dropped_class_ids),
        "duplicated_singleton_classes_for_train_coverage": len(duplicated_singleton_classes),
        "skipped_annotations": len(skipped_annotations),
        "skip_reasons": dict(Counter(item["reason"] for item in skipped_annotations)),
        "source_totals": dict(source_totals),
    }

    class_counts = {
        split_name: dict(sorted(counter.items()))
        for split_name, counter in sorted(count_map.items())
    }

    source_records = {
        "autolabel": autolabel_records,
        "shelf": shelf_records,
    }

    (output_paths["metadata"] / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_paths["metadata"] / "class_counts.json").write_text(
        json.dumps(class_counts, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_paths["metadata"] / "source_records.json").write_text(
        json.dumps(source_records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_paths["metadata"] / "skipped_annotations.json").write_text(
        json.dumps(skipped_annotations, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_paths["metadata"] / "dropped_val_only_classes.json").write_text(
        json.dumps(dropped_val_only_classes, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_paths["metadata"] / "split_notes.json").write_text(
        json.dumps(
            {
                "duplicated_singleton_classes": duplicated_singleton_classes,
                "notes": split_notes,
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

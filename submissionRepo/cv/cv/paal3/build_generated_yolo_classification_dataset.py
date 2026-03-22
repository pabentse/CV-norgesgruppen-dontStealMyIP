from __future__ import annotations

import argparse
import json
import random
import shutil
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parent
CV_ROOT = ROOT.parent
PAAL_ROOT = CV_ROOT / "paal"
DEFAULT_DATASET_ROOT = PAAL_ROOT / "generated_yolo_dataset"
DEFAULT_OUTPUT_ROOT = ROOT / "generated_yolo_classification_85_15"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class CropCandidate:
    source_split: str
    image_path: Path
    label_path: Path
    line_index: int
    class_id: int
    class_name: str
    class_dir: str
    x_center: float
    y_center: float
    width: float
    height: float
    crop_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a classification dataset from a YOLO detection dataset by cropping "
            "all labeled boxes and reshuffling them into a random train/val split."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="YOLO dataset root containing dataset.yaml, images/, and labels/.",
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
        default=0.15,
        help="Validation fraction per class.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for per-class shuffling.",
    )
    parser.add_argument(
        "--min-side",
        type=int,
        default=1,
        help="Minimum crop width and height in pixels.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=1,
        help="Minimum crop area in pixels.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output root first if it already exists.",
    )
    return parser.parse_args()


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


def class_dir_name(class_id: int, class_name: str) -> str:
    return f"{class_id:03d}_{slugify_name(class_name)}"


def load_dataset_names(dataset_yaml: Path) -> dict[int, str]:
    text = dataset_yaml.read_text(encoding="utf-8")
    names: dict[int, str] = {}
    in_names = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped == "names:":
            in_names = True
            continue
        if in_names and not raw_line.startswith("  "):
            break
        if not in_names:
            continue

        key, sep, value = stripped.partition(":")
        if not sep:
            continue
        names[int(key.strip())] = value.strip().strip('"').strip("'")

    if not names:
        raise ValueError(f"No class names found in dataset yaml: {dataset_yaml}")
    return names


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


def find_image_for_label(images_root: Path, split: str, stem: str) -> Path | None:
    split_root = images_root / split
    for suffix in IMAGE_SUFFIXES:
        candidate = split_root / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def parse_label_line(raw_line: str, path: Path, line_index: int) -> tuple[int, float, float, float, float]:
    parts = raw_line.strip().split()
    if len(parts) != 5:
        raise ValueError(f"Expected 5 YOLO fields in {path}:{line_index}, got {raw_line!r}")
    return int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])


def yolo_box_to_xyxy(
    x_center: float, y_center: float, width: float, height: float, image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    center_x_px = x_center * image_width
    center_y_px = y_center * image_height
    box_width_px = width * image_width
    box_height_px = height * image_height

    left = max(0, min(image_width, int(round(center_x_px - box_width_px / 2))))
    top = max(0, min(image_height, int(round(center_y_px - box_height_px / 2))))
    right = max(0, min(image_width, int(round(center_x_px + box_width_px / 2))))
    bottom = max(0, min(image_height, int(round(center_y_px + box_height_px / 2))))
    return left, top, right, bottom


def choose_split_counts(total_count: int, val_fraction: float) -> tuple[int, int]:
    if total_count <= 0:
        raise ValueError("total_count must be positive")
    if total_count == 1:
        return 1, 1
    val_count = max(1, int(round(total_count * val_fraction)))
    val_count = min(val_count, total_count - 1)
    train_count = total_count - val_count
    return val_count, train_count


def gather_candidates(
    dataset_root: Path, dataset_names: dict[int, str]
) -> tuple[dict[str, list[CropCandidate]], list[dict[str, object]], list[dict[str, object]]]:
    labels_root = dataset_root / "labels"
    images_root = dataset_root / "images"
    candidates_by_class: dict[str, list[CropCandidate]] = defaultdict(list)
    skipped_labels: list[dict[str, object]] = []
    unknown_class_references: list[dict[str, object]] = []

    for split_dir in sorted(path for path in labels_root.iterdir() if path.is_dir()):
        split = split_dir.name
        for label_path in sorted(split_dir.glob("*.txt")):
            image_path = find_image_for_label(images_root=images_root, split=split, stem=label_path.stem)
            if image_path is None:
                skipped_labels.append(
                    {
                        "split": split,
                        "label_path": str(label_path),
                        "reason": "missing_source_image",
                    }
                )
                continue

            for line_index, raw_line in enumerate(
                label_path.read_text(encoding="utf-8").splitlines(),
                start=1,
            ):
                if not raw_line.strip():
                    continue
                class_id, x_center, y_center, width, height = parse_label_line(
                    raw_line=raw_line,
                    path=label_path,
                    line_index=line_index,
                )
                class_name = dataset_names.get(class_id)
                if class_name is None:
                    unknown_class_references.append(
                        {
                            "split": split,
                            "label_path": str(label_path),
                            "line_index": line_index,
                            "class_id": class_id,
                        }
                    )
                    continue

                class_dir = class_dir_name(class_id=class_id, class_name=class_name)
                crop_name = f"{split}__{label_path.stem}__line{line_index:03d}.jpg"
                candidates_by_class[class_dir].append(
                    CropCandidate(
                        source_split=split,
                        image_path=image_path,
                        label_path=label_path,
                        line_index=line_index,
                        class_id=class_id,
                        class_name=class_name,
                        class_dir=class_dir,
                        x_center=x_center,
                        y_center=y_center,
                        width=width,
                        height=height,
                        crop_name=crop_name,
                    )
                )

    return candidates_by_class, skipped_labels, unknown_class_references


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    dataset_yaml = dataset_root / "dataset.yaml"
    labels_root = dataset_root / "labels"
    images_root = dataset_root / "images"

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Missing dataset root: {dataset_root}")
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset yaml: {dataset_yaml}")
    if not labels_root.is_dir():
        raise FileNotFoundError(f"Missing labels root: {labels_root}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"Missing images root: {images_root}")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")
    if args.min_side < 1:
        raise ValueError("--min-side must be at least 1")
    if args.min_area < 1:
        raise ValueError("--min-area must be at least 1")

    ensure_empty_output_root(output_root, args.overwrite)
    dataset_names = load_dataset_names(dataset_yaml)
    candidates_by_class, skipped_labels, unknown_class_references = gather_candidates(
        dataset_root=dataset_root,
        dataset_names=dataset_names,
    )

    rng = random.Random(args.seed)
    records: list[dict[str, object]] = []
    split_notes: list[dict[str, object]] = []
    skipped_crops: list[dict[str, object]] = []
    class_counts: dict[str, Counter[str]] = {"train": Counter(), "val": Counter()}

    # Open each source image once while processing its selected crops.
    selected_by_source_and_split: dict[str, dict[Path, list[CropCandidate]]] = {
        "train": defaultdict(list),
        "val": defaultdict(list),
    }

    expected_class_dirs = {
        class_dir_name(class_id=class_id, class_name=class_name)
        for class_id, class_name in dataset_names.items()
        if class_name
    }

    for class_dir in sorted(candidates_by_class):
        ordered = sorted(
            candidates_by_class[class_dir],
            key=lambda item: (item.source_split, item.image_path.name, item.line_index),
        )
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
                    "class_dir": class_dir,
                    "class_id": shuffled[0].class_id,
                    "class_name": shuffled[0].class_name,
                    "note": "singleton_duplicated_into_train_and_val",
                }
            )

        for split_name, chosen in (("train", train_candidates), ("val", val_candidates)):
            for candidate in chosen:
                selected_by_source_and_split[split_name][candidate.image_path].append(candidate)

    for split_name, grouped_by_source in selected_by_source_and_split.items():
        for source_image, candidates in grouped_by_source.items():
            with Image.open(source_image) as image_handle:
                image = image_handle.convert("RGB")
                image_width, image_height = image.size

                for candidate in candidates:
                    left, top, right, bottom = yolo_box_to_xyxy(
                        x_center=candidate.x_center,
                        y_center=candidate.y_center,
                        width=candidate.width,
                        height=candidate.height,
                        image_width=image_width,
                        image_height=image_height,
                    )
                    crop_width = right - left
                    crop_height = bottom - top
                    crop_area = crop_width * crop_height

                    if crop_width < args.min_side or crop_height < args.min_side:
                        skipped_crops.append(
                            {
                                "split": split_name,
                                "class_dir": candidate.class_dir,
                                "class_id": candidate.class_id,
                                "class_name": candidate.class_name,
                                "source_image": str(source_image),
                                "label_path": str(candidate.label_path),
                                "line_index": candidate.line_index,
                                "reason": "below_min_side",
                                "crop_width": crop_width,
                                "crop_height": crop_height,
                            }
                        )
                        continue

                    if crop_area < args.min_area:
                        skipped_crops.append(
                            {
                                "split": split_name,
                                "class_dir": candidate.class_dir,
                                "class_id": candidate.class_id,
                                "class_name": candidate.class_name,
                                "source_image": str(source_image),
                                "label_path": str(candidate.label_path),
                                "line_index": candidate.line_index,
                                "reason": "below_min_area",
                                "crop_area": crop_area,
                            }
                        )
                        continue

                    out_class_dir = output_root / split_name / candidate.class_dir
                    out_class_dir.mkdir(parents=True, exist_ok=True)
                    destination = out_class_dir / candidate.crop_name
                    image.crop((left, top, right, bottom)).save(destination, format="JPEG", quality=95)

                    class_counts[split_name][candidate.class_dir] += 1
                    records.append(
                        {
                            "split": split_name,
                            "class_dir": candidate.class_dir,
                            "class_id": candidate.class_id,
                            "class_name": candidate.class_name,
                            "source_split": candidate.source_split,
                            "source_image": str(source_image),
                            "label_path": str(candidate.label_path),
                            "line_index": candidate.line_index,
                            "output_image": str(destination.relative_to(output_root)),
                            "bbox_yolo": [
                                candidate.x_center,
                                candidate.y_center,
                                candidate.width,
                                candidate.height,
                            ],
                            "bbox_xyxy": [left, top, right, bottom],
                        }
                    )

    missing_train_classes = sorted(expected_class_dirs - set(class_counts["train"]))
    missing_val_classes = sorted(expected_class_dirs - set(class_counts["val"]))
    classes_with_any_boxes = sorted(candidates_by_class)
    classes_without_boxes = sorted(expected_class_dirs - set(classes_with_any_boxes))

    summary = {
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "min_side": args.min_side,
        "min_area": args.min_area,
        "classes_in_dataset_yaml": len(expected_class_dirs),
        "classes_with_boxes": len(classes_with_any_boxes),
        "classes_without_boxes": len(classes_without_boxes),
        "train_classes": len(class_counts["train"]),
        "val_classes": len(class_counts["val"]),
        "train_images": sum(class_counts["train"].values()),
        "val_images": sum(class_counts["val"].values()),
        "singleton_classes_duplicated_into_both_splits": sum(
            note["note"] == "singleton_duplicated_into_train_and_val" for note in split_notes
        ),
        "missing_train_classes_after_build": len(missing_train_classes),
        "missing_val_classes_after_build": len(missing_val_classes),
        "skipped_label_files": len(skipped_labels),
        "unknown_class_references": len(unknown_class_references),
        "skipped_crops": len(skipped_crops),
        "skip_reasons": dict(Counter(item["reason"] for item in skipped_crops + skipped_labels)),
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
    (output_root / "metadata" / "skipped_label_files.json").write_text(
        json.dumps(skipped_labels, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "unknown_class_references.json").write_text(
        json.dumps(unknown_class_references, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "skipped_crops.json").write_text(
        json.dumps(skipped_crops, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "missing_classes.json").write_text(
        json.dumps(
            {
                "classes_without_boxes": classes_without_boxes,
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

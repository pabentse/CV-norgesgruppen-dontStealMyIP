from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CV_ROOT = ROOT.parent
PAAL_ROOT = CV_ROOT / "paal"
DEFAULT_SHELF_TRAIN_ROOT = ROOT / "shelf_classification" / "train"
DEFAULT_PRODUCT_IMAGE_ROOT = PAAL_ROOT
DEFAULT_PRODUCT_METADATA_JSON = PAAL_ROOT / "metadata.json"
DEFAULT_ANNOTATIONS_JSON = PAAL_ROOT / "train" / "annotations.json"
DEFAULT_VAL_ROOT = ROOT / "classification_merged" / "val"
DEFAULT_OUTPUT_ROOT = ROOT / "classification_balanced_5050"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a classifier dataset with roughly balanced shelf/product training "
            "images, moderate class downsampling, and limited shelf duplication."
        )
    )
    parser.add_argument(
        "--shelf-train-root",
        type=Path,
        default=DEFAULT_SHELF_TRAIN_ROOT,
        help="Root containing shelf train class folders.",
    )
    parser.add_argument(
        "--product-image-root",
        type=Path,
        default=DEFAULT_PRODUCT_IMAGE_ROOT,
        help="Root containing original product barcode folders.",
    )
    parser.add_argument(
        "--product-metadata-json",
        type=Path,
        default=DEFAULT_PRODUCT_METADATA_JSON,
        help="Metadata JSON for the original product image set.",
    )
    parser.add_argument(
        "--annotations-json",
        type=Path,
        default=DEFAULT_ANNOTATIONS_JSON,
        help="COCO annotations JSON used to map product names to category IDs.",
    )
    parser.add_argument(
        "--val-root",
        type=Path,
        default=DEFAULT_VAL_ROOT,
        help="Validation root to copy as-is into the output dataset.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output dataset root to create.",
    )
    parser.add_argument(
        "--target-shelf-fraction",
        type=float,
        default=0.5,
        help="Desired shelf fraction within each class train set.",
    )
    parser.add_argument(
        "--min-per-class",
        type=int,
        default=8,
        help="Soft minimum target train images per class before duplication limits apply.",
    )
    parser.add_argument(
        "--max-shelf-copies",
        type=int,
        default=3,
        help=(
            "Maximum total copies of the same shelf image to allow in train. "
            "A value of 3 means 1 original + up to 2 duplicates."
        ),
    )
    parser.add_argument(
        "--max-per-class-quantile",
        type=float,
        default=0.90,
        help="Quantile used to cap overrepresented classes based on raw train counts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic sampling.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output root first if it already exists.",
    )
    return parser.parse_args()


def list_class_dirs(root: Path) -> dict[str, Path]:
    if not root.exists():
        return {}
    return {path.name: path for path in sorted(root.iterdir()) if path.is_dir()}


def list_images(class_dir: Path) -> list[Path]:
    return sorted(
        path for path in class_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_name(name: str) -> str:
    return " ".join(str(name).upper().split())


def slugify_name(name: str) -> str:
    keep: list[str] = []
    for char in normalize_name(name):
        if char.isalnum():
            keep.append(char)
        elif char in {" ", "-", "_", "&", "/"}:
            keep.append("_")
    slug = "".join(keep)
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
    output_root.mkdir(parents=True, exist_ok=True)


def copy_image(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def copy_val_split(val_root: Path, output_root: Path) -> int:
    copied = 0
    for class_dir in sorted(path for path in val_root.iterdir() if path.is_dir()):
        out_class_dir = output_root / "val" / class_dir.name
        out_class_dir.mkdir(parents=True, exist_ok=True)
        for source in list_images(class_dir):
            copy_image(source, out_class_dir / source.name)
            copied += 1
    return copied


def build_product_class_images(
    product_image_root: Path, product_metadata_json: Path, annotations_json: Path
) -> tuple[dict[str, list[Path]], list[dict[str, str]]]:
    metadata = load_json(product_metadata_json)
    coco = load_json(annotations_json)
    categories_by_name = {
        normalize_name(category["name"]): {
            "category_id": int(category["id"]),
            "category_name": str(category["name"]),
        }
        for category in coco["categories"]
    }

    product_images_by_class: dict[str, list[Path]] = {}
    skipped_products: list[dict[str, str]] = []

    for product in metadata["products"]:
        if not product.get("has_images"):
            continue

        product_name = str(product.get("product_name", ""))
        product_code = str(product.get("product_code", ""))
        category = categories_by_name.get(normalize_name(product_name))
        if category is None:
            skipped_products.append(
                {
                    "product_code": product_code,
                    "product_name": product_name,
                    "reason": "no_exact_category_name_match",
                }
            )
            continue

        barcode_dir = product_image_root / product_code
        if not barcode_dir.is_dir():
            skipped_products.append(
                {
                    "product_code": product_code,
                    "product_name": product_name,
                    "reason": "missing_barcode_directory",
                }
            )
            continue

        image_paths = list_images(barcode_dir)
        if not image_paths:
            skipped_products.append(
                {
                    "product_code": product_code,
                    "product_name": product_name,
                    "reason": "no_supported_images",
                }
            )
            continue

        class_name = class_dir_name(category["category_id"], category["category_name"])
        product_images_by_class.setdefault(class_name, []).extend(image_paths)

    for class_name in product_images_by_class:
        product_images_by_class[class_name] = sorted(product_images_by_class[class_name])

    return product_images_by_class, skipped_products


def quantile_cap(values: list[int], quantile: float) -> int:
    if not values:
        return 0
    clamped = min(max(quantile, 0.0), 1.0)
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * clamped) - 1))
    return ordered[index]


def is_top_product_image(path: Path) -> bool:
    lowered = path.stem.lower()
    tokens = lowered.replace("-", "_").split("_")
    return "top" in tokens or lowered.endswith("top")


def build_repeated_shelf_pool(
    shelf_paths: list[Path], max_total_copies: int, rng: random.Random
) -> list[tuple[Path, int]]:
    if not shelf_paths or max_total_copies <= 0:
        return []

    ordered = shelf_paths[:]
    rng.shuffle(ordered)
    pool: list[tuple[Path, int]] = []
    for copy_index in range(max_total_copies):
        for source in ordered:
            pool.append((source, copy_index))
    return pool


def choose_target_total(
    shelf_count: int,
    product_count: int,
    shelf_fraction: float,
    min_per_class: int,
    cap_count: int,
    max_shelf_copies: int,
) -> int:
    max_total_possible = shelf_count * max_shelf_copies + product_count
    if max_total_possible <= 0:
        return 0

    raw_total = shelf_count + product_count
    target_total = max(1, raw_total, min_per_class)
    if cap_count > 0:
        target_total = min(target_total, cap_count)
    return min(target_total, max_total_possible)


def fill_to_target(
    target_total: int,
    shelf_pool: list[tuple[Path, int]],
    product_pool: list[Path],
    shelf_fraction: float,
) -> tuple[list[tuple[Path, int]], list[Path]]:
    selected_shelf: list[tuple[Path, int]] = []
    selected_product: list[Path] = []

    desired_shelf = min(len(shelf_pool), int(math.ceil(target_total * shelf_fraction)))
    desired_product = min(len(product_pool), max(0, target_total - desired_shelf))

    selected_shelf.extend(shelf_pool[:desired_shelf])
    selected_product.extend(product_pool[:desired_product])

    shelf_index = desired_shelf
    product_index = desired_product

    while len(selected_shelf) + len(selected_product) < target_total:
        total_selected = len(selected_shelf) + len(selected_product)
        current_shelf_fraction = (
            len(selected_shelf) / total_selected if total_selected > 0 else 0.0
        )

        if current_shelf_fraction < shelf_fraction and shelf_index < len(shelf_pool):
            selected_shelf.append(shelf_pool[shelf_index])
            shelf_index += 1
            continue

        if product_index < len(product_pool):
            selected_product.append(product_pool[product_index])
            product_index += 1
            continue

        if shelf_index < len(shelf_pool):
            selected_shelf.append(shelf_pool[shelf_index])
            shelf_index += 1
            continue

        break

    return selected_shelf, selected_product


def make_duplicate_name(source: Path, copy_index: int) -> str:
    if copy_index == 0:
        return source.name
    return f"{source.stem}__dup{copy_index:02d}{source.suffix.lower()}"


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    shelf_train_root = args.shelf_train_root.resolve()
    product_image_root = args.product_image_root.resolve()
    product_metadata_json = args.product_metadata_json.resolve()
    annotations_json = args.annotations_json.resolve()
    val_root = args.val_root.resolve()
    output_root = args.output_root.resolve()

    if not shelf_train_root.is_dir():
        raise FileNotFoundError(f"Missing shelf train root: {shelf_train_root}")
    if not product_image_root.is_dir():
        raise FileNotFoundError(f"Missing product image root: {product_image_root}")
    if not product_metadata_json.is_file():
        raise FileNotFoundError(f"Missing product metadata JSON: {product_metadata_json}")
    if not annotations_json.is_file():
        raise FileNotFoundError(f"Missing annotations JSON: {annotations_json}")
    if not val_root.is_dir():
        raise FileNotFoundError(f"Missing val root: {val_root}")
    if args.max_shelf_copies < 1:
        raise ValueError("--max-shelf-copies must be at least 1")
    if not 0.0 <= args.target_shelf_fraction <= 1.0:
        raise ValueError("--target-shelf-fraction must be between 0 and 1")

    ensure_empty_output_root(output_root, args.overwrite)
    (output_root / "train").mkdir(parents=True, exist_ok=True)
    (output_root / "val").mkdir(parents=True, exist_ok=True)
    (output_root / "metadata").mkdir(parents=True, exist_ok=True)

    shelf_class_dirs = list_class_dirs(shelf_train_root)
    product_images_by_class, skipped_products = build_product_class_images(
        product_image_root=product_image_root,
        product_metadata_json=product_metadata_json,
        annotations_json=annotations_json,
    )
    val_class_dirs = list_class_dirs(val_root)
    class_names = sorted(set(shelf_class_dirs) | set(product_images_by_class) | set(val_class_dirs))

    raw_class_counts: list[int] = []
    raw_counts_by_class: dict[str, dict[str, int]] = {}
    for class_name in class_names:
        shelf_count = len(list_images(shelf_class_dirs[class_name])) if class_name in shelf_class_dirs else 0
        product_count = len(product_images_by_class.get(class_name, []))
        raw_total = shelf_count + product_count
        raw_class_counts.append(raw_total)
        raw_counts_by_class[class_name] = {
            "shelf": shelf_count,
            "product": product_count,
            "raw_total": raw_total,
        }

    cap_count = quantile_cap(raw_class_counts, args.max_per_class_quantile)
    copied_val_images = copy_val_split(val_root, output_root)

    class_reports: list[dict[str, object]] = []
    overall_counter = Counter()
    missing_train_classes: list[str] = []

    for class_name in class_names:
        shelf_paths = list_images(shelf_class_dirs[class_name]) if class_name in shelf_class_dirs else []
        product_paths = product_images_by_class.get(class_name, [])[:]

        regular_product_paths = [path for path in product_paths if not is_top_product_image(path)]
        top_product_paths = [path for path in product_paths if is_top_product_image(path)]

        rng.shuffle(shelf_paths)
        rng.shuffle(regular_product_paths)
        rng.shuffle(top_product_paths)

        raw_total = len(shelf_paths) + len(product_paths)
        target_total = choose_target_total(
            shelf_count=len(shelf_paths),
            product_count=len(product_paths),
            shelf_fraction=args.target_shelf_fraction,
            min_per_class=args.min_per_class,
            cap_count=cap_count,
            max_shelf_copies=args.max_shelf_copies,
        )

        overrepresented = raw_total > target_total
        product_pool = regular_product_paths if overrepresented else regular_product_paths + top_product_paths
        shelf_pool = build_repeated_shelf_pool(
            shelf_paths=shelf_paths,
            max_total_copies=args.max_shelf_copies,
            rng=rng,
        )

        selected_shelf, selected_product = fill_to_target(
            target_total=target_total,
            shelf_pool=shelf_pool,
            product_pool=product_pool,
            shelf_fraction=args.target_shelf_fraction,
        )

        out_class_dir = output_root / "train" / class_name
        out_class_dir.mkdir(parents=True, exist_ok=True)

        shelf_duplicate_copies = 0
        per_source_copy_counter = Counter()

        for source, copy_index in selected_shelf:
            destination = out_class_dir / make_duplicate_name(source, copy_index)
            copy_image(source, destination)
            per_source_copy_counter[str(source)] += 1
            if copy_index > 0:
                shelf_duplicate_copies += 1

        for source in selected_product:
            copy_image(source, out_class_dir / source.name)

        selected_total = len(selected_shelf) + len(selected_product)
        if selected_total == 0:
            missing_train_classes.append(class_name)

        overall_counter["selected_shelf_images"] += len(selected_shelf)
        overall_counter["selected_product_images"] += len(selected_product)
        overall_counter["selected_total_images"] += selected_total
        overall_counter["selected_duplicate_shelf_images"] += shelf_duplicate_copies
        overall_counter["excluded_top_product_images"] += len(top_product_paths) if overrepresented else 0

        class_reports.append(
            {
                "class_name": class_name,
                "available_shelf": len(shelf_paths),
                "available_product_total": len(product_paths),
                "available_product_regular": len(regular_product_paths),
                "available_product_top": len(top_product_paths),
                "raw_total": raw_total,
                "target_total": target_total,
                "selected_total": selected_total,
                "selected_shelf": len(selected_shelf),
                "selected_product": len(selected_product),
                "selected_shelf_fraction": (
                    round(len(selected_shelf) / selected_total, 4) if selected_total else None
                ),
                "overrepresented_trimmed": overrepresented,
                "excluded_top_product_images": len(top_product_paths) if overrepresented else 0,
                "shelf_duplicate_copies_added": shelf_duplicate_copies,
                "max_copies_of_any_single_shelf_image": max(per_source_copy_counter.values(), default=0),
                "train_class_dir": str(out_class_dir.relative_to(output_root)),
            }
        )

    summary = {
        "shelf_train_root": str(shelf_train_root),
        "product_image_root": str(product_image_root),
        "product_metadata_json": str(product_metadata_json),
        "annotations_json": str(annotations_json),
        "val_root": str(val_root),
        "output_root": str(output_root),
        "class_count": len(class_names),
        "copied_val_images": copied_val_images,
        "target_shelf_fraction": args.target_shelf_fraction,
        "min_per_class": args.min_per_class,
        "max_shelf_copies": args.max_shelf_copies,
        "max_per_class_quantile": args.max_per_class_quantile,
        "resolved_per_class_cap": cap_count,
        "selected_shelf_images": overall_counter["selected_shelf_images"],
        "selected_product_images": overall_counter["selected_product_images"],
        "selected_total_images": overall_counter["selected_total_images"],
        "selected_shelf_fraction_overall": (
            round(
                overall_counter["selected_shelf_images"] / overall_counter["selected_total_images"], 4
            )
            if overall_counter["selected_total_images"]
            else None
        ),
        "selected_product_fraction_overall": (
            round(
                overall_counter["selected_product_images"] / overall_counter["selected_total_images"], 4
            )
            if overall_counter["selected_total_images"]
            else None
        ),
        "selected_duplicate_shelf_images": overall_counter["selected_duplicate_shelf_images"],
        "excluded_top_product_images": overall_counter["excluded_top_product_images"],
        "skipped_original_products": len(skipped_products),
        "missing_train_classes": missing_train_classes,
        "missing_train_class_count": len(missing_train_classes),
    }

    (output_root / "metadata" / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "class_reports.json").write_text(
        json.dumps(class_reports, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "raw_counts_by_class.json").write_text(
        json.dumps(raw_counts_by_class, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (output_root / "metadata" / "skipped_original_products.json").write_text(
        json.dumps(skipped_products, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
CV_ROOT = ROOT.parent
PAAL_ROOT = CV_ROOT / "paal"
DEFAULT_DATASET_ROOT = PAAL_ROOT / "generated_yolo_dataset"
DEFAULT_METADATA_JSON = PAAL_ROOT / "metadata.json"
DEFAULT_OUTPUT_ROOT = ROOT / "extracted_shelf_product"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp")


@dataclass(frozen=True)
class YoloBox:
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract all shelf-image matches for a product from a YOLO detection dataset. "
            "Copies the full shelf images and can also crop matched boxes."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="YOLO dataset root containing dataset.yaml, images/, and labels/.",
    )
    parser.add_argument(
        "--metadata-json",
        type=Path,
        default=DEFAULT_METADATA_JSON,
        help="Product metadata JSON used to resolve product name/code.",
    )
    parser.add_argument(
        "--product-name",
        type=str,
        help="Exact product name from metadata/dataset.yaml.",
    )
    parser.add_argument(
        "--product-code",
        type=str,
        help="Product barcode/product_code from metadata.json.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Output directory to create.",
    )
    parser.add_argument(
        "--mode",
        choices=("images", "crops", "both"),
        default="both",
        help="Whether to copy full shelf images, crop detections, or both.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output directory first if it already exists.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_name(value: str) -> str:
    return " ".join(str(value).upper().split())


def load_dataset_names(dataset_yaml: Path) -> dict[int, str]:
    text = dataset_yaml.read_text(encoding="utf-8")
    names: dict[int, str] = {}
    in_names = False

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped == "names:":
            in_names = True
            continue
        if in_names and not raw_line.startswith("  "):
            break
        if not in_names:
            continue

        key, _, value = stripped.partition(":")
        if not _:
            continue
        class_id = int(key.strip())
        name = value.strip().strip('"').strip("'")
        names[class_id] = name

    if not names:
        raise ValueError(f"No class names found in dataset yaml: {dataset_yaml}")
    return names


def ensure_output_root(output_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise FileExistsError(
                f"Output root already exists: {output_root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)


def index_metadata_products(metadata_json: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    metadata = load_json(metadata_json)
    by_name: dict[str, dict] = {}
    by_code: dict[str, dict] = {}

    for product in metadata["products"]:
        product_name = str(product.get("product_name", ""))
        product_code = str(product.get("product_code", ""))
        normalized = normalize_name(product_name)
        if normalized:
            by_name[normalized] = product
        if product_code:
            by_code[product_code] = product

    return by_name, by_code


def resolve_target_product(
    metadata_json: Path,
    dataset_names: dict[int, str],
    product_name: str | None,
    product_code: str | None,
) -> tuple[dict, int]:
    metadata_by_name, metadata_by_code = index_metadata_products(metadata_json)

    if not product_name and not product_code:
        raise ValueError("Pass either --product-name or --product-code.")

    product: dict | None = None
    if product_code:
        product = metadata_by_code.get(product_code)
        if product is None:
            raise ValueError(f"Product code not found in metadata: {product_code}")
    else:
        normalized_name = normalize_name(product_name or "")
        product = metadata_by_name.get(normalized_name)
        if product is None:
            raise ValueError(f"Product name not found in metadata: {product_name}")

    target_name = str(product["product_name"])
    normalized_target_name = normalize_name(target_name)

    matching_class_ids = [
        class_id
        for class_id, dataset_name in dataset_names.items()
        if normalize_name(dataset_name) == normalized_target_name
    ]
    if not matching_class_ids:
        raise ValueError(f"Product exists in metadata but not dataset.yaml: {target_name}")
    if len(matching_class_ids) > 1:
        raise ValueError(
            f"Multiple dataset class IDs matched {target_name!r}: {matching_class_ids}"
        )

    return product, matching_class_ids[0]


def parse_label_file(path: Path) -> list[YoloBox]:
    boxes: list[YoloBox] = []
    if not path.is_file():
        return boxes

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected 5 YOLO fields in {path}, got: {line}")
        boxes.append(
            YoloBox(
                class_id=int(parts[0]),
                x_center=float(parts[1]),
                y_center=float(parts[2]),
                width=float(parts[3]),
                height=float(parts[4]),
            )
        )
    return boxes


def iter_label_files(labels_root: Path) -> Iterable[tuple[str, Path]]:
    for split_dir in sorted(path for path in labels_root.iterdir() if path.is_dir()):
        split = split_dir.name
        for label_path in sorted(split_dir.glob("*.txt")):
            yield split, label_path


def find_image_for_label(images_root: Path, split: str, stem: str) -> Path:
    split_root = images_root / split
    for suffix in IMAGE_SUFFIXES:
        candidate = split_root / f"{stem}{suffix}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find image for label stem {stem!r} in split {split!r}")


def copy_if_needed(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copy2(source, destination)


def yolo_box_to_xyxy(box: YoloBox, width: int, height: int) -> tuple[int, int, int, int]:
    x_center = box.x_center * width
    y_center = box.y_center * height
    box_width = box.width * width
    box_height = box.height * height

    left = max(0, min(width, int(round(x_center - box_width / 2))))
    top = max(0, min(height, int(round(y_center - box_height / 2))))
    right = max(0, min(width, int(round(x_center + box_width / 2))))
    bottom = max(0, min(height, int(round(y_center + box_height / 2))))
    return left, top, right, bottom


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    metadata_json = args.metadata_json.resolve()
    output_root = args.output_root.resolve()
    dataset_yaml = dataset_root / "dataset.yaml"
    labels_root = dataset_root / "labels"
    images_root = dataset_root / "images"

    if not dataset_root.is_dir():
        raise FileNotFoundError(f"Missing dataset root: {dataset_root}")
    if not metadata_json.is_file():
        raise FileNotFoundError(f"Missing metadata json: {metadata_json}")
    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Missing dataset yaml: {dataset_yaml}")
    if not labels_root.is_dir():
        raise FileNotFoundError(f"Missing labels root: {labels_root}")
    if not images_root.is_dir():
        raise FileNotFoundError(f"Missing images root: {images_root}")

    ensure_output_root(output_root, args.overwrite)
    dataset_names = load_dataset_names(dataset_yaml)
    product, target_class_id = resolve_target_product(
        metadata_json=metadata_json,
        dataset_names=dataset_names,
        product_name=args.product_name,
        product_code=args.product_code,
    )

    product_name = str(product["product_name"])
    product_code = str(product.get("product_code", ""))
    manifest_matches: list[dict] = []
    split_counts: dict[str, dict[str, int]] = {}
    image_module = None

    if args.mode in {"crops", "both"}:
        try:
            from PIL import Image as pil_image_module
        except ImportError as exc:
            raise ImportError(
                "Pillow is required for --mode crops/both. Install it or run with "
                "`uv run --with pillow python ...`."
            ) from exc
        image_module = pil_image_module

    for split, label_path in iter_label_files(labels_root):
        boxes = parse_label_file(label_path)
        matching_boxes = [box for box in boxes if box.class_id == target_class_id]
        if not matching_boxes:
            continue

        image_path = find_image_for_label(images_root=images_root, split=split, stem=label_path.stem)
        split_counts.setdefault(split, {"images": 0, "boxes": 0})
        split_counts[split]["images"] += 1
        split_counts[split]["boxes"] += len(matching_boxes)

        if args.mode in {"images", "both"}:
            destination = output_root / "images" / split / image_path.name
            copy_if_needed(image_path, destination)

        matched_label_path = output_root / "matched_labels" / split / label_path.name
        matched_label_path.parent.mkdir(parents=True, exist_ok=True)
        matched_label_path.write_text(
            "\n".join(
                f"{box.class_id} {box.x_center:.6f} {box.y_center:.6f} {box.width:.6f} {box.height:.6f}"
                for box in matching_boxes
            )
            + "\n",
            encoding="utf-8",
        )

        crop_records: list[dict[str, object]] = []
        if args.mode in {"crops", "both"}:
            with image_module.open(image_path) as image:
                rgb_image = image.convert("RGB")
                image_width, image_height = rgb_image.size
                for index, box in enumerate(matching_boxes, start=1):
                    left, top, right, bottom = yolo_box_to_xyxy(box, image_width, image_height)
                    if right <= left or bottom <= top:
                        continue
                    crop = rgb_image.crop((left, top, right, bottom))
                    crop_name = f"{label_path.stem}__box{index:03d}.jpg"
                    crop_path = output_root / "crops" / split / crop_name
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    crop.save(crop_path, format="JPEG", quality=95)
                    crop_records.append(
                        {
                            "crop_path": str(crop_path.relative_to(output_root)),
                            "xyxy": [left, top, right, bottom],
                        }
                    )

        manifest_matches.append(
            {
                "split": split,
                "image_path": str(image_path),
                "copied_image_path": (
                    str((output_root / "images" / split / image_path.name).relative_to(output_root))
                    if args.mode in {"images", "both"}
                    else None
                ),
                "matched_label_path": str(matched_label_path.relative_to(output_root)),
                "match_count": len(matching_boxes),
                "boxes": [asdict(box) for box in matching_boxes],
                "crops": crop_records,
            }
        )

    summary = {
        "product_name": product_name,
        "product_code": product_code,
        "target_class_id": target_class_id,
        "dataset_root": str(dataset_root),
        "metadata_json": str(metadata_json),
        "output_root": str(output_root),
        "mode": args.mode,
        "has_images_in_metadata": bool(product.get("has_images")),
        "image_types": list(product.get("image_types", [])),
        "matched_shelf_images": sum(item["images"] for item in split_counts.values()),
        "matched_boxes": sum(item["boxes"] for item in split_counts.values()),
        "splits": split_counts,
        "matches": manifest_matches,
    }

    (output_root / "manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "matches"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

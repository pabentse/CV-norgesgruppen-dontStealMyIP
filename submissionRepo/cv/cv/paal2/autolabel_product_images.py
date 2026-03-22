from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, deque, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[1]
PRODUCT_IMAGE_DIR = ROOT / "NM_NGD_product_images"
COCO_JSON = ROOT / "train" / "annotations.json"
METADATA_JSON = PRODUCT_IMAGE_DIR / "metadata.json"
OUTPUT_ROOT = ROOT / "product_image_autolabel_dataset"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an auto-labeled auxiliary dataset from product reference images."
    )
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=int, default=245)
    parser.add_argument("--pad", type=int, default=2)
    parser.add_argument(
        "--preview-limit",
        type=int,
        default=48,
        help="Number of preview images with drawn boxes to save for spot-checking.",
    )
    return parser.parse_args()


def normalize_name(name: str) -> str:
    return " ".join(name.upper().split())


def slugify_name(name: str) -> str:
    keep = []
    for char in name.upper():
        if char.isalnum():
            keep.append(char)
        elif char in {" ", "-", "_"}:
            keep.append("_")
    slug = "".join(keep)
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug.strip("_") or "UNKNOWN"


def load_product_metadata() -> dict[str, dict]:
    with METADATA_JSON.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return {item["product_code"]: item for item in metadata["products"]}


def load_coco() -> dict:
    with COCO_JSON.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def build_category_lookup(coco: dict) -> tuple[dict[str, dict], dict[int, str]]:
    categories_by_name = {
        normalize_name(category["name"]): {
            "category_id": category["id"],
            "category_name": category["name"],
        }
        for category in coco["categories"]
    }
    category_names = {category["id"]: category["name"] for category in coco["categories"]}
    return categories_by_name, category_names


def build_product_code_lookup(coco: dict) -> dict[str, dict]:
    code_counts: dict[str, Counter] = defaultdict(Counter)
    code_names: dict[str, Counter] = defaultdict(Counter)

    for annotation in coco["annotations"]:
        product_code = annotation.get("product_code")
        if not product_code:
            continue
        code_counts[product_code][annotation["category_id"]] += 1
        product_name = annotation.get("product_name")
        if product_name:
            code_names[product_code][product_name] += 1

    mapping = {}
    for product_code, counts in code_counts.items():
        category_id, annotation_count = counts.most_common(1)[0]
        product_name = code_names[product_code].most_common(1)[0][0] if code_names[product_code] else ""
        mapping[product_code] = {
            "category_id": category_id,
            "category_name": product_name,
            "annotation_count": annotation_count,
        }
    return mapping


def is_background_pixel(rgb: tuple[int, int, int], threshold: int) -> bool:
    return rgb[0] >= threshold and rgb[1] >= threshold and rgb[2] >= threshold


def estimate_product_bbox(
    image: Image.Image, threshold: int, pad: int
) -> tuple[int, int, int, int]:
    image = image.convert("RGB")
    width, height = image.size
    pixels = image.load()

    background = [[False] * width for _ in range(height)]
    queue: deque[tuple[int, int]] = deque()

    def try_seed(x: int, y: int) -> None:
        if not background[y][x] and is_background_pixel(pixels[x, y], threshold):
            background[y][x] = True
            queue.append((x, y))

    for x in range(width):
        try_seed(x, 0)
        try_seed(x, height - 1)
    for y in range(height):
        try_seed(0, y)
        try_seed(width - 1, y)

    neighbors = ((1, 0), (-1, 0), (0, 1), (0, -1))
    while queue:
        x, y = queue.popleft()
        for dx, dy in neighbors:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height:
                if not background[ny][nx] and is_background_pixel(pixels[nx, ny], threshold):
                    background[ny][nx] = True
                    queue.append((nx, ny))

    xs: list[int] = []
    ys: list[int] = []
    for y in range(height):
        for x in range(width):
            if not background[y][x]:
                xs.append(x)
                ys.append(y)

    if not xs or not ys:
        return 0, 0, width, height

    x1 = max(0, min(xs) - pad)
    y1 = max(0, min(ys) - pad)
    x2 = min(width, max(xs) + pad + 1)
    y2 = min(height, max(ys) + pad + 1)
    return x1, y1, x2, y2


def xyxy_to_yolo(
    x1: int, y1: int, x2: int, y2: int, width: int, height: int
) -> tuple[float, float, float, float]:
    box_w = x2 - x1
    box_h = y2 - y1
    x_center = x1 + box_w / 2
    y_center = y1 + box_h / 2
    return x_center / width, y_center / height, box_w / width, box_h / height


def save_preview(image: Image.Image, bbox: tuple[int, int, int, int], destination: Path) -> None:
    preview = image.convert("RGB").copy()
    draw = ImageDraw.Draw(preview)
    draw.rectangle(bbox, outline="red", width=4)
    preview.save(destination)


def write_dataset_yaml(output_root: Path, category_names: dict[int, str]) -> None:
    lines = [
        f"path: {output_root.resolve()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for category_id in sorted(category_names):
        lines.append(f"  {category_id}: {category_names[category_id]}")
    (output_root / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def choose_split_codes(
    product_codes: list[str], val_fraction: float, seed: int
) -> tuple[set[str], set[str]]:
    rng = random.Random(seed)
    shuffled = sorted(product_codes)
    rng.shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_fraction))
    val_codes = set(shuffled[:val_count])
    train_codes = set(shuffled[val_count:])
    return train_codes, val_codes


def prepare_output_dirs(output_root: Path) -> dict[str, Path]:
    if output_root.exists():
        shutil.rmtree(output_root)

    paths = {
        "images_train": output_root / "images" / "train",
        "images_val": output_root / "images" / "val",
        "labels_train": output_root / "labels" / "train",
        "labels_val": output_root / "labels" / "val",
        "crops_train": output_root / "crops" / "train",
        "crops_val": output_root / "crops" / "val",
        "classification_train": output_root / "classification" / "train",
        "classification_val": output_root / "classification" / "val",
        "previews": output_root / "previews",
        "metadata": output_root / "metadata",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def collect_product_image_records(
    metadata_by_code: dict[str, dict],
    code_lookup: dict[str, dict],
    categories_by_name: dict[str, dict],
) -> tuple[list[dict], list[dict]]:
    usable_records: list[dict] = []
    skipped_records: list[dict] = []

    for product_code in sorted(metadata_by_code):
        metadata = metadata_by_code[product_code]
        product_dir = PRODUCT_IMAGE_DIR / product_code
        if not product_dir.is_dir():
            continue

        category = code_lookup.get(product_code)
        mapping_source = "annotations.product_code"
        if category is None:
            category = categories_by_name.get(normalize_name(metadata["product_name"]))
            mapping_source = "metadata.product_name"

        if category is None:
            skipped_records.append(
                {
                    "product_code": product_code,
                    "product_name": metadata["product_name"],
                    "reason": "no_category_mapping",
                }
            )
            continue

        image_paths = sorted(product_dir.glob("*.jpg"))
        if not image_paths:
            skipped_records.append(
                {
                    "product_code": product_code,
                    "product_name": metadata["product_name"],
                    "reason": "no_jpg_images",
                }
            )
            continue

        for image_path in image_paths:
            usable_records.append(
                {
                    "product_code": product_code,
                    "product_name": metadata["product_name"],
                    "image_type": image_path.stem,
                    "source_image": image_path,
                    "category_id": category["category_id"],
                    "category_name": category["category_name"] or metadata["product_name"],
                    "mapping_source": mapping_source,
                    "annotation_count": metadata.get("annotation_count", 0),
                    "corrected_count": metadata.get("corrected_count", 0),
                }
            )

    return usable_records, skipped_records


def main() -> None:
    args = parse_args()
    coco = load_coco()
    metadata_by_code = load_product_metadata()
    categories_by_name, category_names = build_category_lookup(coco)
    code_lookup = build_product_code_lookup(coco)
    output_dirs = prepare_output_dirs(OUTPUT_ROOT)

    usable_records, skipped_records = collect_product_image_records(
        metadata_by_code=metadata_by_code,
        code_lookup=code_lookup,
        categories_by_name=categories_by_name,
    )

    usable_codes = sorted({record["product_code"] for record in usable_records})
    train_codes, val_codes = choose_split_codes(
        product_codes=usable_codes,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )

    all_records = []
    preview_budget = args.preview_limit

    for record in usable_records:
        split = "val" if record["product_code"] in val_codes else "train"
        image = Image.open(record["source_image"]).convert("RGB")
        width, height = image.size
        x1, y1, x2, y2 = estimate_product_bbox(
            image=image,
            threshold=args.threshold,
            pad=args.pad,
        )
        yolo_bbox = xyxy_to_yolo(x1, y1, x2, y2, width, height)

        output_stem = f"{record['product_code']}_{record['image_type']}"
        image_output = output_dirs[f"images_{split}"] / f"{output_stem}.jpg"
        label_output = output_dirs[f"labels_{split}"] / f"{output_stem}.txt"
        crop_output = output_dirs[f"crops_{split}"] / f"{output_stem}.jpg"

        class_dir_name = f"{record['category_id']:03d}_{slugify_name(record['category_name'])}"
        class_crop_dir = output_dirs[f"classification_{split}"] / class_dir_name
        class_crop_dir.mkdir(parents=True, exist_ok=True)
        class_crop_output = class_crop_dir / f"{output_stem}.jpg"

        shutil.copy2(record["source_image"], image_output)
        image.crop((x1, y1, x2, y2)).save(crop_output)
        image.crop((x1, y1, x2, y2)).save(class_crop_output)
        label_output.write_text(
            f"{record['category_id']} "
            f"{yolo_bbox[0]:.6f} {yolo_bbox[1]:.6f} {yolo_bbox[2]:.6f} {yolo_bbox[3]:.6f}\n",
            encoding="utf-8",
        )

        preview_path = None
        if preview_budget > 0:
            preview_path = output_dirs["previews"] / f"{output_stem}_preview.jpg"
            save_preview(image, (x1, y1, x2, y2), preview_path)
            preview_budget -= 1

        all_records.append(
            {
                "product_code": record["product_code"],
                "product_name": record["product_name"],
                "image_type": record["image_type"],
                "category_id": record["category_id"],
                "category_name": record["category_name"],
                "mapping_source": record["mapping_source"],
                "annotation_count": record["annotation_count"],
                "corrected_count": record["corrected_count"],
                "split": split,
                "source_image": str(record["source_image"].relative_to(ROOT)),
                "generated_image": str(image_output.relative_to(ROOT)),
                "generated_label": str(label_output.relative_to(ROOT)),
                "crop_image": str(crop_output.relative_to(ROOT)),
                "classification_crop": str(class_crop_output.relative_to(ROOT)),
                "preview_image": str(preview_path.relative_to(ROOT)) if preview_path else None,
                "image_size": {"width": width, "height": height},
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_coco": [x1, y1, x2 - x1, y2 - y1],
                "bbox_yolo": [round(value, 6) for value in yolo_bbox],
            }
        )

    summary = {
        "output_root": str(OUTPUT_ROOT.relative_to(ROOT)),
        "total_categories_in_shelf_dataset": len(category_names),
        "mapped_product_codes": len({record["product_code"] for record in all_records}),
        "mapped_images": len(all_records),
        "train_product_codes": len(train_codes),
        "val_product_codes": len(val_codes),
        "train_images": sum(record["split"] == "train" for record in all_records),
        "val_images": sum(record["split"] == "val" for record in all_records),
        "skipped_product_codes": len(skipped_records),
        "mapping_sources": dict(Counter(record["mapping_source"] for record in all_records)),
        "image_types": dict(Counter(record["image_type"] for record in all_records)),
    }

    metadata_dir = output_dirs["metadata"]
    (metadata_dir / "records.json").write_text(
        json.dumps(all_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (metadata_dir / "skipped.json").write_text(
        json.dumps(skipped_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (metadata_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (metadata_dir / "split_product_codes.json").write_text(
        json.dumps(
            {"train": sorted(train_codes), "val": sorted(val_codes)},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    write_dataset_yaml(OUTPUT_ROOT, category_names)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote detection-ready dataset to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()

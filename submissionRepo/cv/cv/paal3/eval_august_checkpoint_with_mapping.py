#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import timm
import torch
from PIL import Image
from timm.data import resolve_model_data_config
from timm.data.transforms_factory import create_transform


DEFAULT_CHECKPOINT = Path("/home/aaa-onprem/cv/cv/paal3/fromAugust1452saturday.pt")
DEFAULT_MAPPING = Path("/home/aaa-onprem/cv/cv/paal3/classifier_label_mapping.json")
DEFAULT_DATASET_ROOT = Path("/home/aaa-onprem/cv/cv/paal3/classification_merged/val")
DEFAULT_BATCH = 64
DEFAULT_DEVICE = "cuda:1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate August classifier checkpoint on paal3 val using label mapping."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    return parser.parse_args()


def parse_category_id_from_folder(folder_name: str) -> int:
    return int(folder_name.split("_", 1)[0])


def load_checkpoint_model(checkpoint_path: Path, device: str):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]

    model = timm.create_model(
        "convnextv2_base",
        pretrained=False,
        num_classes=len(classes),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval().to(device)

    data_config = resolve_model_data_config(model)
    transform = create_transform(**data_config, is_training=False)

    return model, classes, transform, ckpt


def load_mapping(mapping_path: Path):
    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    rows = mapping["rows"]

    mapped_rows = [
        row
        for row in rows
        if row.get("mapped") and row.get("submission_category_id", -1) >= 0
    ]

    classifier_index_to_catid = {
        row["classifier_index"]: row["submission_category_id"] for row in mapped_rows
    }
    category_ids = sorted({row["submission_category_id"] for row in mapped_rows})
    catid_to_col = {cat_id: i for i, cat_id in enumerate(category_ids)}

    return classifier_index_to_catid, category_ids, catid_to_col, mapping


def collect_samples(data_root: Path):
    samples = []
    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        cat_id = parse_category_id_from_folder(class_dir.name)
        for image_path in sorted(class_dir.glob("*.jpg")):
            samples.append((image_path, cat_id, class_dir.name))
    return samples


def aggregate_probs_to_categories(
    probs: torch.Tensor,
    classifier_index_to_catid: dict[int, int],
    catid_to_col: dict[int, int],
) -> torch.Tensor:
    batch_size = probs.shape[0]
    num_categories = len(catid_to_col)
    out = torch.zeros((batch_size, num_categories), dtype=probs.dtype, device=probs.device)

    for cls_idx, cat_id in classifier_index_to_catid.items():
        out[:, catid_to_col[cat_id]] += probs[:, cls_idx]

    return out


def evaluate(
    model,
    transform,
    samples,
    classifier_index_to_catid,
    category_ids,
    catid_to_col,
    batch_size,
    device,
):
    total = 0
    top1_correct = 0
    top5_correct = 0
    skipped = 0
    unmapped_mass_sum = 0.0
    misses = []

    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            batch = samples[start : start + batch_size]

            imgs = []
            gt_cols = []
            meta = []

            for image_path, gt_cat_id, class_dir_name in batch:
                if gt_cat_id not in catid_to_col:
                    skipped += 1
                    continue

                image = Image.open(image_path).convert("RGB")
                imgs.append(transform(image))
                gt_cols.append(catid_to_col[gt_cat_id])
                meta.append((image_path.name, gt_cat_id, class_dir_name))

            if not imgs:
                continue

            x = torch.stack(imgs).to(device)
            logits = model(x)
            probs = logits.softmax(dim=1)

            mapped_probs = aggregate_probs_to_categories(
                probs, classifier_index_to_catid, catid_to_col
            )
            mapped_mass = mapped_probs.sum(dim=1)
            unmapped_mass_sum += float((1.0 - mapped_mass).sum().item())

            top1_idx = mapped_probs.argmax(dim=1).cpu()
            top5_idx = mapped_probs.topk(min(5, mapped_probs.shape[1]), dim=1).indices.cpu()
            gt_tensor = torch.tensor(gt_cols)

            top1_correct += int((top1_idx == gt_tensor).sum().item())
            top5_correct += int((top5_idx == gt_tensor.unsqueeze(1)).any(dim=1).sum().item())
            total += len(gt_cols)

            if len(misses) < 20:
                for i, (fname, gt_cat_id, class_dir_name) in enumerate(meta):
                    pred_cat_id = category_ids[top1_idx[i].item()]
                    if pred_cat_id != gt_cat_id:
                        pred_top5_cat_ids = [category_ids[j] for j in top5_idx[i].tolist()]
                        misses.append(
                            {
                                "file": fname,
                                "true_category_id": gt_cat_id,
                                "true_class_dir": class_dir_name,
                                "pred_category_id": pred_cat_id,
                                "top5_category_ids": pred_top5_cat_ids,
                                "mapped_mass": round(float(mapped_mass[i].item()), 6),
                            }
                        )
                        if len(misses) >= 20:
                            break

    return {
        "evaluated_images": total,
        "skipped_images_unmapped_gt": skipped,
        "top1": top1_correct / total if total else None,
        "top5": top5_correct / total if total else None,
        "avg_unmapped_probability_mass": unmapped_mass_sum / total if total else None,
        "sample_misses": misses,
    }


def main() -> None:
    args = parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    model, classes, transform, ckpt = load_checkpoint_model(args.checkpoint, device)
    classifier_index_to_catid, category_ids, catid_to_col, mapping = load_mapping(args.mapping)
    samples = collect_samples(args.data)

    results = evaluate(
        model=model,
        transform=transform,
        samples=samples,
        classifier_index_to_catid=classifier_index_to_catid,
        category_ids=category_ids,
        catid_to_col=catid_to_col,
        batch_size=args.batch,
        device=device,
    )

    summary = {
        "checkpoint": str(args.checkpoint),
        "dataset_root": str(args.data),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_saved_val_top1": ckpt.get("val_top1"),
        "checkpoint_num_outputs": len(classes),
        "mapping_total_outputs": mapping.get("total_classifier_outputs"),
        "mapping_mapped_outputs": mapping.get("mapped_outputs"),
        "mapping_unmapped_outputs": mapping.get("unmapped_outputs"),
        "mapped_submission_categories": len(category_ids),
        **results,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a single-class detector on a random sample of shelf images."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/home/aaa-onprem/bestDetectionModelSingleclass/best.pt"),
        help="Path to detector weights.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("/home/aaa-onprem/cv/cv/paal/train/images"),
        help="Directory with shelf images.",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("/home/aaa-onprem/cv/cv/paal/train/annotations.json"),
        help="COCO annotations.json path.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10,
        help="Number of random images to evaluate.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for image sampling.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.05,
        help="Detector confidence threshold.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1000,
        help="Inference image size.",
    )
    parser.add_argument(
        "--device",
        default="0",
        help="Device for Ultralytics, e.g. 0, 1, cpu.",
    )
    return parser.parse_args()


def load_coco(annotations_path: Path) -> tuple[dict[int, dict], dict[int, list[dict]]]:
    data = json.loads(annotations_path.read_text(encoding="utf-8"))
    images_by_id = {int(img["id"]): img for img in data["images"]}
    anns_by_image: dict[int, list[dict]] = {}

    for ann in data["annotations"]:
        image_id = int(ann["image_id"])
        anns_by_image.setdefault(image_id, []).append(ann)

    return images_by_id, anns_by_image


def coco_bbox_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def xyxy_iou(box1: list[float], box2: list[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0.0 else 0.0


def compute_ap(tp_flags: list[int], fp_flags: list[int], total_gt: int) -> float:
    if total_gt == 0:
        return 0.0

    tp = np.cumsum(np.asarray(tp_flags, dtype=np.float64))
    fp = np.cumsum(np.asarray(fp_flags, dtype=np.float64))

    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, 1.0)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return float(ap)


def main() -> None:
    args = parse_args()
    images_by_id, anns_by_image = load_coco(args.annotations)

    all_image_ids = sorted(images_by_id.keys())
    rng = random.Random(args.seed)
    sample_ids = sorted(rng.sample(all_image_ids, min(args.sample_size, len(all_image_ids))))

    model = YOLO(str(args.model))

    all_predictions: list[dict] = []
    total_gt = 0

    print(f"Evaluating {len(sample_ids)} random images")
    print(f"Model: {args.model}")
    print(f"Seed: {args.seed}")
    print()

    for image_id in sample_ids:
        img_info = images_by_id[image_id]
        image_path = args.images_dir / img_info["file_name"]
        gt_anns = anns_by_image.get(image_id, [])
        total_gt += len(gt_anns)

        results = model.predict(
            source=str(image_path),
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )

        pred_count = 0
        for result in results:
            if result.boxes is None:
                continue

            xyxy = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()

            for box, conf in zip(xyxy, confs, strict=True):
                all_predictions.append(
                    {
                        "image_id": image_id,
                        "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                        "score": float(conf),
                    }
                )
                pred_count += 1

        print(
            f"{img_info['file_name']}: GT={len(gt_anns)} preds={pred_count}"
        )

    # Detection-only matching: ignore category_id
    used_gt: dict[int, set[int]] = {image_id: set() for image_id in sample_ids}
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    sorted_predictions = sorted(all_predictions, key=lambda x: x["score"], reverse=True)

    for pred in sorted_predictions:
        image_id = pred["image_id"]
        gt_anns = anns_by_image.get(image_id, [])

        best_iou = 0.0
        best_idx = -1

        for idx, ann in enumerate(gt_anns):
            if idx in used_gt[image_id]:
                continue
            gt_box = coco_bbox_to_xyxy(ann["bbox"])
            iou = xyxy_iou(pred["box"], gt_box)
            if iou > best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0 and best_iou >= 0.5:
            used_gt[image_id].add(best_idx)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    ap50 = compute_ap(tp_flags, fp_flags, total_gt)
    tp = int(sum(tp_flags))
    fp = int(sum(fp_flags))
    fn = total_gt - tp

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / total_gt if total_gt else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )

    print()
    print("Detection-only sample metrics")
    print(f"Total GT boxes: {total_gt}")
    print(f"Total predictions: {len(sorted_predictions)}")
    print(f"TP: {tp}  FP: {fp}  FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"AP@0.5:    {ap50:.4f}")


if __name__ == "__main__":
    main()
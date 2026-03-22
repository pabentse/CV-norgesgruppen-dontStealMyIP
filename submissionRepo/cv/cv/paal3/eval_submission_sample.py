from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_ground_truth(
    annotations_path: Path, chosen_ids: set[int]
) -> dict[int, list[dict[str, object]]]:
    annotations = json.loads(annotations_path.read_text(encoding="utf-8"))
    gt_by_image = {image_id: [] for image_id in chosen_ids}
    for annotation in annotations["annotations"]:
        image_id = int(annotation["image_id"])
        if image_id not in gt_by_image:
            continue
        gt_by_image[image_id].append(
            {
                "bbox": [float(value) for value in annotation["bbox"]],
                "category_id": int(annotation["category_id"]),
            }
        )
    return gt_by_image


def image_path_for_id(images_dir: Path, image_id: int) -> Path:
    return images_dir / f"img_{image_id:05d}.jpg"


def iou_coco(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    union_area = aw * ah + bw * bh - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area


def compute_ap(tp_flags: list[int], fp_flags: list[int], total_gt: int) -> float:
    if total_gt <= 0:
        return 0.0
    tp = np.cumsum(np.asarray(tp_flags, dtype=np.float64))
    fp = np.cumsum(np.asarray(fp_flags, dtype=np.float64))
    recall = tp / float(total_gt)
    precision = tp / np.maximum(tp + fp, 1.0)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for index in range(mpre.size - 1, 0, -1):
        mpre[index - 1] = max(mpre[index - 1], mpre[index])
    changing = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changing + 1] - mrec[changing]) * mpre[changing + 1]))


def evaluate_detection_ap(
    predictions: list[dict[str, object]],
    gt_by_image: dict[int, list[dict[str, object]]],
) -> float:
    total_gt = sum(len(items) for items in gt_by_image.values())
    used = {image_id: set() for image_id in gt_by_image}
    tp_flags: list[int] = []
    fp_flags: list[int] = []

    for prediction in sorted(predictions, key=lambda item: float(item["score"]), reverse=True):
        image_id = int(prediction["image_id"])
        best_iou = 0.0
        best_index = -1
        for index, gt in enumerate(gt_by_image[image_id]):
            if index in used[image_id]:
                continue
            score = iou_coco(prediction["bbox"], gt["bbox"])
            if score > best_iou:
                best_iou = score
                best_index = index
        if best_index >= 0 and best_iou >= 0.5:
            used[image_id].add(best_index)
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)

    return compute_ap(tp_flags, fp_flags, total_gt)


def evaluate_classification_map(
    predictions: list[dict[str, object]],
    gt_by_image: dict[int, list[dict[str, object]]],
) -> float:
    categories = sorted(
        {
            int(gt["category_id"])
            for image_items in gt_by_image.values()
            for gt in image_items
        }
    )
    ap_values: list[float] = []

    for category_id in categories:
        category_predictions = [
            prediction
            for prediction in predictions
            if int(prediction["category_id"]) == category_id
        ]
        total_gt = sum(
            1
            for image_items in gt_by_image.values()
            for gt in image_items
            if int(gt["category_id"]) == category_id
        )
        used = {image_id: set() for image_id in gt_by_image}
        tp_flags: list[int] = []
        fp_flags: list[int] = []

        for prediction in sorted(
            category_predictions, key=lambda item: float(item["score"]), reverse=True
        ):
            image_id = int(prediction["image_id"])
            best_iou = 0.0
            best_index = -1
            for index, gt in enumerate(gt_by_image[image_id]):
                if index in used[image_id]:
                    continue
                if int(gt["category_id"]) != category_id:
                    continue
                score = iou_coco(prediction["bbox"], gt["bbox"])
                if score > best_iou:
                    best_iou = score
                    best_index = index
            if best_index >= 0 and best_iou >= 0.5:
                used[image_id].add(best_index)
                tp_flags.append(1)
                fp_flags.append(0)
            else:
                tp_flags.append(0)
                fp_flags.append(1)

        ap_values.append(compute_ap(tp_flags, fp_flags, total_gt))

    if not ap_values:
        return 0.0
    return float(sum(ap_values) / len(ap_values))


def make_prediction(
    image_id: int,
    category_id: int,
    bbox_xyxy: tuple[float, float, float, float],
    score: float,
) -> dict[str, object]:
    x1, y1, x2, y2 = bbox_xyxy
    return {
        "image_id": image_id,
        "category_id": int(category_id),
        "bbox": [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)],
        "score": float(score),
    }


def main() -> None:
    args = parse_args()
    submission_dir = args.submission_dir.resolve()

    import sys

    sys.path.insert(0, str(submission_dir))
    import run as submission_run  # noqa: PLC0415

    image_paths = sorted(args.images_dir.glob("img_*.jpg"))
    if args.sample_size > len(image_paths):
        raise ValueError("sample size exceeds available image count")

    sampled_paths = random.Random(args.seed).sample(image_paths, args.sample_size)
    sampled_ids = {
        int(path.stem.split("_")[-1])
        for path in sampled_paths
    }
    gt_by_image = load_ground_truth(args.annotations, sampled_ids)

    config = submission_run.load_config(submission_dir / "config.json")
    detector = submission_run.make_session(submission_dir / str(config["detector_model"]))
    classifier_simple = submission_run.make_session(submission_dir / "classifier_simple.onnx")
    classifier_aug = submission_run.make_session(submission_dir / "classifier_aug.onnx")

    classifier_input_size = int(config["classifier_input_size"])
    crop_expansion = float(config["crop_expansion"])
    detector_confidence = float(config["detector_confidence"])
    classifier_weights = np.asarray(config["classifier_weights"], dtype=np.float32)
    classifier_confidence_min = float(config.get("classifier_confidence_min", 0.0))

    variants: dict[str, list[dict[str, object]]] = {
        "gated_keep_355": [],
        "gated_drop_355": [],
    }

    removed_unknown = 0
    kept_unknown = 0
    removed_low_conf = 0

    for image_path in sorted(sampled_paths):
        image_id = int(image_path.stem.split("_")[-1])
        image, detections = submission_run.predict_detector(
            detector, image_path, detector_confidence
        )
        width, height = image.size

        for box_xyxy, det_score in detections:
            expanded_box = submission_run.expand_box(box_xyxy, width, height, crop_expansion)
            crop = image.crop(tuple(int(value) for value in expanded_box))
            if crop.size[0] < 2 or crop.size[1] < 2:
                continue

            category_id, cls_confidence = submission_run.classify_crop(
                crop,
                [classifier_simple, classifier_aug],
                classifier_weights,
                classifier_input_size,
            )

            if cls_confidence < classifier_confidence_min:
                removed_low_conf += 1
                continue

            prediction = make_prediction(
                image_id, category_id, box_xyxy, det_score * cls_confidence
            )
            variants["gated_keep_355"].append(prediction)

            if category_id == 355:
                kept_unknown += 1
                removed_unknown += 1
                continue

            variants["gated_drop_355"].append(prediction)

    results: dict[str, object] = {
        "sample_size": args.sample_size,
        "seed": args.seed,
        "sampled_image_ids": sorted(sampled_ids),
        "removed_low_confidence_boxes": removed_low_conf,
        "predictions_with_category_355_after_gate": kept_unknown,
        "removed_category_355_boxes": removed_unknown,
        "variants": {},
    }

    for name, predictions in variants.items():
        detection_ap = evaluate_detection_ap(predictions, gt_by_image)
        classification_map = evaluate_classification_map(predictions, gt_by_image)
        results["variants"][name] = {
            "predictions": len(predictions),
            "detection_ap50": detection_ap,
            "classification_map50": classification_map,
            "hybrid_score": 0.7 * detection_ap + 0.3 * classification_map,
        }

    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

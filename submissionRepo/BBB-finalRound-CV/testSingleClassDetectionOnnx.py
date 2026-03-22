#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort

PAD_VALUE = 114


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate an ONNX single-class detector on a random sample of shelf images."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/home/aaa-onprem/cv/cv/submission_combo_candidate_det06553/model.onnx"),
        help="Path to detector ONNX model.",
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


def make_session(model_path: Path) -> ort.InferenceSession:
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    providers = [provider for provider in requested if provider in available]
    if not providers:
        raise RuntimeError("No supported ONNX Runtime providers are available")
    return ort.InferenceSession(str(model_path), providers=providers)


def input_hw(session: ort.InferenceSession) -> tuple[int, int]:
    shape = session.get_inputs()[0].shape
    if len(shape) != 4:
        raise ValueError(f"Unexpected ONNX input shape: {shape}")
    height, width = shape[2], shape[3]
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError(f"Dynamic ONNX input shape is unsupported: {shape}")
    return int(height), int(width)


def input_dtype(session: ort.InferenceSession) -> np.dtype:
    input_type = session.get_inputs()[0].type
    if input_type == "tensor(float16)":
        return np.dtype(np.float16)
    if input_type == "tensor(float)":
        return np.dtype(np.float32)
    raise ValueError(f"Unsupported ONNX input type: {input_type}")


def input_name(session: ort.InferenceSession) -> str:
    return str(session.get_inputs()[0].name)


def clip_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> list[float] | None:
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def letterbox_image(
    image_bgr: np.ndarray, *, input_hw_value: tuple[int, int], input_dtype_value: np.dtype
) -> tuple[np.ndarray, float, float, float]:
    height, width = image_bgr.shape[:2]
    input_height, input_width = input_hw_value
    scale = min(input_width / width, input_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))

    import cv2

    resized = cv2.resize(
        image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((input_height, input_width, 3), PAD_VALUE, dtype=np.uint8)
    pad_x = (input_width - resized_width) / 2.0
    pad_y = (input_height - resized_height) / 2.0
    paste_x = int(round(pad_x - 0.1))
    paste_y = int(round(pad_y - 0.1))
    canvas[paste_y : paste_y + resized_height, paste_x : paste_x + resized_width] = resized

    array = np.asarray(canvas, dtype=input_dtype_value) / input_dtype_value.type(255.0)
    array = np.transpose(array[:, :, ::-1], (2, 0, 1))[None]
    return array, scale, float(paste_x), float(paste_y)


def predict_image(
    session: ort.InferenceSession,
    image_path: Path,
    confidence: float,
) -> list[dict[str, float | int | list[float]]]:
    import cv2

    image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise RuntimeError(f"Failed to load image: {image_path}")

    tensor, scale, pad_x, pad_y = letterbox_image(
        image_bgr,
        input_hw_value=input_hw(session),
        input_dtype_value=input_dtype(session),
    )
    raw = session.run(None, {input_name(session): tensor})[0][0]
    height, width = image_bgr.shape[:2]
    predictions: list[dict[str, float | int | list[float]]] = []

    for row in raw.tolist():
        if len(row) < 5:
            continue
        x1, y1, x2, y2, score = row[:5]
        if float(score) < confidence:
            continue
        clipped = clip_box(
            (float(x1) - pad_x) / scale,
            (float(y1) - pad_y) / scale,
            (float(x2) - pad_x) / scale,
            (float(y2) - pad_y) / scale,
            width,
            height,
        )
        if clipped is None:
            continue
        predictions.append({"box": clipped, "score": float(score)})

    return predictions


def main() -> None:
    args = parse_args()
    images_by_id, anns_by_image = load_coco(args.annotations)

    all_image_ids = sorted(images_by_id.keys())
    rng = random.Random(args.seed)
    sample_ids = sorted(rng.sample(all_image_ids, min(args.sample_size, len(all_image_ids))))

    session = make_session(args.model)

    all_predictions: list[dict] = []
    total_gt = 0

    print(f"Evaluating {len(sample_ids)} random images")
    print(f"Model: {args.model}")
    print(f"Providers: {session.get_providers()}")
    print(f"Seed: {args.seed}")
    print()

    for image_id in sample_ids:
        img_info = images_by_id[image_id]
        image_path = args.images_dir / img_info["file_name"]
        gt_anns = anns_by_image.get(image_id, [])
        total_gt += len(gt_anns)

        predictions = predict_image(session, image_path, args.conf)

        for pred in predictions:
            all_predictions.append(
                {
                    "image_id": image_id,
                    "box": pred["box"],
                    "score": pred["score"],
                }
            )

        print(f"{img_info['file_name']}: GT={len(gt_anns)} preds={len(predictions)}")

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

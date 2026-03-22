from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import torch
from torchvision.ops import roi_align

PAD_VALUE = 114
IMAGE_SUFFIXES = {".jpg", ".jpeg"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def image_id_from_path(path: Path) -> int:
    stem = path.stem
    if "_" not in stem:
        raise ValueError(f"Unexpected image filename: {path.name}")
    return int(stem.split("_")[-1])


def clip_box(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> list[float] | None:
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    w = x2 - x1
    h = y2 - y1
    if w <= 0.0 or h <= 0.0:
        return None
    return [float(x1), float(y1), float(w), float(h)]


def collect_image_paths(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.stem.startswith("img_")
        and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _input_hw(session: ort.InferenceSession) -> tuple[int, int]:
    shape = session.get_inputs()[0].shape
    if len(shape) != 4:
        raise ValueError(f"Unexpected ONNX input shape: {shape}")
    height, width = shape[2], shape[3]
    if not isinstance(height, int) or not isinstance(width, int):
        raise ValueError(f"Dynamic ONNX input shape is unsupported: {shape}")
    return height, width


def _input_dtype(session: ort.InferenceSession) -> np.dtype:
    input_type = session.get_inputs()[0].type
    if input_type == "tensor(float16)":
        return np.dtype(np.float16)
    if input_type == "tensor(float)":
        return np.dtype(np.float32)
    raise ValueError(f"Unsupported ONNX input type: {input_type}")


def _input_name(session: ort.InferenceSession) -> str:
    return str(session.get_inputs()[0].name)


def make_session(model_path: Path) -> ort.InferenceSession:
    requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    providers = [provider for provider in requested if provider in available]
    if not providers:
        raise RuntimeError("No supported ONNX Runtime providers are available")
    return ort.InferenceSession(str(model_path), providers=providers)


def load_config(config_path: Path) -> dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def letterbox_image(
    image_bgr: np.ndarray, *, input_hw: tuple[int, int], input_dtype: np.dtype
) -> tuple[np.ndarray, float, float, float]:
    height, width = image_bgr.shape[:2]
    input_height, input_width = input_hw
    scale = min(input_width / width, input_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))

    resized = cv2.resize(
        image_bgr, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((input_height, input_width, 3), PAD_VALUE, dtype=np.uint8)
    pad_x = (input_width - resized_width) / 2.0
    pad_y = (input_height - resized_height) / 2.0
    paste_x = int(round(pad_x - 0.1))
    paste_y = int(round(pad_y - 0.1))
    canvas[paste_y : paste_y + resized_height, paste_x : paste_x + resized_width] = (
        resized
    )

    scale_dtype = input_dtype.type(255.0)
    array = np.asarray(canvas, dtype=input_dtype) / scale_dtype
    array = np.transpose(array[:, :, ::-1], (2, 0, 1))[None]
    return array, scale, float(paste_x), float(paste_y)


def predict_detector(
    session: ort.InferenceSession,
    image_bgr: np.ndarray,
    *,
    confidence: float,
) -> tuple[np.ndarray, np.ndarray]:
    tensor, scale, pad_x, pad_y = letterbox_image(
        image_bgr,
        input_hw=_input_hw(session),
        input_dtype=_input_dtype(session),
    )
    raw = session.run(None, {_input_name(session): tensor})[0][0]
    height, width = image_bgr.shape[:2]
    boxes: list[list[float]] = []
    scores: list[float] = []

    for row in raw.tolist():
        x1, y1, x2, y2, score, _class_id = row
        if float(score) < confidence:
            continue
        x1 = (float(x1) - pad_x) / scale
        y1 = (float(y1) - pad_y) / scale
        x2 = (float(x2) - pad_x) / scale
        y2 = (float(y2) - pad_y) / scale
        clipped = clip_box(x1, y1, x2, y2, width, height)
        if clipped is None:
            continue
        cx, cy, bw, bh = clipped
        boxes.append([cx, cy, cx + bw, cy + bh])
        scores.append(float(score))

    if not boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return np.asarray(boxes, dtype=np.float32), np.asarray(scores, dtype=np.float32)


def classify_boxes(
    image_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    det_scores: np.ndarray,
    classifier_session: ort.InferenceSession,
    classifier_mean: torch.Tensor,
    classifier_std: torch.Tensor,
    category_ids: np.ndarray,
    input_size: int,
    device: str,
    classifier_batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    class_ids = np.zeros((len(boxes_xyxy),), dtype=np.int64)
    scores = det_scores.astype(np.float32, copy=True)
    if len(boxes_xyxy) == 0:
        return class_ids, scores

    height, width = image_bgr.shape[:2]
    valid_boxes: list[list[float]] = []
    valid_indices: list[int] = []

    for idx, box in enumerate(boxes_xyxy):
        x1, y1, x2, y2 = [float(value) for value in box]
        x1 = min(max(x1, 0.0), float(width))
        y1 = min(max(y1, 0.0), float(height))
        x2 = min(max(x2, 0.0), float(width))
        y2 = min(max(y2, 0.0), float(height))
        if x2 <= x1 or y2 <= y1:
            continue
        valid_boxes.append([x1, y1, x2, y2])
        valid_indices.append(idx)

    if not valid_boxes:
        return class_ids, scores

    rgb = np.ascontiguousarray(image_bgr[:, :, ::-1])
    image_tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    image_tensor = image_tensor.to(device=device, dtype=torch.float32).div_(255.0)

    rois = torch.tensor(valid_boxes, dtype=torch.float32, device=device)
    batch_indices = torch.zeros(
        (len(valid_boxes), 1), dtype=torch.float32, device=device
    )
    roi_boxes = torch.cat((batch_indices, rois), dim=1)
    batch = roi_align(
        image_tensor,
        roi_boxes,
        output_size=(input_size, input_size),
        spatial_scale=1.0,
        sampling_ratio=-1,
        aligned=False,
    )
    batch = (batch - classifier_mean.view(1, 3, 1, 1)) / classifier_std.view(1, 3, 1, 1)

    classifier_dtype = _input_dtype(classifier_session)
    batch_np = batch.detach().cpu().numpy().astype(classifier_dtype, copy=False)
    logits_chunks: list[np.ndarray] = []
    input_name = _input_name(classifier_session)
    chunk_size = max(1, int(classifier_batch_size))
    for start in range(0, len(batch_np), chunk_size):
        stop = start + chunk_size
        logits_chunks.append(
            classifier_session.run(None, {input_name: batch_np[start:stop]})[0]
        )
    logits = np.concatenate(logits_chunks, axis=0)
    probs = torch.softmax(torch.from_numpy(logits).float(), dim=1).numpy()

    valid_mask = category_ids >= 0
    masked_probs = np.where(valid_mask[None, :], probs, -1.0)
    label_indices = masked_probs.argmax(axis=1)
    confs = masked_probs.max(axis=1).astype(np.float32, copy=False)

    for local_idx, original_idx in enumerate(valid_indices):
        mapped_category = int(category_ids[int(label_indices[local_idx])])
        class_ids[original_idx] = mapped_category
        scores[original_idx] = float(det_scores[original_idx]) * float(confs[local_idx])

    return class_ids, scores


def detect_device() -> str:
    if torch.cuda.is_available():
        try:
            # Some hosts expose CUDA but the installed torch wheel lacks kernels
            # for the actual GPU architecture. Probe a tiny tensor move first.
            probe = torch.zeros((1,), device="cuda", dtype=torch.float32)
            probe.add_(1.0)
            torch.cuda.synchronize()
            return "cuda"
        except Exception:
            return "cpu"
    return "cpu"


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parent
    detector_path = root / "model.onnx"
    classifier_path = root / "classifier.onnx"
    config_path = root / "config.json"

    config = load_config(config_path)
    device = detect_device()
    detector = make_session(detector_path)
    classifier = make_session(classifier_path)
    category_ids = np.asarray(config["classifier_category_ids"], dtype=np.int64)
    input_size = int(config["classifier_input_size"])
    classifier_mean = torch.tensor(
        config["classifier_mean"], dtype=torch.float32, device=device
    )
    classifier_std = torch.tensor(
        config["classifier_std"], dtype=torch.float32, device=device
    )
    confidence = float(config.get("detector_confidence", 0.001))
    classifier_batch_size = int(config.get("classifier_batch_size", 64))

    predictions: list[dict[str, float | int | list[float]]] = []
    for image_path in collect_image_paths(input_dir):
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Failed to load image: {image_path}")

        boxes_xyxy, det_scores = predict_detector(
            detector, image_bgr, confidence=confidence
        )
        class_ids, scores = classify_boxes(
            image_bgr,
            boxes_xyxy,
            det_scores,
            classifier,
            classifier_mean,
            classifier_std,
            category_ids,
            input_size,
            device,
            classifier_batch_size,
        )
        image_id = image_id_from_path(image_path)
        for box, class_id, score in zip(boxes_xyxy, class_ids, scores, strict=True):
            x1, y1, x2, y2 = [float(value) for value in box]
            clipped = clip_box(x1, y1, x2, y2, image_bgr.shape[1], image_bgr.shape[0])
            if clipped is None:
                continue
            predictions.append(
                {
                    "image_id": image_id,
                    "category_id": int(class_id),
                    "bbox": clipped,
                    "score": float(score),
                }
            )

    output_path.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    main()

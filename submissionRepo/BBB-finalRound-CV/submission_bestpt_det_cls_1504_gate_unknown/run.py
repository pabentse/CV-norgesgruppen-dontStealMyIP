from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

PAD_VALUE = 114
MAX_PREDICTIONS_PER_IMAGE = 250


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def image_id_from_path(path: Path) -> int:
    stem = path.stem
    if "_" not in stem:
        raise ValueError(f"Unexpected image filename: {path.name}")
    return int(stem.split("_")[-1])


def resolve_model_path(root: Path, config: dict[str, object]) -> Path:
    model_path = root / str(config["detector_model"])
    if not model_path.exists():
        raise FileNotFoundError(f"Missing detector model: {model_path}")
    return model_path


def resolve_classifier_path(root: Path, config: dict[str, object]) -> Path:
    model_path = root / str(config["classifier_model"])
    if not model_path.exists():
        raise FileNotFoundError(f"Missing classifier model: {model_path}")
    return model_path


def make_session(model_path: Path) -> ort.InferenceSession:
    requested = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    providers = [provider for provider in requested if provider in available]
    if not providers:
        raise RuntimeError("No supported ONNX Runtime providers are available")
    return ort.InferenceSession(str(model_path), providers=providers)


def input_name_from_session(session: ort.InferenceSession) -> str:
    return str(session.get_inputs()[0].name)


def input_dtype_from_session(session: ort.InferenceSession) -> np.dtype:
    input_type = session.get_inputs()[0].type
    if input_type == "tensor(float16)":
        return np.dtype(np.float16)
    if input_type == "tensor(float)":
        return np.dtype(np.float32)
    raise ValueError(f"Unsupported ONNX input type: {input_type}")


def detector_image_size(session: ort.InferenceSession) -> int:
    shape = session.get_inputs()[0].shape
    if len(shape) != 4 or not isinstance(shape[2], int) or not isinstance(shape[3], int):
        raise ValueError(f"Unexpected detector input shape: {shape}")
    if shape[2] != shape[3]:
        raise ValueError(f"Expected square detector input, got: {shape}")
    return int(shape[2])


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


def clip_xyxy(
    x1: float, y1: float, x2: float, y2: float, width: int, height: int
) -> tuple[float, float, float, float] | None:
    x1 = min(max(x1, 0.0), float(width))
    y1 = min(max(y1, 0.0), float(height))
    x2 = min(max(x2, 0.0), float(width))
    y2 = min(max(y2, 0.0), float(height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def letterbox_image(
    image: Image.Image, image_size: int, dtype: np.dtype
) -> tuple[np.ndarray, float, float, float]:
    image = image.convert("RGB")
    width, height = image.size
    scale = min(image_size / width, image_size / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))

    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (image_size, image_size), (PAD_VALUE, PAD_VALUE, PAD_VALUE))

    pad_x = (image_size - resized_width) / 2.0
    pad_y = (image_size - resized_height) / 2.0
    paste_x = int(round(pad_x - 0.1))
    paste_y = int(round(pad_y - 0.1))
    canvas.paste(resized, (paste_x, paste_y))

    array = np.asarray(canvas, dtype=dtype) / dtype.type(255.0)
    array = np.transpose(array, (2, 0, 1))[None]
    return array, scale, float(paste_x), float(paste_y)


def predict_detector(
    session: ort.InferenceSession,
    image_path: Path,
    confidence: float,
) -> tuple[Image.Image, list[tuple[tuple[float, float, float, float], float]]]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    input_dtype = input_dtype_from_session(session)
    tensor, scale, pad_x, pad_y = letterbox_image(
        image, detector_image_size(session), input_dtype
    )
    raw = session.run(None, {input_name_from_session(session): tensor})[0][0]
    detections: list[tuple[tuple[float, float, float, float], float]] = []

    for row in raw.tolist():
        if len(row) < 5:
            continue

        x1, y1, x2, y2, score = row[:5]
        score = float(score)
        if score < confidence:
            continue

        clipped = clip_xyxy(
            (float(x1) - pad_x) / scale,
            (float(y1) - pad_y) / scale,
            (float(x2) - pad_x) / scale,
            (float(y2) - pad_y) / scale,
            width,
            height,
        )
        if clipped is None:
            continue

        detections.append((clipped, score))

    return image, detections


def xyxy_to_coco(box: tuple[float, float, float, float]) -> list[float]:
    x1, y1, x2, y2 = box
    return [round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1)]


def expand_box(
    box: tuple[float, float, float, float], width: int, height: int, fraction: float
) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    grow_x = (x2 - x1) * fraction
    grow_y = (y2 - y1) * fraction
    clipped = clip_xyxy(x1 - grow_x, y1 - grow_y, x2 + grow_x, y2 + grow_y, width, height)
    if clipped is None:
        return box
    return clipped


def resize_and_center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid crop size")
    if width == height == size:
        return image
    if width < height:
        resized_width = size
        resized_height = max(size, int(round(height * size / width)))
    else:
        resized_height = size
        resized_width = max(size, int(round(width * size / height)))
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    left = max(0, (resized_width - size) // 2)
    top = max(0, (resized_height - size) // 2)
    return resized.crop((left, top, left + size, top + size))


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def prepare_classifier_input(
    crop: Image.Image, size: int, dtype: np.dtype
) -> np.ndarray:
    transformed = resize_and_center_crop(crop.convert("RGB"), size)
    array = np.asarray(transformed, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))[None]
    return array.astype(dtype, copy=False)


def classify_crop(
    crop: Image.Image,
    session: ort.InferenceSession,
    input_size: int,
) -> tuple[int, float]:
    batch = prepare_classifier_input(crop, input_size, input_dtype_from_session(session))
    logits = session.run(None, {input_name_from_session(session): batch})[0]
    probs = softmax(np.asarray(logits, dtype=np.float32))
    label = int(probs[0].argmax())
    confidence = float(probs[0, label])
    return label, confidence


def collect_image_paths(input_dir: Path, suffixes: set[str]) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    )


def map_classifier_index_to_submission_category(
    predicted_index: int,
    classifier_output_ids: list[int],
    unknown_category_id: int,
) -> int:
    if predicted_index < 0 or predicted_index >= len(classifier_output_ids):
        return unknown_category_id
    category_id = int(classifier_output_ids[predicted_index])
    if category_id > unknown_category_id:
        return unknown_category_id
    return category_id


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parent
    config = load_config(root / "config.json")
    detector = make_session(resolve_model_path(root, config))
    classifier = make_session(resolve_classifier_path(root, config))

    detector_confidence = float(config["detector_confidence"])
    classifier_input_size = int(config["classifier_input_size"])
    crop_expansion = float(config["crop_expansion"])
    classifier_confidence_min = float(config.get("classifier_confidence_min", 0.0))
    unknown_category_id = int(config.get("unknown_category_id", 356))
    low_confidence_mode = str(config.get("low_confidence_mode", "drop")).strip().lower()
    classifier_output_ids = [int(value) for value in list(config["classifier_output_ids"])]
    image_suffixes = {str(suffix).lower() for suffix in list(config["image_suffixes"])}

    if low_confidence_mode not in {"drop", "unknown"}:
        raise ValueError(
            f"Unsupported low_confidence_mode: {low_confidence_mode!r}"
        )

    predictions: list[dict[str, float | int | list[float]]] = []
    for image_path in collect_image_paths(input_dir, image_suffixes):
        image_id = image_id_from_path(image_path)
        image, detections = predict_detector(
            session=detector,
            image_path=image_path,
            confidence=detector_confidence,
        )
        width, height = image.size
        image_predictions: list[dict[str, float | int | list[float]]] = []

        for box, det_score in detections:
            expanded_box = expand_box(box, width, height, crop_expansion)
            x1, y1, x2, y2 = expanded_box
            crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
            if crop.size[0] < 2 or crop.size[1] < 2:
                continue

            predicted_index, cls_confidence = classify_crop(
                crop=crop,
                session=classifier,
                input_size=classifier_input_size,
            )

            mapped_category_id = map_classifier_index_to_submission_category(
                predicted_index=predicted_index,
                classifier_output_ids=classifier_output_ids,
                unknown_category_id=unknown_category_id,
            )

            if cls_confidence < classifier_confidence_min:
                if low_confidence_mode == "drop":
                    continue
                image_predictions.append(
                    {
                        "image_id": image_id,
                        "category_id": unknown_category_id,
                        "bbox": xyxy_to_coco(box),
                        "score": round(float(det_score), 4),
                    }
                )
                continue

            image_predictions.append(
                {
                    "image_id": image_id,
                    "category_id": mapped_category_id,
                    "bbox": xyxy_to_coco(box),
                    "score": round(float(det_score * cls_confidence), 4),
                }
            )

        image_predictions.sort(key=lambda item: float(item["score"]), reverse=True)
        predictions.extend(image_predictions[:MAX_PREDICTIONS_PER_IMAGE])

    output_path.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    main()

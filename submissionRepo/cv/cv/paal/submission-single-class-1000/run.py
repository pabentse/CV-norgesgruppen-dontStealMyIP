from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

IMAGE_SIZE = 1024
CONFIDENCE = 0.05
PAD_VALUE = 114
DEFAULT_CATEGORY_ID = 0
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def resolve_model_path() -> Path:
    base_dir = Path(__file__).resolve().parent
    candidates = (
        base_dir / "model.onnx",
        base_dir / "best.onnx",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Expected model.onnx or best.onnx next to run.py")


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


def make_session(model_path: Path) -> ort.InferenceSession:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    available = ort.get_available_providers()
    chosen = [provider for provider in providers if provider in available]
    return ort.InferenceSession(str(model_path), providers=chosen)


def input_dtype_from_session(session: ort.InferenceSession):
    input_type = session.get_inputs()[0].type
    if input_type == "tensor(float16)":
        return np.float16
    return np.float32


def input_name_from_session(session: ort.InferenceSession) -> str:
    return session.get_inputs()[0].name


def letterbox_image(
    image: Image.Image, dtype: np.dtype
) -> tuple[np.ndarray, float, float, float]:
    image = image.convert("RGB")
    width, height = image.size
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))

    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (PAD_VALUE, PAD_VALUE, PAD_VALUE))

    pad_x = (IMAGE_SIZE - resized_width) / 2.0
    pad_y = (IMAGE_SIZE - resized_height) / 2.0
    paste_x = int(round(pad_x - 0.1))
    paste_y = int(round(pad_y - 0.1))
    canvas.paste(resized, (paste_x, paste_y))

    array = np.asarray(canvas, dtype=dtype) / dtype(255.0)
    array = np.transpose(array, (2, 0, 1))[None]
    return array, scale, float(paste_x), float(paste_y)


def predict_image(
    session: ort.InferenceSession, input_name: str, input_dtype: np.dtype, image_path: Path
) -> list[dict[str, float | int | list[float]]]:
    image = Image.open(image_path)
    width, height = image.size
    tensor, scale, pad_x, pad_y = letterbox_image(image, input_dtype)

    raw = session.run(None, {input_name: tensor})[0][0]
    image_id = image_id_from_path(image_path)
    predictions: list[dict[str, float | int | list[float]]] = []

    for row in raw.tolist():
        if len(row) < 5:
            continue

        x1, y1, x2, y2, score = row[:5]
        if float(score) < CONFIDENCE:
            continue

        x1 = (float(x1) - pad_x) / scale
        y1 = (float(y1) - pad_y) / scale
        x2 = (float(x2) - pad_x) / scale
        y2 = (float(y2) - pad_y) / scale

        clipped = clip_box(x1, y1, x2, y2, width, height)
        if clipped is None:
            continue

        predictions.append(
            {
                "image_id": image_id,
                "category_id": DEFAULT_CATEGORY_ID,
                "bbox": [round(value, 1) for value in clipped],
                "score": round(float(score), 4),
            }
        )

    return predictions


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model_path = resolve_model_path()
    session = make_session(model_path)
    input_name = input_name_from_session(session)
    input_dtype = input_dtype_from_session(session)

    predictions: list[dict[str, float | int | list[float]]] = []
    image_paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )

    for image_path in image_paths:
        predictions.extend(predict_image(session, input_name, input_dtype, image_path))

    output_path.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

PAD_VALUE = 114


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


def predict_image(
    session: ort.InferenceSession,
    image_path: Path,
    confidence: float,
    category_id: int,
) -> list[dict[str, float | int | list[float]]]:
    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    input_dtype = input_dtype_from_session(session)
    tensor, scale, pad_x, pad_y = letterbox_image(
        image, detector_image_size(session), input_dtype
    )
    raw = session.run(None, {input_name_from_session(session): tensor})[0][0]
    image_id = image_id_from_path(image_path)
    predictions: list[dict[str, float | int | list[float]]] = []

    for row in raw.tolist():
        if len(row) < 5:
            continue

        x1, y1, x2, y2, score = row[:5]
        score = float(score)
        if score < confidence:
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

        predictions.append(
            {
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [round(value, 1) for value in clipped],
                "score": round(score, 4),
            }
        )

    return predictions


def collect_image_paths(input_dir: Path, suffixes: set[str]) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in suffixes
    )


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parent
    config = load_config(root / "config.json")
    session = make_session(resolve_model_path(root, config))

    detector_confidence = float(config["detector_confidence"])
    category_id = int(config.get("default_category_id", 0))
    image_suffixes = {str(suffix).lower() for suffix in list(config["image_suffixes"])}

    predictions: list[dict[str, float | int | list[float]]] = []
    for image_path in collect_image_paths(input_dir, image_suffixes):
        predictions.extend(
            predict_image(
                session=session,
                image_path=image_path,
                confidence=detector_confidence,
                category_id=category_id,
            )
        )

    output_path.write_text(json.dumps(predictions), encoding="utf-8")


if __name__ == "__main__":
    main()

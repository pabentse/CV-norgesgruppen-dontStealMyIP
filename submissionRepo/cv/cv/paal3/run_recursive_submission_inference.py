from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission-dir", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def collect_image_paths(root: Path) -> list[Path]:
    suffixes = {".jpg", ".jpeg", ".png"}
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    )


def main() -> None:
    args = parse_args()
    submission_dir = args.submission_dir.resolve()
    input_root = args.input_root.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    import sys

    sys.path.insert(0, str(submission_dir))
    import run as submission_run  # noqa: PLC0415

    # When launched via `uv --with "onnxruntime-gpu[cuda,cudnn]"`, preload the
    # NVIDIA shared libraries so CUDAExecutionProvider can initialize locally.
    if hasattr(submission_run.ort, "preload_dlls"):
        submission_run.ort.preload_dlls()

    config = submission_run.load_config(submission_dir / "config.json")
    detector = submission_run.make_session(submission_dir / str(config["detector_model"]))
    classifier_sessions = [
        submission_run.make_session(submission_dir / str(model_name))
        for model_name in list(config["classifier_models"])
    ]
    classifier_weights = np.asarray(config["classifier_weights"], dtype=np.float32)
    classifier_input_size = int(config["classifier_input_size"])
    classifier_confidence_min = float(config.get("classifier_confidence_min", 0.0))
    detector_confidence = float(config["detector_confidence"])
    crop_expansion = float(config["crop_expansion"])

    results: list[dict[str, object]] = []
    image_paths = collect_image_paths(input_root)
    total_images = len(image_paths)
    print(f"Found {total_images} images under {input_root}", flush=True)
    print(f"Detector providers: {detector.get_providers()}", flush=True)
    if classifier_sessions:
        print(
            f"Classifier providers: {classifier_sessions[0].get_providers()}",
            flush=True,
        )
    last_reported_percent = -1

    for index, image_path in enumerate(image_paths, start=1):
        image, detections = submission_run.predict_detector(
            detector, image_path, detector_confidence
        )
        width, height = image.size
        predictions: list[dict[str, object]] = []

        for box, det_score in detections:
            expanded_box = submission_run.expand_box(box, width, height, crop_expansion)
            crop = image.crop(tuple(int(value) for value in expanded_box))
            if crop.size[0] < 2 or crop.size[1] < 2:
                continue

            category_id, cls_confidence = submission_run.classify_crop(
                crop,
                classifier_sessions,
                classifier_weights,
                classifier_input_size,
            )
            if cls_confidence < classifier_confidence_min:
                continue

            predictions.append(
                {
                    "category_id": int(category_id),
                    "bbox": submission_run.xyxy_to_coco(box),
                    "detector_score": round(float(det_score), 6),
                    "classifier_score": round(float(cls_confidence), 6),
                    "score": round(float(det_score * cls_confidence), 6),
                }
            )

        results.append(
            {
                "path": str(image_path.relative_to(input_root)),
                "prediction_count": len(predictions),
                "predictions": predictions,
            }
        )
        percent = int(index * 100 / max(total_images, 1))
        if percent > last_reported_percent:
            last_reported_percent = percent
            print(
                f"Progress: {percent}% ({index}/{total_images}) - {image_path.name}",
                flush=True,
            )

    payload = {
        "submission_dir": str(submission_dir),
        "input_root": str(input_root),
        "image_count": total_images,
        "results": results,
    }
    output_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote predictions to {output_path}", flush=True)


if __name__ == "__main__":
    main()

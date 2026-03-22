#!/usr/bin/env python3
"""Run Ray Tune hyperparameter search for the single-class product detector.

Re-running this script with the same project/name will resume the same Ray Tune
experiment if Ultralytics finds an existing tuner directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


DEFAULT_DATA = (
    Path(__file__).resolve().parent / "generated_yolo_dataset_single_class" / "dataset.yaml"
)
DEFAULT_MODEL = "yolo26m.pt"
DEFAULT_BATCH = -1
DEFAULT_EPOCHS = 60
DEFAULT_ITERATIONS = 24
DEFAULT_GRACE_PERIOD = 10
DEFAULT_GPU_PER_TRIAL = 1
DEFAULT_WORKERS = 4
DEFAULT_PROJECT = "runs/ray-tune"
DEFAULT_NAME = "yolo26m_single_class_imgsz_tune_overnight"
DEFAULT_PATIENCE = 20
DEFAULT_SEED = 42
DEFAULT_IMGSZ_VALUES = (256, 512, 768, 1024, 1536, 2048, 2560, 3008)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Overnight Ray Tune search for the single-class YOLO26 detector."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="Path to the single-class dataset YAML.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ultralytics model checkpoint to tune.",
    )
    parser.add_argument(
        "--imgsz-values",
        default=",".join(str(value) for value in DEFAULT_IMGSZ_VALUES),
        help=(
            "Comma-separated image sizes for Ray Tune to try. "
            "Use stride-safe values, e.g. 256,512,768,1024,1536,2048,2560,3008."
        ),
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help="Batch size per trial. Use -1 for Ultralytics autobatch.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Max epochs per trial.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=DEFAULT_ITERATIONS,
        help="Number of Ray Tune trials to sample.",
    )
    parser.add_argument(
        "--grace-period",
        type=int,
        default=DEFAULT_GRACE_PERIOD,
        help="ASHA grace period in epochs before early stopping can prune a trial.",
    )
    parser.add_argument(
        "--gpu-per-trial",
        type=int,
        default=DEFAULT_GPU_PER_TRIAL,
        help="GPUs allocated to each Ray Tune trial.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Dataloader workers per trial.",
    )
    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT,
        help="Ultralytics project directory for Ray Tune outputs.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help="Ultralytics experiment name. Reuse this name to resume.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=DEFAULT_PATIENCE,
        help="Early stopping patience per trial.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed for training.",
    )
    return parser.parse_args()


def build_search_space(tune_module, imgsz_values: tuple[int, ...]):
    # Keep the search space focused around augmentations and optimizer settings
    # that matter most for dense shelf-product detection.
    return {
        "imgsz": tune_module.choice(imgsz_values),
        "lr0": tune_module.loguniform(1e-5, 5e-3),
        "lrf": tune_module.uniform(0.02, 0.30),
        "momentum": tune_module.uniform(0.85, 0.98),
        "weight_decay": tune_module.loguniform(1e-6, 1e-3),
        "warmup_epochs": tune_module.uniform(0.0, 3.0),
        "warmup_momentum": tune_module.uniform(0.0, 0.95),
        "box": tune_module.uniform(4.0, 12.0),
        "cls": tune_module.uniform(0.1, 1.5),
        "dfl": tune_module.uniform(0.5, 4.0),
        "hsv_h": tune_module.uniform(0.0, 0.03),
        "hsv_s": tune_module.uniform(0.2, 0.8),
        "hsv_v": tune_module.uniform(0.2, 0.8),
        "degrees": tune_module.uniform(0.0, 5.0),
        "translate": tune_module.uniform(0.02, 0.20),
        "scale": tune_module.uniform(0.10, 0.60),
        "shear": tune_module.uniform(0.0, 2.0),
        "perspective": tune_module.uniform(0.0, 5e-4),
        "fliplr": tune_module.uniform(0.0, 0.5),
        "mosaic": tune_module.uniform(0.5, 1.0),
        "mixup": tune_module.uniform(0.0, 0.2),
        "copy_paste": tune_module.uniform(0.0, 0.2),
        "close_mosaic": tune_module.randint(0, 11),
        "optimizer": tune_module.choice(["SGD", "AdamW", "auto"]),
    }


def parse_imgsz_values(raw: str) -> tuple[int, ...]:
    values = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise ValueError(f"Invalid imgsz value: {value}")
        if value % 32 != 0:
            raise ValueError(
                f"Image size {value} is not divisible by 32. "
                "Use stride-safe values such as 256 or 3008."
            )
        values.append(value)

    unique_values = tuple(sorted(set(values)))
    if len(unique_values) < 5:
        raise ValueError("Provide at least 5 image sizes for tuning.")
    return unique_values


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_path}")
    imgsz_values = parse_imgsz_values(args.imgsz_values)
    try:
        from ray import tune
    except ImportError as exc:
        raise SystemExit(
            'Ray Tune is not installed. Install it with: uv pip install "ray[tune]"'
        ) from exc

    model = YOLO(args.model)
    search_space = build_search_space(tune, imgsz_values)
    result_grid = model.tune(
        data=str(data_path),
        use_ray=True,
        space=search_space,
        grace_period=args.grace_period,
        gpu_per_trial=args.gpu_per_trial,
        iterations=args.iterations,
        batch=args.batch,
        epochs=args.epochs,
        workers=args.workers,
        project=args.project,
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        save=True,
        val=True,
    )

    if result_grid.errors:
        print("Ray Tune finished with errors in one or more trials.")
    else:
        print("Ray Tune finished without trial errors.")


if __name__ == "__main__":
    main()

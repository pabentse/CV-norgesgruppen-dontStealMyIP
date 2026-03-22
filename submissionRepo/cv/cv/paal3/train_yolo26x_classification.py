#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


DEFAULT_DATASET_ROOT = Path("/home/aaa-onprem/cv/cv/paal3/classification_merged")
DEFAULT_MODEL = "yolo26s-cls.pt"
DEFAULT_PROJECT = "/home/aaa-onprem/cv/cv/paal3/runs/classify"
DEFAULT_NAME = "yolo26s_cls_paal3"
DEFAULT_IMGSZ = 224
DEFAULT_EPOCHS = 300
DEFAULT_BATCH = 128
DEFAULT_DEVICE = "0"
DEFAULT_WORKERS = 24
DEFAULT_SEED = 42
DEFAULT_PERSPECTIVE = 0.001
AUTO_AUGMENT_CHOICES = ("randaugment", "autoaugment", "augmix", "none")


def parse_auto_augment(value: str) -> str | None:
    normalized = value.strip().lower()
    if normalized not in AUTO_AUGMENT_CHOICES:
        raise argparse.ArgumentTypeError(
            f"auto_augment must be one of: {', '.join(AUTO_AUGMENT_CHOICES)}"
        )
    return None if normalized == "none" else normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Ultralytics YOLO26s classification model on paal3."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Dataset root containing train/ and val/ class folders.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Ultralytics classification checkpoint, e.g. yolo26s-cls.pt",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path(DEFAULT_PROJECT),
        help="Ultralytics output project directory.",
    )
    parser.add_argument(
        "--name",
        default=DEFAULT_NAME,
        help="Run name.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=DEFAULT_IMGSZ,
        help="Classification image size.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help="Number of epochs.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH,
        help="Batch size. Use -1 for autobatch if preferred.",
    )
    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="Device string, e.g. 0, 1, cpu.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Dataloader workers.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=20,
        help="Early stopping patience.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.0,
        help="Optional classification dropout.",
    )
    parser.add_argument(
        "--lr0",
        type=float,
        default=0.01,
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=5e-4,
        help="Weight decay.",
    )
    parser.add_argument(
        "--hsv-h",
        type=float,
        default=0.03,
        help="Hue augmentation strength.",
    )
    parser.add_argument(
        "--hsv-s",
        type=float,
        default=0.8,
        help="Saturation augmentation strength.",
    )
    parser.add_argument(
        "--hsv-v",
        type=float,
        default=0.5,
        help="Brightness augmentation strength.",
    )
    parser.add_argument(
        "--degrees",
        type=float,
        default=5.0,
        help="Rotation augmentation range in degrees.",
    )
    parser.add_argument(
        "--translate",
        type=float,
        default=0.08,
        help="Translation augmentation strength.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.2,
        help="Scale augmentation strength.",
    )
    parser.add_argument(
        "--shear",
        type=float,
        default=2.0,
        help="Shear augmentation range in degrees.",
    )
    parser.add_argument(
        "--perspective",
        type=float,
        default=DEFAULT_PERSPECTIVE,
        help="Perspective augmentation strength.",
    )
    parser.add_argument(
        "--flipud",
        type=float,
        default=0.0,
        help="Probability of vertical flip augmentation.",
    )
    parser.add_argument(
        "--fliplr",
        type=float,
        default=0.5,
        help="Probability of horizontal flip augmentation.",
    )
    parser.add_argument(
        "--bgr",
        type=float,
        default=0.0,
        help="Probability of RGB/BGR channel swap augmentation.",
    )
    parser.add_argument(
        "--auto-augment",
        type=parse_auto_augment,
        default="randaugment",
        help="Classification auto augmentation policy: randaugment, autoaugment, augmix, or none.",
    )
    parser.add_argument(
        "--erasing",
        type=float,
        default=0.4,
        help="Probability of random erasing augmentation.",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="Enable Ultralytics dataset caching.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume the named run if it exists.",
    )
    return parser.parse_args()


def validate_dataset_root(dataset_root: Path) -> None:
    train_dir = dataset_root / "train"
    val_dir = dataset_root / "val"

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Missing train directory: {train_dir}")
    if not val_dir.is_dir():
        raise FileNotFoundError(f"Missing val directory: {val_dir}")

    train_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    val_classes = sorted(p.name for p in val_dir.iterdir() if p.is_dir())

    if not train_classes:
        raise ValueError(f"No class folders found in train directory: {train_dir}")
    if not val_classes:
        raise ValueError(f"No class folders found in val directory: {val_dir}")

    print(f"Dataset root: {dataset_root}")
    print(f"Train classes: {len(train_classes)}")
    print(f"Val classes: {len(val_classes)}")
    print(f"Train dir: {train_dir}")
    print(f"Val dir: {val_dir}")


def main() -> None:
    args = parse_args()
    data_root = args.data.resolve()
    project_root = args.project.resolve()

    validate_dataset_root(data_root)

    model = YOLO(args.model)

    results = model.train(
        data=str(data_root),
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(project_root),
        name=args.name,
        seed=args.seed,
        patience=args.patience,
        dropout=args.dropout,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        degrees=args.degrees,
        translate=args.translate,
        scale=args.scale,
        shear=args.shear,
        perspective=args.perspective,
        flipud=args.flipud,
        fliplr=args.fliplr,
        bgr=args.bgr,
        auto_augment=args.auto_augment,
        erasing=args.erasing,
        cache=args.cache,
        pretrained=True,
        amp=True,
        verbose=True,
        resume=args.resume,
    )

    print(results)


if __name__ == "__main__":
    main()
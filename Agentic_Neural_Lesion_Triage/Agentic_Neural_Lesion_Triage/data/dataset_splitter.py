# data/dataset_splitter.py
"""
Dataset Splitter for Agentic Neural Triage
-----------------------------------------
Splits the dataset (images + labels) into train/val/test folders in YOLO format.
Integrates with orchestrator pipeline and CrewAI memory.
"""

import os
import shutil
import random
from pathlib import Path
from loguru import logger
from config.settings import settings


def split_dataset(
    dataset_dir: str,
    output_dir: str = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
):
    """
    Splits images and corresponding label files into train/val/test sets.
    """
    random.seed(seed)
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir or dataset_dir / "split_dataset")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"📦 Splitting dataset: {dataset_dir}")
    logger.info(f"Output directory: {output_dir}")

    # Gather all image files
    image_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = [f for f in dataset_dir.glob("*") if f.suffix.lower() in image_exts]
    images.sort()
    if not images:
        raise ValueError(f"No image files found in {dataset_dir}")

    total = len(images)
    train_n = int(total * train_ratio)
    val_n = int(total * val_ratio)
    test_n = total - train_n - val_n

    random.shuffle(images)
    splits = {
        "train": images[:train_n],
        "val": images[train_n:train_n + val_n],
        "test": images[train_n + val_n:]
    }

    for split_name, file_list in splits.items():
        img_out = output_dir / split_name / "images"
        lbl_out = output_dir / split_name / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path in file_list:
            label_path = dataset_dir / "labels" / f"{img_path.stem}.txt"
            shutil.copy(img_path, img_out / img_path.name)
            if label_path.exists():
                shutil.copy(label_path, lbl_out / label_path.name)
            else:
                logger.warning(f"No label found for {img_path.name}")

        logger.info(f"{split_name.upper()}: {len(file_list)} images")

    stats = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "total": total
    }

    logger.success(f"✅ Dataset split complete: {stats}")
    return {"output_dir": str(output_dir), "stats": stats}


# ─────────────────────────────────────────────────────────────────────────────
# Convenience entrypoint for CrewAI Tasks
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset_split(task_config: dict = None):
    """
    CrewAI-compatible wrapper to trigger dataset split.
    Reads split ratios from settings or task_config.
    """
    cfg = task_config or {}
    dataset_dir = cfg.get("dataset_dir", settings.DATASET_DIR)
    output_dir = cfg.get("output_dir", settings.SPLIT_OUTPUT_DIR)
    train_ratio = cfg.get("train_ratio", settings.TRAIN_RATIO)
    val_ratio = cfg.get("val_ratio", settings.VAL_RATIO)
    test_ratio = cfg.get("test_ratio", settings.TEST_RATIO)
    seed = cfg.get("seed", 42)

    return split_dataset(
        dataset_dir,
        output_dir,
        train_ratio,
        val_ratio,
        test_ratio,
        seed
    )


if __name__ == "__main__":
    # CLI example
    import argparse

    parser = argparse.ArgumentParser(description="Split dataset into train/val/test")
    parser.add_argument("--dataset", required=True, help="Path to dataset directory")
    parser.add_argument("--output", default=None, help="Output directory")
    parser.add_argument("--train", type=float, default=0.7)
    parser.add_argument("--val", type=float, default=0.2)
    parser.add_argument("--test", type=float, default=0.1)
    args = parser.parse_args()

    result = split_dataset(args.dataset, args.output, args.train, args.val, args.test)
    logger.info(result)

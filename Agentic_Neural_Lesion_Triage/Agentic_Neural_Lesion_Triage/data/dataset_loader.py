# data/dataset_loader.py
import os, shutil
from loguru import logger
from Agentic_Neural_Lesion_Triage.config import settings

def prepare_dataset(dataset_name: str, src_path: str = None):
    """
    Copies data to project data_store/<dataset_name> and returns paths.
    src_path optional; if not provided, expects data to be already in certain locations.
    """
    target = os.path.join(settings.DATA_DIR, dataset_name)
    os.makedirs(target, exist_ok=True)
    images_target = os.path.join(target, "train")
    os.makedirs(images_target, exist_ok=True)

    if src_path:
        # simple copy (users should ensure large datasets via symlinks)
        if os.path.isdir(src_path):
            for f in os.listdir(src_path):
                fp = os.path.join(src_path, f)
                if os.path.isfile(fp) and f.lower().endswith((".png", ".jpg", ".jpeg")):
                    shutil.copy(fp, images_target)
    logger.success(f"Dataset prepared at {target}")
    return {"dataset": dataset_name, "image_dir": images_target}

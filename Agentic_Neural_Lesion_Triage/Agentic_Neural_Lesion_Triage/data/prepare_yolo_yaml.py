# data/prepare_yolo_yaml.py
import os, yaml
from loguru import logger

def write_yolo_data_yaml(classes: list, train_dir: str, val_dir: str, yaml_path: str):
    data = {"names": classes, "nc": len(classes), "train": train_dir, "val": val_dir}
    os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
    with open(yaml_path, "w") as f:
        yaml.dump(data, f)
    logger.success(f"YOLO data yaml written: {yaml_path}")
    return {"yaml_path": yaml_path}

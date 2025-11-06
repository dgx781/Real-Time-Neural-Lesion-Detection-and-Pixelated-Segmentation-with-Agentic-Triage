# models/train_yolo_sam.py
import os
from loguru import logger
from config import settings

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

def train_yolo(data_yaml: str, epochs: int = None, model: str = None, pretrain_on: str = None):
    epochs = epochs or settings.YOLO_EPOCHS
    model = model or settings.YOLO_MODEL
    project = settings.YOLO_OUTPUT_DIR
    os.makedirs(project, exist_ok=True)
    logger.info(f"YOLO train: data={data_yaml}, epochs={epochs}, model={model}")

    if YOLO is None:
        logger.warning("ultralytics not installed — creating stub weight path")
        stub_path = os.path.join(project, "fine_tune", "weights", "best.pt")
        os.makedirs(os.path.dirname(stub_path), exist_ok=True)
        open(stub_path, "a").close()
        return {"weights": stub_path, "stub": True}

    ymodel = YOLO(model)
    # optional pretraining
    if pretrain_on:
        logger.info(f"Pretraining on {pretrain_on}")
        ymodel.train(data=pretrain_on, epochs=settings.YOLO_PRETRAIN_EPOCHS, imgsz=640, project=project, name="pretrain")

        # use pretrain best weights
        pre_w = os.path.join(project, "pretrain", "weights", "best.pt")
        if os.path.exists(pre_w):
            logger.info(f"Using pretrained weights {pre_w} for fine-tune")
            ymodel = YOLO(pre_w)

    ymodel.train(data=data_yaml, epochs=epochs, imgsz=640, project=project, name="fine_tune")
    weights = os.path.join(project, "fine_tune", "weights", "best.pt")
    logger.success(f"YOLO weights: {weights}")
    return {"weights": weights}

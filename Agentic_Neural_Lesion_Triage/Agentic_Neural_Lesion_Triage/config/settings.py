# config/settings.py
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(ROOT, "merged_dataset")
IMAGES_DIR = os.path.join(DATA_DIR, "merged_dataset", "train")
ANNOTATIONS_DIR = os.path.join(DATA_DIR, "train", "annotations")
YOLO_OUTPUT_DIR = os.path.join(ROOT, "runs", "yolo_train")
SAM_OUTPUT_DIR = os.path.join(ROOT, "runs", "sam_train")
CREW_CHECKPOINTS = os.path.join(ROOT, "checkpoints", "crewai_agents")

YOLO_MODEL = os.environ.get("YOLO_MODEL", "yolov8n.pt")
SAM_MODEL = os.environ.get("SAM_MODEL", "sam_b.pt")

YOLO_EPOCHS = int(os.environ.get("YOLO_EPOCHS", 40))
YOLO_PRETRAIN_EPOCHS = int(os.environ.get("YOLO_PRETRAIN_EPOCHS", 10))
SAM_EPOCHS = int(os.environ.get("SAM_EPOCHS", 20))
DEVICE = os.environ.get("DEVICE", "cuda")

AGENT_MEMORY_PATH = os.path.join(CREW_CHECKPOINTS, "agent_memories")

# Ensure directories exist
for d in [DATA_DIR, IMAGES_DIR, ANNOTATIONS_DIR, YOLO_OUTPUT_DIR, SAM_OUTPUT_DIR, CREW_CHECKPOINTS, AGENT_MEMORY_PATH]:
    os.makedirs(d, exist_ok=True)

"""
data package — handles dataset loading, auto-annotation, preprocessing,
YOLO YAML creation, and LLM dataset generation for Agentic Neural Triage.
"""

from loguru import logger
from Agentic_Neural_Lesion_Triage.config import settings

# Core dataset utilities
from .dataset_loader import prepare_dataset
from .autodistill_sam_annotate import run_grounding_dino_label
from .prepare_yolo_yaml import write_yolo_data_yaml

# Optional: expose these tools as a registry for CrewAI or pipelines
TOOLS_REGISTRY = {
    "load_dataset": prepare_dataset,
    "auto_annotate": run_grounding_dino_label,
    "prepare_yaml": write_yolo_data_yaml,

}

# Optional initialization message for debugging
logger.info("✅ data module initialized — tools registered: "
            f"{list(TOOLS_REGISTRY.keys())}")

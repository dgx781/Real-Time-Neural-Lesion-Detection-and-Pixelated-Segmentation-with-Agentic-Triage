"""
models package — manages all deep learning models used in the
Agentic Neural Triage pipeline:
- YOLOv8/YOLOv11 for lesion detection
- SAM 2.1 fine-tuned model for segmentation
- LLM (Keras/TensorFlow) for triage-level reasoning
"""

from loguru import logger
from config import settings

# -------------------------------
# Import core model pipeline functions
# -------------------------------

# YOLO + SAM Training and Inference
from .train_yolo_sam import train_yolo_sam_model, evaluate_yolo_sam_model
from .sam_fine_tune import finetune_sam2_1

# LLM Fine-tuning for triage reasoning

# -------------------------------
# Tool Registry (for CrewAI integration)
# -------------------------------

MODELS_REGISTRY = {
    "train_yolo_sam": train_yolo_sam_model,
    "evaluate_yolo_sam": evaluate_yolo_sam_model,
    "sam_segment": finetune_sam2_1,
}

logger.info("🧠 models module initialized — registered tools: "
            f"{list(MODELS_REGISTRY.keys())}")

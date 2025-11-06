# models/sam_finetune_2_1.py
import os
import subprocess
from loguru import logger
from config import settings

def finetune_sam2_1(
    roboflow_sam2_dataset_dir: str,
    sam2_repo_dir: str = None,
    train_config_yaml: str = None,
    output_dir: str = None,
    num_gpus: int = 1,
):
    """
    Fine-tune SAM-2.1 on a dataset exported from Roboflow in SAM-2 format.
    This uses Roboflow’s recommended training setup per their blog. :contentReference[oaicite:1]{index=1}

    Parameters:
    - roboflow_sam2_dataset_dir: path to dataset (exported via Roboflow SAM-2 export)
    - sam2_repo_dir: path to local sam2 clone (if None, assumes `./sam2`)
    - train_config_yaml: path to SAM-2 training config (e.g. Roboflow's provided YAML)
    - output_dir: where to save trained checkpoint & logs
    - num_gpus: how many GPUs to use
    """
    sam2_repo_dir = sam2_repo_dir or os.path.join(os.getcwd(), "sam2")
    output_dir = output_dir or settings.SAM_OUTPUT_DIR
    train_config_yaml = train_config_yaml or os.path.join(sam2_repo_dir, "configs", "train.yaml")

    logger.info(f"Starting SAM-2.1 fine-tune: dataset={roboflow_sam2_dataset_dir}")
    logger.info(f"SAM2 repo: {sam2_repo_dir}, config: {train_config_yaml}, out: {output_dir}")

    # Validate paths
    if not os.path.isdir(roboflow_sam2_dataset_dir):
        raise FileNotFoundError(f"Dataset directory not found: {roboflow_sam2_dataset_dir}")
    if not os.path.isdir(sam2_repo_dir):
        raise FileNotFoundError(f"SAM-2 repository directory not found: {sam2_repo_dir}")
    if not os.path.exists(train_config_yaml):
        raise FileNotFoundError(f"SAM-2 training config YAML not found: {train_config_yaml}")

    # Build command for training, per Roboflow blog:
    # python training/train.py -c 'configs/train.yaml' --use-cluster 0 --num-gpus 1
    train_script = os.path.join(sam2_repo_dir, "training", "train.py")
    if not os.path.exists(train_script):
        raise FileNotFoundError(f"train.py not found in SAM-2 repo at {train_script}")

    cmd = [
        "python", train_script,
        "-c", train_config_yaml,
        "--num-gpus", str(num_gpus),
        "--out-dir", output_dir
    ]
    # Roboflow blog uses `--use-cluster 0`, but we may skip if local
    cmd += ["--use-cluster", "0"]

    # Also pass in dataset directory via env or arguments if config yaml supports it
    env = os.environ.copy()
    env["SAM2_TRAIN_DATA"] = roboflow_sam2_dataset_dir  # only if your train.yaml reads this

    logger.info(f"Running training: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=sam2_repo_dir, env=env)
    if result.returncode != 0:
        logger.error("SAM-2.1 fine-tuning failed")
        raise RuntimeError("SAM-2.1 training script failed")

    # After training: assume checkpoint saved under out-dir
    checkpoint_path = os.path.join(output_dir, "checkpoints", "checkpoint.pt")
    logger.success(f"SAM-2.1 fine-tuning complete. Checkpoint: {checkpoint_path}")
    return {"checkpoint": checkpoint_path, "output_dir": output_dir}


def sam2_infer(image_path: str, checkpoint: str = None, sam2_repo_dir: str = None, device: str = "cuda"):
    """
    Run inference on a single image (or batch) using a fine-tuned SAM-2.1 model.

    Returns mask(s) via SAM-2 AutomaticMaskGenerator or via model API.
    """
    import torch
    from PIL import Image
    import numpy as np

    sam2_repo_dir = sam2_repo_dir or os.path.join(os.getcwd(), "sam2")
    if checkpoint is None:
        raise ValueError("You must provide a fine-tuned SAM-2.1 checkpoint")

    # Import build_sam2 function from sam2 repository
    try:
        from sam2.sam2.build_sam import build_sam2
        from sam2.sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    except ImportError as e:
        raise ImportError(f"Could not import sam2 modules: {e}. Make sure sam2 repo is in path.")

    # Load model
    # The config for model architecture should match what was used during training.
    # For example, Roboflow uses a `model_cfg` in their notebook.
    # You must know that config (e.g., `configs/sam2.1/sam2.1_hiera_b+.yaml`)
    model_cfg = os.environ.get("SAM2_MODEL_CFG", None)
    if model_cfg is None:
        raise ValueError("Please set SAM2_MODEL_CFG environment variable to your model's YAML config")

    model = build_sam2(model_cfg, checkpoint, device=device)
    mask_gen = SAM2AutomaticMaskGenerator(model)

    # Load image
    img = np.array(Image.open(image_path).convert("RGB"))
    masks = mask_gen.generate(img)

    # Convert masks to serializable form (e.g., list of dicts or binary numpy)
    masks_serial = [mask["segmentation"] if isinstance(mask, dict) else mask for mask in masks]
    return {"masks": masks_serial}

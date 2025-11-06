# data/autodistill_sam_annotate.py
"""
Auto-annotation utilities:
 - Grounding DINO auto-labeling via Autodistill (CaptionOntology)
 - Ultralytics auto_annotate wrapper (YOLO + SAM)
Usage:
  from data.autodistill_sam_annotate import run_grounding_dino_label, run_ultralytics_auto_annotate

  # Grounding DINO:
  run_grounding_dino_label(
      image_dir="data/images",
      ontology={"shipping container": "container", "red car": "car"},
      output_dir="data/autolabel_grounding_dino"
  )

  # Ultralytics auto_annotate (YOLO + SAM):
  run_ultralytics_auto_annotate(
      image_dir="data/images",
      output_dir="data/autolabel_ultralytics",
      det_model_path="runs/detect/best_yolo.pt",
      sam_model_path="checkpoints/sam2.1_b.pt",
      device="cuda:0"
  )
"""

import os
import json
from pathlib import Path
from typing import Dict, Optional, Any
from loguru import logger

# Defensive imports: only import if available; otherwise provide helpful error on use.
try:
    # Autodistill Grounding DINO wrapper package
    # As per https://docs.autodistill.com/base_models/grounding-dino/
    from autodistill_grounding_dino import GroundingDINO  # type: ignore
    from autodistill.detection import CaptionOntology  # type: ignore
    AUTODISTILL_AVAILABLE = True
except Exception as _e:
    GroundingDINO = None
    CaptionOntology = None
    AUTODISTILL_AVAILABLE = False

try:
    # Ultralytics
    from ultralytics.data.annotator import auto_annotate as ultralytics_auto_annotate
    from ultralytics import YOLO, SAM  # for optional use/validation
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ultralytics_auto_annotate = None
    YOLO = None
    SAM = None
    ULTRALYTICS_AVAILABLE = False

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ensure_dir(p: str):
    Path(p).mkdir(parents=True, exist_ok=True)


# -----------------------
# Grounding DINO wrapper
# -----------------------
def run_grounding_dino_label(
    image_dir: str,
    ontology: Dict[str, str],
    output_dir: Optional[str] = None,
    extension: str = ".jpg",
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Auto-label a folder of images using Autodistill's Grounding DINO base model & CaptionOntology.

    Parameters
    ----------
    image_dir : str
        Path to images folder.
    ontology : Dict[str,str]
        Mapping of caption -> class_name. Example: {"shipping container": "container"}
        Caption is the prompt sent to Grounding DINO; class_name is the label saved in generated annotations.
    output_dir : str, optional
        Where to save the generated labels. Defaults to ./autodistill_grounding_dino/<basename(image_dir)>.
    extension : str
        Image extension to search for (default ".jpg"). Use "" to label all supported ext.
    device : str, optional
        Device string (e.g., "cuda:0"). Handed to the GroundingDINO wrapper if supported.
    verbose : bool
        Print/log messages.

    Returns
    -------
    dict
        info dict with output_dir and counts.
    """
    image_dir = str(image_dir)
    output_dir = (
        output_dir or os.path.join("autodistill_grounding_dino", os.path.basename(os.path.normpath(image_dir)))
    )
    ensure_dir(output_dir)
    if verbose:
        logger.info(f"GroundingDINO labeling: {image_dir} -> {output_dir}")

    if not AUTODISTILL_AVAILABLE:
        msg = (
            "Autodistill GroundingDINO packages not installed. "
            "Install with: pip install autodistill-grounding-dino autodistill"
        )
        logger.warning(msg)
        # Create stub outputs for a few images so downstream code can proceed
        created = 0
        for f in os.listdir(image_dir):
            if extension and not f.lower().endswith(extension.lower()):
                continue
            if Path(f).suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            ann_path = Path(output_dir) / (Path(f).stem + ".json")
            stub = {"image": f, "labels": [{"caption": list(ontology.keys())[0], "class": list(ontology.values())[0], "bbox": [0, 0, 10, 10], "score": 0.5}]}
            with open(ann_path, "w") as fh:
                json.dump(stub, fh)
            created += 1
            if created >= 10:
                break
        return {"output_dir": output_dir, "stub": True, "created": created}

    # Build CaptionOntology and GroundingDINO model
    caption_ontology = CaptionOntology(ontology)
    model_kwargs = {}
    if device:
        model_kwargs["device"] = device

    base_model = GroundingDINO(ontology=caption_ontology, **model_kwargs)

    # Use GroundingDINO.label(...) which per docs labels a folder.
    # The label call may accept arguments: path, extension=".jpeg" etc.
    try:
        # The autodistill GroundingDINO Quickstart suggests:
        # base_model.label("./context_images", extension=".jpeg")
        base_model.label(image_dir, extension=extension)
    except TypeError:
        # Fallback call signature if label requires different args
        base_model.label(image_dir)

    # The autodistill wrapper will typically write JSON files into the same folder or a default place.
    # If you want outputs in a specific folder, you can move them (not all GroundingDINO wrappers expose target dir).
    # So we attempt to collect any generated annotation files (common extensions .json or .txt) in image_dir.
    generated = []
    for f in os.listdir(image_dir):
        if f.lower().endswith((".json", ".txt")) and Path(f).stem in {Path(i).stem for i in os.listdir(image_dir)}:
            # move to output_dir
            src = Path(image_dir) / f
            dst = Path(output_dir) / f
            try:
                src.rename(dst)
                generated.append(str(dst))
            except Exception:
                # if rename fails, fallback to copy
                import shutil

                shutil.copy(str(src), str(dst))
                generated.append(str(dst))

    return {"output_dir": output_dir, "generated": generated, "stub": False}


# -----------------------
# Ultralytics auto_annotate wrapper
# -----------------------
def run_ultralytics_auto_annotate(
    image_dir: str,
    output_dir: Optional[str] = None,
    det_model: Optional[str] = None,
    sam_model: Optional[str] = None,
    device: str = "cuda:0",
    imgsz: int = 640,
    conf: float = 0.25,
    iou: float = 0.45,
    max_det: int = 300,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Run Ultralytics auto_annotate for YOLO detection + SAM segmentation.

    Parameters
    ----------
    image_dir : str
        Path to images.
    output_dir : str or None
        Destination directory for annotations. Default: ./autolabel_ultralytics/<basename(image_dir)>
    det_model : str or YOLO object
        Path to YOLO .pt or ultralytics YOLO object. If None, will attempt to use YOLO() default.
    sam_model : str or SAM object
        Path to SAM checkpoint or ultralytics SAM object.
    device : str
        Device string, e.g., "cuda:0" or "cpu".
    imgsz : int
        Resize image size used by detector.
    conf, iou, max_det : float
        YOLO detection hyperparameters.
    """
    image_dir = str(image_dir)
    output_dir = output_dir or os.path.join("autolabel_ultralytics", os.path.basename(os.path.normpath(image_dir)))
    ensure_dir(output_dir)
    if verbose:
        logger.info(f"Ultralytics auto_annotate: {image_dir} -> {output_dir}")

    if not ULTRALYTICS_AVAILABLE or ultralytics_auto_annotate is None:
        logger.warning("Ultralytics packages not available — writing stub YOLO txt labels for a few images")
        created = 0
        for f in os.listdir(image_dir):
            if Path(f).suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                continue
            txt_path = Path(output_dir) / (Path(f).stem + ".txt")
            with open(txt_path, "w") as fh:
                # YOLO txt format: <class> <x_center> <y_center> <width> <height> (normalized)
                fh.write("0 0.5 0.5 0.2 0.2\n")
            created += 1
            if created >= 10:
                break
        return {"output_dir": output_dir, "stub": True, "created": created}

    # If user supplied strings, try to initialize model objects
    det_model_obj = det_model
    sam_model_obj = sam_model

    # Support passing model file paths (strings)
    if isinstance(det_model, str):
        try:
            det_model_obj = YOLO(det_model)
        except Exception as e:
            logger.warning(f"Could not instantiate YOLO from {det_model}: {e}; passing path to auto_annotate instead")
            det_model_obj = det_model  # some auto_annotate signatures accept string path

    if isinstance(sam_model, str):
        try:
            sam_model_obj = SAM(sam_model)
        except Exception as e:
            logger.warning(f"Could not instantiate SAM from {sam_model}: {e}; passing path to auto_annotate instead")
            sam_model_obj = sam_model

    # Call ultralytics.data.annotator.auto_annotate
    try:
        # The auto_annotate signature (ultralytics) accepts several parameters:
        # auto_annotate(data=..., det_model=..., seg_model=..., device=..., output_dir=..., imgsz=..., conf=..., iou=..., max_det=...)
        ultralytics_auto_annotate(
            data=image_dir,
            det_model=det_model_obj,
            seg_model=sam_model_obj,
            device=device,
            output_dir=output_dir,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=max_det,
        )
    except TypeError:
        # If function signature differs, attempt a simpler call
        try:
            ultralytics_auto_annotate(image_dir, det_model_obj, sam_model_obj, device, output_dir)
        except Exception as e:
            logger.error(f"Ultralytics auto_annotate failed with error: {e}")
            raise

    # The ultralytics auto_annotate will write output files in output_dir (YOLO txts, masks)
    generated_files = [str(p) for p in Path(output_dir).rglob("*") if p.is_file()]
    return {"output_dir": output_dir, "generated_files_count": len(generated_files), "generated_files": generated_files[:200]}


# -----------------------
# Combined orchestration function
# -----------------------
def run_combined_autolabel_pipeline(
    image_dir: str,
    grounding_ontology: Optional[Dict[str, str]] = None,
    grounding_output_dir: Optional[str] = None,
    ultralytics_output_dir: Optional[str] = None,
    det_model_path: Optional[str] = None,
    sam_model_path: Optional[str] = None,
    device: str = "cuda:0",
    dry_run: bool = False,
):
    """
    High-level pipeline:
      1. Run GroundingDINO auto-label -> outputs JSON labels (caption -> class)
      2. Run Ultralytics auto_annotate (YOLO + SAM) to generate masks and YOLO labels
    Returns combined info.
    """
    logger.info("Starting combined auto-label pipeline")
    image_dir = str(image_dir)

    # Step 1: Grounding DINO based auto-labeling (optional)
    grounding_out = None
    if grounding_ontology:
        grounding_out = run_grounding_dino_label(
            image_dir=image_dir,
            ontology=grounding_ontology,
            output_dir=grounding_output_dir,
            extension="",  # label all supported ext
            device=device,
            verbose=True,
        )
        logger.info(f"Grounding DINO output: {grounding_out}")

    # Step 2: Ultralytics YOLO + SAM auto annotation (create segmentation masks)
    ultralytics_out = None
    if not dry_run:
        ultralytics_out = run_ultralytics_auto_annotate(
            image_dir=image_dir,
            output_dir=ultralytics_output_dir,
            det_model=det_model_path,
            sam_model=sam_model_path,
            device=device,
        )
        logger.info(f"Ultralytics auto_annotate output: {ultralytics_out}")
    else:
        logger.info("Dry run: skipping ultralytics auto_annotate step")

    return {"grounding": grounding_out, "ultralytics": ultralytics_out}


# -----------------------
# CLI
# -----------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Autodistill Grounding DINO + Ultralytics SAM auto-annotation wrapper")
    parser.add_argument("--images", type=str, required=True, help="Path to images folder")
    parser.add_argument("--grounding-ontology", type=str, default=None, help="Path to JSON file with ontology {caption:class}")
    parser.add_argument("--grounding-out", type=str, default=None, help="Grounding DINO output dir")
    parser.add_argument("--ultralytics-out", type=str, default=None, help="Ultralytics auto_annotate output dir")
    parser.add_argument("--det-model", type=str, default=None, help="YOLO detection model path (.pt)")
    parser.add_argument("--sam-model", type=str, default=None, help="SAM model checkpoint path")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device string for models")
    parser.add_argument("--dry-run", action="store_true", help="Don't run heavy ultralytics auto_annotate step")
    args = parser.parse_args()

    ontology = None
    if args.grounding_ontology:
        try:
            with open(args.grounding_ontology, "r") as fh:
                ontology = json.load(fh)
        except Exception as e:
            logger.error(f"Failed to read ontology JSON: {e}")
            raise

    result = run_combined_autolabel_pipeline(
        image_dir=args.images,
        grounding_ontology=ontology,
        grounding_output_dir=args.grounding_out,
        ultralytics_output_dir=args.ultralytics_out,
        det_model_path=args.det_model,
        sam_model_path=args.sam_model,
        device=args.device,
        dry_run=args.dry_run,
    )

    logger.info(f"Pipeline finished: {result}")


from loguru import logger
from crewai import Crew, Process, Flow
from .builder import CrewTrainingBuilder
from config import settings
from pipelines.orchestrator import run_pipeline_with_agents

# === Tool Imports ===
from data.dataset_loader import prepare_dataset
from data.autodistill_sam_annotate import run_sam_auto_annotate
from data.prepare_yolo_yaml import write_yolo_data_yaml
from model.train_yolo_sam import train_yolo
from model.sam_fine_tune import finetune_sam2_1



# === Tool Registry ===
TOOLS_REGISTRY = {
    "load_dataset": prepare_dataset,
    "auto_annotate": run_sam_auto_annotate,
    "prepare_yaml": write_yolo_data_yaml,
    "yolo_train": train_yolo,
    "sam_infer": finetune_sam2_1,
}


# === Core Orchestration Function ===
def orchestrate_workflow(agents_yaml="config/agents.yaml", tasks_yaml="config/tasks.yaml", epochs: int = 3):
    """
    Main orchestration function to build, train, and execute the entire CrewAI pipeline.
    """

    logger.info("⚙️ Initializing CrewAI Orchestration Workflow...")
    logger.info(f"Using configuration files: Agents → {agents_yaml}, Tasks → {tasks_yaml}")

    try:
        # === Step 1: Build the Crew ===
        crew_builder = CrewTrainingBuilder()
        crew_instance = crew_builder.crew()
        logger.info("✅ Crew successfully built and registered.")

        # === Step 2: Define a Flow ===
        training_flow = Flow(
            name="Neural Triage Training Flow",
            description="Flow to handle dataset ingestion, annotation, model training, and LLM triage steps.",
            process=Process.sequential,  # Tasks run in order
            verbose=True,
        )

        # === Step 3: Train the Crew ===
        n_iterations = epochs
        inputs = {"topic": "Neural Plaque & Lesion Detection", "mode": "training"}
        filename = f"{settings.CREW_CHECKPOINTS}/trained_crew.pkl"

        logger.info(f"🏋️ Starting CrewAI training for {n_iterations} iterations...")
        crew_instance.train(
            n_iterations=n_iterations,
            inputs=inputs,
            filename=filename,
        )
        logger.success("✅ CrewAI training completed and model checkpoint saved.")

        # === Step 4: Run Orchestrated Pipeline ===
        logger.info("🚀 Running Real-time Orchestration Pipeline using trained Crew Agents...")
        result = run_pipeline_with_agents(crew_instance.agents)

        logger.success("🎯 Pipeline Execution Completed Successfully!")
        return result

    except Exception as e:
        logger.error(f"❌ Error during CrewAI orchestration: {e}")
        raise Exception(f"An error occurred during CrewAI workflow orchestration: {e}")
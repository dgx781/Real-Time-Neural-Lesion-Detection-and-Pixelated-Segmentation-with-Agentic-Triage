# models/triage_reasoner.py
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from loguru import logger
import torch
import os

class LocalLLMTriageReasoner:
    """
    Uses a local HuggingFace LLM (e.g., DeepSeek, Mistral, LLaMA)
    to generate triage summaries from segmentation results.
    """

    def __init__(self, model_id=None, device=None):
        self.model_id = model_id or os.getenv("LOCAL_LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Loading local LLM: {self.model_id} on {self.device}")

        try:
            self.pipe = pipeline(
                "text-generation",
                model=self.model_id,
                tokenizer=self.model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None,
                max_new_tokens=300,
                temperature=0.4,
                top_p=0.9
            )
            logger.success("Local LLM pipeline initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to load model {self.model_id}: {e}")
            self.pipe = None

    def reason(self, segmentation_result: dict):
        """
        Generates triage reasoning text from segmentation data.
        segmentation_result: dict containing lesion area, mask stats, confidence, etc.
        """
        if not self.pipe:
            logger.error("Pipeline not initialized.")
            return {"triage_text": "Error: Model not loaded."}

        prompt = f"""
        You are a clinical triage assistant. Analyze the following segmentation output:
        {segmentation_result}

        Provide:
        - Summary of lesion characteristics
        - Possible health implications
        - Triage urgency (Low/Medium/High)
        - Recommendation for next action
        """

        try:
            out = self.pipe(prompt)[0]["generated_text"]
            logger.success("Local LLM reasoning complete.")
            return {"triage_text": out}
        except Exception as e:
            logger.error(f"Triage reasoning failed: {e}")
            return {"triage_text": "Error generating reasoning."}


# Convenience function for CrewAI tools registry
def triage_reason(segmentation_result: dict):
    model = LocalLLMTriageReasoner()
    return model.reason(segmentation_result)

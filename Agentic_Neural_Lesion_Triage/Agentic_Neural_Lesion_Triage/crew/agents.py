# crew/agents.py
"""
CrewBase + Agent structure for Agentic Neural Triage.

Provides three agent factory methods:
 - DataAgent
 - ModelAgent
 - TriageAgent

This version follows the CrewAI class structure and omits
model, data, and memory implementation details.
"""

from typing import Any, Dict
import os
import yaml
from loguru import logger

# CrewAI base classes
from crewai import Agent
from crewai.project import CrewBase, agent as agent_decorator


# --------------------------
# Load Agent Configurations
# --------------------------
AGENTS_YAML_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "config", "agents.yaml")
)

def load_agents_config(path: str = AGENTS_YAML_PATH) -> Dict[str, Any]:
    """Load agent configuration from YAML file."""
    if not os.path.exists(path):
        logger.warning(f"⚠️  agents.yaml not found at {path}; using defaults.")
        return {}
    with open(path, "r") as file:
        return yaml.safe_load(file) or {}

AGENTS_CONFIG = load_agents_config(AGENTS_YAML_PATH)


def _agent_cfg(agent_name: str) -> Dict[str, Any]:
    """Return configuration for a specific agent."""
    cfg_list = AGENTS_CONFIG.get("agents", [])
    for cfg in cfg_list:
        if cfg.get("name") == agent_name:
            return cfg
    return {}


# --------------------------
# Agent Factory Class
# --------------------------
@CrewBase
class NeuralTriageCrew:
    """CrewBase exposing agent factory methods used in the project."""

    agents_config = AGENTS_CONFIG

    @agent_decorator
    def DataAgent(self) -> Agent:
        cfg = _agent_cfg("DataAgent")
        return Agent(
            role=cfg.get("role", "Data Pipeline Agent"),
            goal=cfg.get("goal", "Handle data ingestion and preparation."),
            backstory=cfg.get("backstory", "Specialized in preprocessing and structuring data."),
            llm=cfg.get("llm", "gpt-4"),
            verbose=cfg.get("verbose", True),
            allow_delegation=cfg.get("allow_delegation", False),
            max_iter=cfg.get("max_iter", 10),
            max_retry_limit=cfg.get("max_retry_limit", 2),
            allow_code_execution=cfg.get("allow_code_execution", False),
            multimodal=cfg.get("multimodal", False),
        )

    @agent_decorator
    def ModelAgent(self) -> Agent:
        cfg = _agent_cfg("ModelAgent")
        return Agent(
            role=cfg.get("role", "Model Training Agent"),
            goal=cfg.get("goal", "Responsible for training and evaluation tasks."),
            backstory=cfg.get("backstory", "Expert in building and fine-tuning models."),
            llm=cfg.get("llm", "gpt-4"),
            verbose=cfg.get("verbose", True),
            allow_delegation=cfg.get("allow_delegation", False),
            max_iter=cfg.get("max_iter", 15),
            allow_code_execution=cfg.get("allow_code_execution", False),
            multimodal=cfg.get("multimodal", False),
        )

    @agent_decorator
    def TriageAgent(self) -> Agent:
        cfg = _agent_cfg("TriageAgent")
        return Agent(
            role=cfg.get("role", "Triage Agent"),
            goal=cfg.get("goal", "Analyze and decide workflow transitions."),
            backstory=cfg.get("backstory", "Coordinates between data and model agents for task triage."),
            llm=cfg.get("llm", "gpt-4"),
            verbose=cfg.get("verbose", True),
            allow_delegation=cfg.get("allow_delegation", False),
            max_iter=cfg.get("max_iter", 10),
            allow_code_execution=cfg.get("allow_code_execution", False),
            multimodal=cfg.get("multimodal", False),
        )

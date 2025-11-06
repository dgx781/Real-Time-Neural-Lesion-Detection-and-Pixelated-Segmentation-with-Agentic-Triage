# crew/__init__.py
"""
CrewAI Orchestration Package
============================

This package provides the classes and functions required to create,
train, and orchestrate CrewAI agents for the Agentic Neural Triage project.

Modules:
    - agents.py: Defines the CrewAgent class (agents with tools & memory)
    - memory.py: Defines the CrewMemory class (episodic/contextual memory)
    - tasks.py: Defines the CrewTask class (agent task + reward logic)
    - trainer.py: Defines the CrewTrainer (builds and trains agents from YAML)
    - builder.py: Utility for building & training CrewAI easily
    - core.py: High-level orchestration of agents in the end-to-end workflow
"""

from .agents import CrewAgent
from .memory import CrewMemory
from .tasks import CrewTask
from .trainer import CrewTrainer
from .builder import build_and_train_crewai
from .core import orchestrate_workflow

__all__ = [
    "CrewAgent",
    "CrewMemory",
    "CrewTask",
    "CrewTrainer",
    "build_and_train_crewai",
    "orchestrate_workflow",
]

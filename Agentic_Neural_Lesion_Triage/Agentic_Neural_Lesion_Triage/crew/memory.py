# crew/memory.py
"""
Custom CrewAI-compatible memory module for the Agentic Neural Triage project.

Implements hybrid episodic + long-term memory using CrewAI’s built-in
memory architecture and an SQLite backend. Compatible with Crew, Agents,
and Tasks defined in core.py and orchestrator.py.
"""

import os
from typing import Any, List, Optional
from datetime import datetime

from crewai import Crew, Agent, Task, Process
from crewai.memory import LongTermMemory
from crewai.memory.storage.ltm_sqlite_storage import LTMSQLiteStorage


class CrewMemoryManager:
    """
    High-level wrapper to manage short-term and long-term memory
    for the CrewAI agentic workflow. Provides add, recall, and persist
    capabilities using SQLite-based long-term memory.
    """

    def __init__(
        self,
        name: str = "NeuralTriageCrew",
        storage_dir: str = "./storage",
        db_name: str = "memory.db",
        maxlen: int = 500,
    ):
        self.name = name
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self.db_path = os.path.join(self.storage_dir, db_name)

        # Initialize CrewAI Long-Term Memory system
        self.long_term_memory = LongTermMemory(
            storage=LTMSQLiteStorage(db_path=self.db_path)
        )

        # Initialize the Crew with memory enabled
        self.crew = Crew(
            agents=[],
            tasks=[],
            process=Process.sequential,
            memory=True,  # Enables STM, LTM, and entity memory
            long_term_memory=self.long_term_memory,
            verbose=True,
        )

        # Maintain a simple in-memory short-term buffer
        self.short_term_buffer: List[Any] = []
        self.maxlen = maxlen

    # -----------------------------
    # Memory Operations
    # -----------------------------

    def add(self, item: Any, category: str = "episodic") -> None:
        """Adds an item to short-term and long-term memory."""
        timestamp = datetime.now().isoformat()
        memory_entry = {"timestamp": timestamp, "type": category, "content": str(item)}

        # Short-term memory
        if len(self.short_term_buffer) >= self.maxlen:
            self.short_term_buffer.pop(0)
        self.short_term_buffer.append(memory_entry)

        # Persist to long-term memory (CrewAI managed)
        self.long_term_memory.store(
            entity_id=self.name,
            memory=memory_entry["content"],
            metadata={"category": category, "timestamp": timestamp},
        )

        print(f"[🧠] Added to memory: {item}")

    def recall(self, query: Optional[str] = None, limit: int = 10) -> List[str]:
        """Retrieves relevant entries from long-term memory (and optionally STM)."""
        print("[🔍] Recalling from memory...")
        stm_matches = []

        if query:
            stm_matches = [
                e for e in self.short_term_buffer if query.lower() in e["content"].lower()
            ]
            ltm_matches = self.long_term_memory.query(query, limit=limit)
        else:
            stm_matches = list(self.short_term_buffer)
            ltm_matches = self.long_term_memory.query("", limit=limit)

        combined = stm_matches + [
            {"timestamp": datetime.now().isoformat(), "type": "ltm", "content": r}
            for r in ltm_matches
        ]
        return combined

    def save(self) -> None:
        """Force synchronization of buffered memory entries to disk."""
        self.long_term_memory.flush()
        print(f"[💾] Long-term memory saved at {self.db_path}")

    def load(self) -> None:
        """Initialize memory from existing SQLite storage."""
        print(f"[📂] Loading memory from {self.db_path} ...")
        # The CrewAI LongTermMemory handles internal lazy loading;
        # we can fetch existing data for validation/logging.
        entries = self.long_term_memory.query("", limit=5)
        print(f"[✅] Loaded {len(entries)} memory entries from storage.")

    def summary(self):
        """Prints a brief summary of memory statistics."""
        print(f"🧠 Crew Memory Summary — {self.name}")
        print(f"   Storage: {self.db_path}")
        print(f"   Short-term entries: {len(self.short_term_buffer)}")
        print(f"   Long-term entries (approx): {self.long_term_memory.count()}")

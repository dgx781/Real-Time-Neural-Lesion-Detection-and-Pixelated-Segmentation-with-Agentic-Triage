# crew/tasks.py
"""
CrewAI-based Task definitions for the Agentic Neural Triage system.

Defines tasks for each agent:
 - ResearchTask
 - ReportingTask
 - SummaryTask

Each task is linked to an Agent (from agents.py) and specifies
its description, expected output, and output formatting preferences.
"""

from crewai import Task, Crew, Process
from crewai.project import CrewBase, task as task_decorator, crew
from loguru import logger


@CrewBase
class NeuralTriageTasks:
    """Defines all CrewAI Task configurations and execution flow."""

    @task_decorator
    def ResearchTask(self, researcher_agent):
        """Task: Conduct AI research using the researcher agent."""
        return Task(
            description=(
                "Conduct a comprehensive research on the topic of AI Agents. "
                "Focus on their architecture, use cases, evolution, and relevance as of 2025."
            ),
            expected_output=(
                "A structured list of 10 key insights about AI Agents, "
                "including their applications and recent advancements."
            ),
            agent=researcher_agent,
            markdown=True
        )

    @task_decorator
    def ReportingTask(self, reporting_agent):
        """Task: Create a detailed report from the research context."""
        return Task(
            description=(
                "Take the research context provided and elaborate on each point to "
                "form a detailed report with comprehensive explanations."
            ),
            expected_output=(
                "A fully formatted markdown report with sections for each research topic."
            ),
            agent=reporting_agent,
            markdown=True,
            output_file="ai_agents_report.md"
        )

    @task_decorator
    def SummaryTask(self, summary_agent):
        """Task: Summarize key takeaways for final reporting."""
        return Task(
            description=(
                "Summarize the detailed report into concise, high-level key takeaways "
                "for executive review and decision-making."
            ),
            expected_output=(
                "A short summary with 5 concise bullet points capturing the main insights."
            ),
            agent=summary_agent,
            markdown=True
        )


# ------------------------------------
# Crew Definition for Task Execution
# ------------------------------------
@crew
class NeuralTriageCrew:
    """Defines how agents and tasks interact and the process flow."""

    process = Process.sequential  # Tasks will run sequentially
    verbose = True

    def __init__(self, researcher, reporter, summarizer):
        """Initialize crew with agents and tasks."""
        self.agents = [researcher, reporter, summarizer]

        self.tasks = [
            NeuralTriageTasks().ResearchTask(researcher),
            NeuralTriageTasks().ReportingTask(reporter),
            NeuralTriageTasks().SummaryTask(summarizer),
        ]

        # Assemble the Crew
        self.crew = Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=self.process,
            verbose=self.verbose,
        )

    def kickoff(self):
        """Execute all tasks in sequence."""
        logger.info("🚀 Starting Crew Execution Pipeline...")
        result = self.crew.kickoff()
        logger.info("✅ Crew Execution Completed.")
        return result

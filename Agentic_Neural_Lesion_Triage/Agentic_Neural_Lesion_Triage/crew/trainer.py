
import os
from loguru import logger
from crewai import Agent, Crew, Task, LLM
from crewai.project import CrewBase, agent, crew
from crewai_tools import SerperDevTool
from .memory import CrewMemory

@CrewBase
class CrewTrainingPipeline:
    """Crew Training and Evaluation Pipeline"""

    # You can define a config YAML path if needed
    agents_config = "config/agents.yaml"

    @agent
    def researcher(self) -> Agent:
        """Researcher Agent that gathers and analyzes AI-related insights"""
        return Agent(
            role="AI Researcher",
            goal="Conduct thorough research and synthesize information about CrewAI agents and training workflows.",
            backstory=(
                "You are a top-tier research agent skilled in discovering patterns "
                "and collecting the latest AI innovations and methodologies."
            ),
            llm=LLM(model="gpt-4o"),  # Or "anthropic/claude-3-sonnet-20240229-v1:0"
            verbose=True,
            tools=[SerperDevTool()],
        )

    @agent
    def trainer_evaluator(self) -> Agent:
        """Trainer Evaluator Agent for performance assessment"""
        return Agent(
            role="Training Evaluator",
            goal="Evaluate agent performance, monitor progress, and provide structured feedback for CrewAI training.",
            backstory=(
                "With extensive experience in AI model evaluation and feedback loops, "
                "you provide accurate and detailed performance analysis."
            ),
            llm=LLM(model="gpt-4o"),
            verbose=True,
        )

    @crew
    def crew(self) -> Crew:
        """Crew setup including agents and tasks"""

        # Define tasks
        research_task = Task(
            description="""
                Conduct comprehensive research about AI agent collaboration and CrewAI training frameworks.
                Gather and summarize the most important developments and frameworks available in 2025.
            """,
            expected_output="""
                A bullet list with 10 key findings and summarized information about CrewAI training systems.
            """,
            agent=self.researcher(),
        )

        training_task = Task(
            description="""
                Evaluate the performance of the research task output and provide actionable feedback.
                Make sure to identify improvement areas and reward performance accordingly.
            """,
            expected_output="""
                A performance evaluation report containing scores, metrics, and improvement suggestions.
            """,
            agent=self.trainer_evaluator(),
            markdown=True,
            output_file="training_evaluation.md",
        )

        # Build the crew
        return Crew(
            agents=[self.researcher(), self.trainer_evaluator()],
            tasks=[research_task, training_task],
            verbose=True,
        )
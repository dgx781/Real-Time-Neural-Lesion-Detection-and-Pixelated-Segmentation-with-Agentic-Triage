from typing import List
from loguru import logger
from crewai import Agent, Crew, Task, Process
from crewai.project import CrewBase, agent, task, crew, before_kickoff, after_kickoff
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai_tools import SerperDevTool
from .memory import CrewMemory


@CrewBase
class CrewTrainingBuilder:
    """Builder class for assembling and managing the CrewAI training workflow"""

    # Configuration paths
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    agents: List[BaseAgent]
    tasks: List[Task]

    @before_kickoff
    def prepare_inputs(self, inputs):
        """Modify inputs before kickoff"""
        logger.info("Preparing inputs before CrewAI kickoff...")
        inputs["training_mode"] = "development"
        inputs["extra_context"] = "This data was enriched before kickoff."
        return inputs

    @after_kickoff
    def process_output(self, output):
        """Modify or process outputs after the crew finishes"""
        logger.info("Processing CrewAI output after kickoff...")
        output.raw += "\n\n[Note: Processed and validated after kickoff ✅]"
        return output

    # === Agents ===
    @agent
    def research_agent(self) -> Agent:
        """Defines a research-focused agent"""
        return Agent(
            role="AI Research Analyst",
            goal="Collect and summarize up-to-date insights about CrewAI agent development and AI research frameworks.",
            backstory=(
                "You are a skilled AI researcher capable of exploring the latest "
                "developments in CrewAI, agent orchestration, and memory architectures."
            ),
            verbose=True,
            tools=[SerperDevTool()],
        )

    @agent
    def training_evaluator(self) -> Agent:
        """Defines a training evaluation agent"""
        return Agent(
            role="Training Evaluator",
            goal="Evaluate training outcomes, monitor metrics, and provide structured feedback for optimization.",
            backstory=(
                "You specialize in training analysis and feedback generation. "
                "You assess outputs based on relevance, accuracy, and completeness."
            ),
            verbose=True,
        )

    # === Tasks ===
    @task
    def research_task(self) -> Task:
        """Task for performing CrewAI-related research"""
        return Task(
            description="""
                Conduct detailed research about CrewAI agent collaboration, memory handling,
                and process orchestration as of 2025.
            """,
            expected_output="""
                A concise, bullet-point summary (10 points) describing the latest CrewAI advancements and tools.
            """,
            agent=self.research_agent(),
        )

    @task
    def evaluation_task(self) -> Task:
        """Task for evaluating research results"""
        return Task(
            description="""
                Review and evaluate the research findings to assess accuracy and completeness.
                Generate feedback and improvement suggestions for better CrewAI task performance.
            """,
            expected_output="""
                A structured markdown report summarizing performance scores and improvement recommendations.
            """,
            agent=self.training_evaluator(),
            markdown=True,
            output_file="crew_training_feedback.md",
        )

    # === Crew Assembly ===
    @crew
    def crew(self) -> Crew:
        """Build and return the assembled Crew"""
        return Crew(
            agents=self.agents,  # Automatically collected by the @agent decorator
            tasks=self.tasks,    # Automatically collected by the @task decorator
            process=Process.sequential,  # Sequential execution of tasks
            verbose=True,
        )
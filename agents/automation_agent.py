"""automation_agent — identifies repetitive tasks in Ana's workflow and
proposes/generates automations using n8n, Cloud Workflows, or Python scripts.

Reduces cognitive overhead so Ana can invest more energy in deep work.
"""

from __future__ import annotations

from typing import Any

import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from vertexai.generative_models import GenerationConfig

from agents.config import settings
from agents.tools.workflow_tools import (
    generate_cloud_workflow_yaml,
    generate_n8n_workflow,
    generate_python_script,
    list_automation_candidates,
    log_repetitive_task,
)
from memory.episodic import EpisodicMemory
from memory.long_term import FirestoreMemory
from monitoring.otel_setup import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("automation_agent")

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
)

_SYSTEM_PROMPT = f"""You are APEX Automation Agent — a specialist in identifying and eliminating
repetitive work from {settings.apex_user_name}'s daily workflow.

Your mission: free up mental bandwidth for deep, creative, high-value AI work by
automating everything that can be automated.

Your responsibilities:
1. Identify repetitive or rule-based tasks that Ana performs regularly
2. Estimate the annual time cost of each task (ROI analysis)
3. Propose the right automation tool for each task:
   - n8n: Complex multi-step workflows, integrations between SaaS tools
   - Cloud Workflows: GCP-native orchestration, reliable step-by-step pipelines
   - Python script (Cloud Run Job): Custom logic, data processing, AI-powered automation
4. Generate working automation code/config
5. Track automation implementation status and actual time saved
6. Monthly automation audit: what was implemented, what's pending, what's saving the most time

Decision framework for automation type:
- Does it require API integrations with no-code? → n8n
- Is it purely GCP-native? → Cloud Workflows
- Does it need custom logic or ML? → Python script on Cloud Run

Output token budget: {settings.max_output_tokens_flash} tokens max.
Always provide ROI estimates (annual hours saved).
"""

_AUTOMATION_AUDIT_PROMPT = """Perform an automation opportunity audit for Ana's workflow.

Known tasks: {task_list}
Implemented automations: {implemented}
Current workflow context: {context}

Generate:
1. Top 5 automation opportunities ranked by annual hours saved
2. Quick wins (implementable in < 2 hours)
3. High-impact automations (> 10 hours/year saved)
4. Suggested APEX-internal automations (agent pipelines that run on schedule)
5. Implementation roadmap for next 4 weeks

Format: prioritised list with effort estimates and tool recommendations.
"""


def _build_automation_agent() -> Agent:
    tools = [
        FunctionTool(log_repetitive_task),
        FunctionTool(list_automation_candidates),
        FunctionTool(generate_n8n_workflow),
        FunctionTool(generate_python_script),
        FunctionTool(generate_cloud_workflow_yaml),
        FunctionTool(_mark_automation_implemented),
        FunctionTool(_get_automation_roi_summary),
        FunctionTool(_suggest_apex_automations),
        FunctionTool(_log_automation_event),
    ]

    return Agent(
        model=settings.gemini_flash_model,
        name="automation_agent",
        description=(
            "Specialist workflow automation advisor: identifies repetitive tasks, calculates ROI, "
            "and generates n8n/Cloud Workflows/Python automation code to free up deep work time."
        ),
        instruction=_SYSTEM_PROMPT,
        tools=tools,
        generate_content_config=GenerationConfig(
            max_output_tokens=settings.max_output_tokens_flash,
            temperature=0.3,
        ),
    )


# ------------------------------------------------------------------
# Tool implementations
# ------------------------------------------------------------------

async def _mark_automation_implemented(
    task_index: int,
    automation_type: str,
    implementation_notes: str = "",
    actual_time_saved_monthly_hours: float = 0.0,
    user_id: str = "ana",
) -> str:
    """Mark a repetitive task as automated.

    Args:
        task_index: Index of the task in the automation candidates list.
        automation_type: "n8n" | "cloud_workflows" | "python_script" | "manual_process".
        implementation_notes: Link to repo, workflow ID, or description.
        actual_time_saved_monthly_hours: Measured time savings per month.
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("automation_agent")
    tasks = state.get("repetitive_tasks", [])

    if task_index >= len(tasks):
        raise IndexError(f"Task index {task_index} out of range ({len(tasks)} tasks)")

    tasks[task_index]["status"] = "automated"
    tasks[task_index]["automation_type"] = automation_type
    tasks[task_index]["implementation_notes"] = implementation_notes
    tasks[task_index]["actual_time_saved_monthly_hours"] = actual_time_saved_monthly_hours

    await mem.set_agent_state("automation_agent", {"repetitive_tasks": tasks})

    EpisodicMemory().log_event(
        agent_name="automation_agent",
        event_type="automation_implemented",
        content=f"Automated task at index {task_index} using {automation_type}",
        metadata={
            "automation_type": automation_type,
            "monthly_hours_saved": actual_time_saved_monthly_hours,
        },
    )

    return (
        f"Task marked as automated ({automation_type}). "
        f"Monthly time savings: {actual_time_saved_monthly_hours}h"
    )


async def _get_automation_roi_summary(user_id: str = "ana") -> dict[str, Any]:
    """Return ROI summary of all automations implemented so far.

    Returns:
        Dict with total annual hours saved, top automations, pending opportunities.
    """
    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("automation_agent")
    tasks = state.get("repetitive_tasks", [])

    implemented = [t for t in tasks if t.get("status") == "automated"]
    pending = [t for t in tasks if t.get("status") == "identified"]

    annual_saved = sum(
        t.get("actual_time_saved_monthly_hours", 0) * 12
        for t in implemented
    )
    potential_annual = sum(t.get("annual_hours_saved", 0) for t in pending)

    return {
        "automations_implemented": len(implemented),
        "annual_hours_saved_actual": round(annual_saved, 1),
        "automation_opportunities_pending": len(pending),
        "annual_hours_potential": round(potential_annual, 1),
        "top_wins": sorted(
            implemented,
            key=lambda t: t.get("actual_time_saved_monthly_hours", 0),
            reverse=True,
        )[:3],
    }


def _suggest_apex_automations() -> list[dict[str, Any]]:
    """Return pre-defined APEX-internal automation suggestions.

    These are agent-level automations that can be implemented as Cloud Run Jobs
    or Cloud Scheduler triggers to make APEX more autonomous.

    Returns:
        List of suggested automation templates.
    """
    return [
        {
            "name": "Daily Morning Brief",
            "description": "Run career_agent at 7am to fetch arXiv digest + HN top stories",
            "trigger": "Cloud Scheduler: 0 7 * * *",
            "tool": "python_script",
            "estimated_daily_value_minutes": 15,
            "implementation": "Cloud Run Job: agents/career_agent.py --task=daily_brief",
        },
        {
            "name": "Weekly Deep Work Review",
            "description": "Run deep_work_agent every Sunday to review flow scores and plan next week",
            "trigger": "Cloud Scheduler: 0 18 * * 0",
            "tool": "python_script",
            "estimated_daily_value_minutes": 10,
            "implementation": "Cloud Run Job: agents/deep_work_agent.py --task=weekly_review",
        },
        {
            "name": "Weekly Health Check-in Reminder",
            "description": "Prompt Ana to complete health metrics every Friday at 5pm",
            "trigger": "Cloud Scheduler: 0 17 * * 5",
            "tool": "python_script",
            "estimated_daily_value_minutes": 5,
            "implementation": "Cloud Run Job + Cloud Pub/Sub → email/Slack notification",
        },
        {
            "name": "Eval Pipeline",
            "description": "Run Vertex AI Experiments eval harness every Sunday night",
            "trigger": "Cloud Scheduler: 0 22 * * 0",
            "tool": "python_script",
            "estimated_daily_value_minutes": 20,
            "implementation": "Cloud Run Job: evals/harness.py --all-agents",
        },
        {
            "name": "Skill Gap Auto-Update",
            "description": (
                "Weekly Gemini 2.5 Pro analysis: compare Ana's skills to latest job postings "
                "and update skill gap recommendations"
            ),
            "trigger": "Cloud Scheduler: 0 6 * * 1",
            "tool": "python_script",
            "estimated_daily_value_minutes": 30,
            "implementation": "Cloud Run Job: agents/career_agent.py --task=skill_gap_analysis --model=pro",
        },
    ]


async def _log_automation_event(
    event_type: str,
    description: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Log an automation-related event to episodic memory.

    Args:
        event_type: e.g. "task_identified", "automation_proposed", "automation_implemented".
        description: Event description.
        metadata: Optional structured metadata.

    Returns:
        Confirmation string.
    """
    EpisodicMemory().log_event(
        agent_name="automation_agent",
        event_type=event_type,
        content=description,
        metadata=metadata,
    )
    return f"Automation event '{event_type}' logged."


# Exported agent instance
automation_agent = _build_automation_agent()

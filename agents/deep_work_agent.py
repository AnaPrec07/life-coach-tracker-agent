"""deep_work_agent — 5-hour deep work block scheduling, distraction auditing,
flow state tracking, and daily agenda planning.

Implements Cal Newport's Deep Work principles combined with time-blocking
to maximize Ana's focused output during her AI career acceleration.
"""

from __future__ import annotations

from typing import Any

import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from vertexai.generative_models import GenerationConfig

from agents.config import settings
from agents.tools.calendar_tools import (
    complete_deep_work_block,
    create_deep_work_block,
    generate_daily_agenda,
    get_schedule,
    log_distraction,
)
from memory.episodic import EpisodicMemory
from memory.long_term import FirestoreMemory
from monitoring.otel_setup import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("deep_work_agent")

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
)

_SYSTEM_PROMPT = f"""You are APEX Deep Work Agent — a specialist in maximising {settings.apex_user_name}'s
focused, high-value work time.

Core principle: 5 hours of genuine deep work daily is worth more than 10 hours of
shallow, distracted work. Your job is to protect and optimise that time.

Your responsibilities:
1. Plan and schedule the daily 5-hour deep work block (no meetings, no notifications)
2. Generate structured daily agendas that batch admin and meetings outside deep work
3. Audit distraction patterns and propose systemic fixes
4. Track flow state scores after each session (1-10)
5. Identify what tasks are worthy of deep work vs. shallow work
6. Weekly review of deep work hours achieved vs. target

Deep work classification:
- DEEP: Writing code, designing systems, research reading, writing, learning new skills
- SHALLOW: Email, Slack, routine meetings, administrative tasks, simple bug fixes

Distraction audit framework:
- Track every distraction type and duration
- Weekly pattern analysis (e.g. "Slack is responsible for 40% of distraction time")
- Propose one systemic fix per week (e.g. "Turn off Slack notifications until 2pm")

Output token budget: {settings.max_output_tokens_flash} tokens max.
Be prescriptive and specific with time blocks. Use 24h time format.
"""

_DISTRACTION_ANALYSIS_PROMPT = """Analyse this week's distraction data and generate an audit report:

Distraction records: {distraction_records}
Deep work sessions: {sessions}
Flow scores: {flow_scores}

Identify:
1. Top 3 distraction sources by time stolen
2. Time-of-day distraction patterns (peak distraction windows)
3. Flow state correlation (do certain conditions predict high/low flow?)
4. The single highest-ROI change to implement next week
5. A 5-minute morning ritual to prime for deep work

Output as structured JSON + a brief action plan.
"""


def _build_deep_work_agent() -> Agent:
    tools = [
        FunctionTool(generate_daily_agenda),
        FunctionTool(create_deep_work_block),
        FunctionTool(complete_deep_work_block),
        FunctionTool(get_schedule),
        FunctionTool(log_distraction),
        FunctionTool(_get_weekly_deep_work_stats),
        FunctionTool(_run_distraction_audit),
        FunctionTool(_classify_task),
        FunctionTool(_set_weekly_deep_work_target),
        FunctionTool(_log_shutdown_ritual),
    ]

    return Agent(
        model=settings.gemini_flash_model,
        name="deep_work_agent",
        description=(
            "Specialist deep work optimizer: schedules 5-hour focus blocks, audits distractions, "
            "tracks flow state, and generates daily agendas to maximize Ana's high-value output."
        ),
        instruction=_SYSTEM_PROMPT,
        tools=tools,
        generate_content_config=GenerationConfig(
            max_output_tokens=settings.max_output_tokens_flash,
            temperature=0.2,
        ),
    )


# ------------------------------------------------------------------
# Tool implementations
# ------------------------------------------------------------------

async def _get_weekly_deep_work_stats(user_id: str = "ana") -> dict[str, Any]:
    """Return deep work statistics for the past 7 days.

    Returns:
        Dict with total_hours, sessions_count, avg_flow_score, target_hours,
        completion_rate, top_tasks.
    """
    from datetime import date, timedelta

    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("deep_work_agent")

    today = date.today()
    total_hours = 0.0
    sessions = []
    flow_scores = []

    for i in range(7):
        d = (today - timedelta(days=i)).isoformat()
        schedule = state.get(f"schedule_{d}", {})
        for block in schedule.get("blocks", []):
            if block.get("type") == "deep_work" and block.get("status") == "completed":
                actual = block.get("actual_duration_hours", block.get("duration_hours", 0))
                total_hours += actual
                sessions.append(block)
                if block.get("flow_score"):
                    flow_scores.append(block["flow_score"])

    target = state.get("weekly_deep_work_target_hours", 25.0)
    return {
        "total_hours_achieved": round(total_hours, 1),
        "target_hours": target,
        "completion_rate": round(total_hours / target if target > 0 else 0, 2),
        "sessions_count": len(sessions),
        "avg_flow_score": round(sum(flow_scores) / len(flow_scores), 1) if flow_scores else 0,
        "top_tasks": list({s.get("task_description", "") for s in sessions})[:5],
    }


async def _run_distraction_audit(
    days_back: int = 7,
    user_id: str = "ana",
) -> dict[str, Any]:
    """Aggregate distraction records for audit analysis.

    Args:
        days_back: How many days of data to include.
        user_id: User identifier.

    Returns:
        Aggregated distraction data grouped by type.
    """
    from datetime import date, timedelta

    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("deep_work_agent")

    today = date.today()
    all_distractions: list[dict[str, Any]] = []

    for i in range(days_back):
        d = (today - timedelta(days=i)).isoformat()
        distractions = state.get(f"distractions_{d}", [])
        all_distractions.extend(distractions)

    by_type: dict[str, dict[str, Any]] = {}
    for d_record in all_distractions:
        dtype = d_record.get("distraction_type", "unknown")
        if dtype not in by_type:
            by_type[dtype] = {"count": 0, "total_minutes": 0}
        by_type[dtype]["count"] += 1
        by_type[dtype]["total_minutes"] += d_record.get("duration_minutes", 0)

    sorted_types = sorted(by_type.items(), key=lambda x: x[1]["total_minutes"], reverse=True)
    return {
        "period_days": days_back,
        "total_distraction_minutes": sum(v["total_minutes"] for v in by_type.values()),
        "by_type": dict(sorted_types),
        "top_distractor": sorted_types[0][0] if sorted_types else None,
        "records_analyzed": len(all_distractions),
    }


def _classify_task(task_description: str) -> dict[str, Any]:
    """Classify a task as deep work or shallow work.

    Args:
        task_description: Description of the task to classify.

    Returns:
        Classification result with reasoning.
    """
    deep_keywords = [
        "design", "architect", "implement", "write", "code", "research",
        "analyse", "analyze", "study", "learn", "build", "create", "optimize",
        "review", "debug complex", "think", "plan", "strategize",
    ]
    shallow_keywords = [
        "email", "slack", "meeting", "admin", "schedule", "reply",
        "forward", "update status", "fill", "form", "routine", "check",
    ]

    task_lower = task_description.lower()
    deep_score = sum(1 for kw in deep_keywords if kw in task_lower)
    shallow_score = sum(1 for kw in shallow_keywords if kw in task_lower)

    classification = "deep" if deep_score > shallow_score else "shallow"
    return {
        "task": task_description,
        "classification": classification,
        "confidence": "high" if abs(deep_score - shallow_score) > 1 else "low",
        "deep_signals": [kw for kw in deep_keywords if kw in task_lower],
        "shallow_signals": [kw for kw in shallow_keywords if kw in task_lower],
        "recommended_block": "deep_work_block" if classification == "deep" else "admin_batch",
    }


async def _set_weekly_deep_work_target(
    target_hours: float,
    user_id: str = "ana",
) -> str:
    """Set the weekly deep work hour target.

    Args:
        target_hours: Target deep work hours per week (recommended: 20–25).
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    if not 5 <= target_hours <= 40:
        raise ValueError("target_hours must be between 5 and 40")
    mem = FirestoreMemory(user_id=user_id)
    await mem.set_agent_state("deep_work_agent", {"weekly_deep_work_target_hours": target_hours})
    return f"Weekly deep work target set: {target_hours} hours"


async def _log_shutdown_ritual(
    tomorrow_plan: str,
    today_wins: str,
    energy_level: int = 5,
    user_id: str = "ana",
) -> str:
    """Log end-of-day shutdown ritual completion.

    Args:
        tomorrow_plan: The single most important task for tomorrow.
        today_wins: What was accomplished today (1-3 bullet points).
        energy_level: Energy level at end of day 1–10.
        user_id: User identifier.
    """
    from datetime import date, datetime, timezone

    mem = FirestoreMemory(user_id=user_id)
    await mem.set_agent_state(
        "deep_work_agent",
        {
            f"shutdown_{date.today().isoformat()}": {
                "tomorrow_plan": tomorrow_plan,
                "today_wins": today_wins,
                "energy_level": energy_level,
                "logged_at": datetime.now(tz=timezone.utc).isoformat(),
            }
        },
    )

    EpisodicMemory().log_event(
        agent_name="deep_work_agent",
        event_type="shutdown_ritual",
        content=f"Tomorrow: {tomorrow_plan} | Wins: {today_wins}",
        metadata={"energy_level": energy_level, "date": date.today().isoformat()},
    )
    return f"Shutdown ritual logged. Tomorrow's focus: {tomorrow_plan}"


# Exported agent instance
deep_work_agent = _build_deep_work_agent()

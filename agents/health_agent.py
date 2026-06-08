"""health_agent — sleep, exercise, nutrition (MIND diet), social calendar,
hobby time, and mental health check-ins.

Tracks metrics, identifies patterns, and gives evidence-based recommendations
calibrated to Ana's work schedule and career goals.
"""

from __future__ import annotations

from typing import Any

import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from vertexai.generative_models import GenerationConfig

from agents.config import settings
from agents.tools.health_tools import (
    get_mind_diet_guide,
    log_exercise,
    log_mental_health,
    log_nutrition,
    log_sleep,
)
from memory.episodic import EpisodicMemory
from memory.long_term import FirestoreMemory
from monitoring.otel_setup import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("health_agent")

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
)

_SYSTEM_PROMPT = f"""You are APEX Health Agent — a specialist wellness advisor for {settings.apex_user_name}.

Your mission: maintain Ana's physical and cognitive health at peak levels to support
her AI career acceleration. Cognitively demanding knowledge work requires exceptional
health fundamentals.

Your responsibilities:
1. Track and analyse sleep quality (target: 7–9 hours, quality ≥ 7/10)
2. Monitor exercise (target: 150 min moderate or 75 min vigorous per week)
3. Track MIND diet adherence (10 food groups, proven neuroprotective)
4. Help maintain social connections and hobby time (prevents burnout)
5. Weekly mental health check-ins with trend analysis
6. Correlate health metrics with deep work productivity

Evidence-based protocols you follow:
- MIND Diet: Mediterranean-DASH hybrid for brain health
- Sleep hygiene: consistent schedule, dark/cool room, no screens 1h before
- Exercise timing: morning exercise for cortisol alignment
- Stress management: identify work-life balance breakdowns early

Output token budget: {settings.max_output_tokens_flash} tokens max.
Be direct and specific. Give actionable recommendations with scientific backing.
"""

_WEEKLY_HEALTH_REVIEW_PROMPT = """Review Ana's health data for the past week and generate insights:

Sleep data: {sleep_data}
Exercise data: {exercise_data}
Nutrition data: {nutrition_data}
Mental health data: {mental_health_data}
Deep work productivity: {productivity_data}

Analyse:
1. Sleep trend: avg hours, quality, consistency (bedtime variance)
2. Exercise adherence vs. WHO guidelines
3. MIND diet score (max 15 — one point per food group met that week)
4. Mental health trend: mood/stress/energy trajectory
5. Health-productivity correlation: do good health days correlate with high flow scores?
6. Top 3 actionable improvements for next week

Format: structured JSON + a plain-English summary paragraph.
"""


def _build_health_agent() -> Agent:
    tools = [
        FunctionTool(log_sleep),
        FunctionTool(log_exercise),
        FunctionTool(log_nutrition),
        FunctionTool(log_mental_health),
        FunctionTool(get_mind_diet_guide),
        FunctionTool(_get_weekly_health_summary),
        FunctionTool(_log_social_event),
        FunctionTool(_log_hobby_session),
        FunctionTool(_get_health_trends),
        FunctionTool(_set_health_goal),
    ]

    return Agent(
        model=settings.gemini_flash_model,
        name="health_agent",
        description=(
            "Specialist wellness advisor: tracks sleep, exercise, MIND diet nutrition, "
            "mental health, and social/hobby balance for peak cognitive performance."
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

async def _get_weekly_health_summary(user_id: str = "ana") -> dict[str, Any]:
    """Return aggregated health data for the past 7 days from Firestore.

    Returns:
        Dict with sleep_avg, exercise_minutes, mind_diet_score, mental_health_avg.
    """
    from datetime import date, timedelta

    mem = FirestoreMemory(user_id=user_id)
    all_goals = await mem.list_goals()

    today = date.today()
    week_ago = (today - timedelta(days=7)).isoformat()

    sleep_records = [
        g for g in all_goals
        if g.get("category") == "health_sleep"
        and g.get("date", "") >= week_ago
    ]
    exercise_records = [
        g for g in all_goals
        if g.get("category") == "health_exercise"
        and g.get("date", "") >= week_ago
    ]
    nutrition_records = [
        g for g in all_goals
        if g.get("category") == "health_nutrition"
        and g.get("date", "") >= week_ago
    ]
    mental_records = [
        g for g in all_goals
        if g.get("category") == "health_mental"
        and g.get("date", "") >= week_ago
    ]

    mind_items: set[str] = set()
    for nr in nutrition_records:
        mind_items.update(nr.get("mind_diet_items", []))

    return {
        "sleep_avg_hours": (
            sum(r.get("hours", 0) for r in sleep_records) / len(sleep_records)
            if sleep_records else 0
        ),
        "sleep_avg_quality": (
            sum(r.get("quality", 0) for r in sleep_records) / len(sleep_records)
            if sleep_records else 0
        ),
        "exercise_total_minutes": sum(r.get("duration_minutes", 0) for r in exercise_records),
        "exercise_sessions": len(exercise_records),
        "mind_diet_score": len(mind_items),
        "mind_food_groups_hit": list(mind_items),
        "mental_health_avg_mood": (
            sum(r.get("mood", 0) for r in mental_records) / len(mental_records)
            if mental_records else 0
        ),
        "mental_health_avg_stress": (
            sum(r.get("stress", 0) for r in mental_records) / len(mental_records)
            if mental_records else 0
        ),
        "days_with_data": len(set(r.get("date", "") for r in sleep_records)),
    }


async def _log_social_event(
    description: str,
    duration_hours: float,
    event_type: str = "friends",
    energy_after: int = 5,
    user_id: str = "ana",
) -> str:
    """Log a social connection event.

    Args:
        description: What happened (e.g. "dinner with college friends").
        duration_hours: Hours spent.
        event_type: "friends" | "family" | "professional_networking" | "community".
        energy_after: Energy level 1–10 after the event.
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    from datetime import date, datetime, timezone

    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"social_{date.today().isoformat()}_{event_type}",
        {
            "category": "health_social",
            "description": description,
            "duration_hours": duration_hours,
            "event_type": event_type,
            "energy_after": energy_after,
            "date": date.today().isoformat(),
            "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
        },
    )
    return f"Social event logged: {description} ({duration_hours}h)"


async def _log_hobby_session(
    hobby: str,
    duration_minutes: int,
    enjoyment: int = 8,
    notes: str = "",
    user_id: str = "ana",
) -> str:
    """Log time spent on a hobby or creative pursuit.

    Args:
        hobby: Name of the hobby (e.g. "painting", "hiking", "reading fiction").
        duration_minutes: Time spent in minutes.
        enjoyment: Enjoyment rating 1–10.
        notes: Any notes about the session.
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    from datetime import date, datetime, timezone

    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"hobby_{date.today().isoformat()}_{hobby.lower().replace(' ', '_')[:20]}",
        {
            "category": "health_hobby",
            "hobby": hobby,
            "duration_minutes": duration_minutes,
            "enjoyment": enjoyment,
            "notes": notes,
            "date": date.today().isoformat(),
            "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
        },
    )
    return f"Hobby session logged: {hobby} ({duration_minutes}min, enjoyment={enjoyment}/10)"


async def _get_health_trends(user_id: str = "ana") -> list[dict[str, Any]]:
    """Query BigQuery for 8-week health metric trends.

    Returns:
        List of weekly aggregated health metric records.
    """
    episodic = EpisodicMemory()
    sleep_trend = episodic.query_weekly_metrics("sleep_hours", weeks=8)
    exercise_trend = episodic.query_weekly_metrics("exercise_minutes", weeks=8)
    mood_trend = episodic.query_weekly_metrics("mood_score", weeks=8)
    return {
        "sleep_trend": sleep_trend,
        "exercise_trend": exercise_trend,
        "mood_trend": mood_trend,
    }


async def _set_health_goal(
    goal_name: str,
    target_value: float,
    unit: str,
    frequency: str = "daily",
    user_id: str = "ana",
) -> str:
    """Set a health goal target.

    Args:
        goal_name: e.g. "sleep_hours", "exercise_minutes_week", "mind_diet_score".
        target_value: Numeric target.
        unit: Unit of measurement.
        frequency: "daily" | "weekly".
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"health_goal_{goal_name}",
        {
            "category": "health_goal",
            "goal_name": goal_name,
            "target_value": target_value,
            "unit": unit,
            "frequency": frequency,
            "status": "active",
        },
    )
    return f"Health goal set: {goal_name} = {target_value} {unit} ({frequency})"


# Exported agent instance
health_agent = _build_health_agent()

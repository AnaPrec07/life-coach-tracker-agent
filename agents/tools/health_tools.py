"""Health tracking tools for health_agent.

Tracks sleep, exercise, nutrition, and mental health metrics.
Reads/writes to Firestore via the long-term memory layer.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

import structlog

from memory.long_term import FirestoreMemory

log = structlog.get_logger(__name__)

_MIND_DIET_FOODS = {
    "green_leafy_vegetables": {"target_servings_week": 6, "examples": ["spinach", "kale", "arugula"]},
    "other_vegetables": {"target_servings_week": 7, "examples": ["broccoli", "carrots", "peppers"]},
    "nuts": {"target_servings_week": 5, "examples": ["walnuts", "almonds", "pecans"]},
    "berries": {"target_servings_week": 2, "examples": ["blueberries", "strawberries", "blackberries"]},
    "beans": {"target_servings_week": 4, "examples": ["lentils", "chickpeas", "black beans"]},
    "whole_grains": {"target_servings_day": 3, "examples": ["oatmeal", "brown rice", "quinoa"]},
    "fish": {"target_servings_week": 1, "examples": ["salmon", "mackerel", "sardines"]},
    "poultry": {"target_servings_week": 2, "examples": ["chicken", "turkey"]},
    "olive_oil": {"target_note": "Use as primary cooking oil"},
    "wine": {"target_note": "Optional — max 1 glass/day if desired"},
}


async def log_sleep(
    hours: float,
    quality: int,
    bedtime: str = "",
    wake_time: str = "",
    notes: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Record a sleep entry.

    Args:
        hours: Total hours of sleep.
        quality: Subjective quality 1-10.
        bedtime: ISO time string e.g. "23:00".
        wake_time: ISO time string e.g. "07:00".
        notes: Any notes (dreams, interruptions, etc).
        user_id: User identifier.

    Returns:
        Saved sleep record.
    """
    if not 0 < hours < 24:
        raise ValueError("Sleep hours must be between 0 and 24.")
    if not 1 <= quality <= 10:
        raise ValueError("Quality must be 1–10.")

    record = {
        "type": "sleep",
        "hours": hours,
        "quality": quality,
        "bedtime": bedtime,
        "wake_time": wake_time,
        "notes": notes,
        "date": date.today().isoformat(),
        "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"sleep_{date.today().isoformat()}",
        {"category": "health_sleep", **record},
    )
    log.info("health.sleep_logged", hours=hours, quality=quality)
    return record


async def log_exercise(
    activity: str,
    duration_minutes: int,
    intensity: str = "moderate",
    notes: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Record an exercise session.

    Args:
        activity: Type of exercise (e.g. "running", "yoga", "weight training").
        duration_minutes: Duration in minutes.
        intensity: "low" | "moderate" | "high".
        notes: Any additional notes.
        user_id: User identifier.
    """
    valid_intensities = {"low", "moderate", "high"}
    if intensity not in valid_intensities:
        raise ValueError(f"intensity must be one of {valid_intensities}")

    record = {
        "type": "exercise",
        "activity": activity,
        "duration_minutes": duration_minutes,
        "intensity": intensity,
        "notes": notes,
        "date": date.today().isoformat(),
        "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"exercise_{date.today().isoformat()}_{activity.lower().replace(' ', '_')}",
        {"category": "health_exercise", **record},
    )
    return record


async def log_nutrition(
    meal: str,
    foods: list[str],
    mind_diet_items: list[str] | None = None,
    notes: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Record a meal and MIND diet adherence.

    Args:
        meal: "breakfast" | "lunch" | "dinner" | "snack".
        foods: List of foods consumed.
        mind_diet_items: MIND diet category keys consumed (e.g. ["berries", "nuts"]).
        notes: Any notes.
    """
    mind_items = mind_diet_items or []
    unknown = [i for i in mind_items if i not in _MIND_DIET_FOODS]
    if unknown:
        valid = list(_MIND_DIET_FOODS.keys())
        raise ValueError(f"Unknown MIND diet items: {unknown}. Valid: {valid}")

    record = {
        "type": "nutrition",
        "meal": meal,
        "foods": foods,
        "mind_diet_items": mind_items,
        "mind_score_contribution": len(mind_items),
        "notes": notes,
        "date": date.today().isoformat(),
        "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"nutrition_{date.today().isoformat()}_{meal}",
        {"category": "health_nutrition", **record},
    )
    return record


async def log_mental_health(
    mood: int,
    stress: int,
    energy: int,
    notes: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Record a mental health check-in.

    Args:
        mood: 1–10 (10 = excellent).
        stress: 1–10 (10 = extreme stress — note: higher is worse).
        energy: 1–10.
        notes: Reflection or context.
    """
    for name, val in [("mood", mood), ("stress", stress), ("energy", energy)]:
        if not 1 <= val <= 10:
            raise ValueError(f"{name} must be 1–10, got {val}")

    record = {
        "type": "mental_health",
        "mood": mood,
        "stress": stress,
        "energy": energy,
        "wellbeing_score": round((mood + (11 - stress) + energy) / 3, 2),
        "notes": notes,
        "date": date.today().isoformat(),
        "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    mem = FirestoreMemory(user_id=user_id)
    await mem.upsert_goal(
        f"mental_health_{date.today().isoformat()}",
        {"category": "health_mental", **record},
    )
    return record


def get_mind_diet_guide() -> dict[str, Any]:
    """Return the MIND diet food guide with weekly targets."""
    return _MIND_DIET_FOODS

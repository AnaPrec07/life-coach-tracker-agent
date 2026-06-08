"""Calendar and scheduling tools for deep_work_agent.

Reads/writes schedules in Firestore. In production, connect to Google Calendar
via the Google Calendar API; this module provides the agent-facing interface.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any

import structlog
from zoneinfo import ZoneInfo

from agents.config import settings
from memory.long_term import FirestoreMemory

log = structlog.get_logger(__name__)

_TZ = ZoneInfo(settings.apex_user_timezone)
_DEEP_WORK_BLOCK_HOURS = 5  # target daily deep work hours


def _parse_time(t: str) -> time:
    """Parse 'HH:MM' → time."""
    h, m = t.split(":")
    return time(int(h), int(m))


async def get_schedule(
    target_date: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Return the scheduled blocks for a given date.

    Args:
        target_date: ISO date string YYYY-MM-DD (default: today).
        user_id: User identifier.
    """
    d = target_date or date.today().isoformat()
    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("deep_work_agent")
    schedule_key = f"schedule_{d}"
    return state.get(schedule_key, {"date": d, "blocks": []})


async def create_deep_work_block(
    start_time: str,
    duration_hours: float,
    task_description: str,
    target_date: str = "",
    distraction_mode: str = "off",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Schedule a deep work block.

    Args:
        start_time: "HH:MM" in user's local timezone.
        duration_hours: Length of the block (0.5–5.0).
        task_description: What will be worked on.
        target_date: ISO date YYYY-MM-DD (default: today).
        distraction_mode: "off" | "minimal" | "standard".
        user_id: User identifier.

    Returns:
        The created block.
    """
    if not 0.5 <= duration_hours <= 5.0:
        raise ValueError("duration_hours must be between 0.5 and 5.0")

    d = target_date or date.today().isoformat()
    start = datetime.combine(date.fromisoformat(d), _parse_time(start_time), tzinfo=_TZ)
    end = start + timedelta(hours=duration_hours)

    block = {
        "type": "deep_work",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "duration_hours": duration_hours,
        "task_description": task_description,
        "distraction_mode": distraction_mode,
        "status": "scheduled",
        "flow_score": None,
    }

    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("deep_work_agent")
    schedule_key = f"schedule_{d}"
    schedule = state.get(schedule_key, {"date": d, "blocks": []})
    schedule["blocks"].append(block)
    await mem.set_agent_state("deep_work_agent", {schedule_key: schedule})

    log.info("calendar.deep_work_created", date=d, start=start_time, hours=duration_hours)
    return block


async def complete_deep_work_block(
    target_date: str,
    block_index: int,
    flow_score: int,
    actual_duration_hours: float,
    notes: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Mark a deep work block as completed and record flow state.

    Args:
        target_date: ISO date YYYY-MM-DD.
        block_index: Index of the block in the day's schedule.
        flow_score: Flow state rating 1–10 (10 = deep focus achieved).
        actual_duration_hours: Actual time spent.
        notes: Session notes.
    """
    if not 1 <= flow_score <= 10:
        raise ValueError("flow_score must be 1–10")

    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("deep_work_agent")
    schedule_key = f"schedule_{target_date}"
    schedule = state.get(schedule_key, {"date": target_date, "blocks": []})

    if block_index >= len(schedule["blocks"]):
        raise IndexError(f"Block index {block_index} out of range")

    schedule["blocks"][block_index].update(
        {
            "status": "completed",
            "flow_score": flow_score,
            "actual_duration_hours": actual_duration_hours,
            "notes": notes,
        }
    )
    await mem.set_agent_state("deep_work_agent", {schedule_key: schedule})
    return schedule["blocks"][block_index]


async def generate_daily_agenda(
    target_date: str = "",
    preferences: dict[str, Any] | None = None,
    user_id: str = "ana",
) -> dict[str, Any]:
    """Generate an optimized daily agenda with a 5-hour deep work block.

    Respects preferences for work start time, meeting windows, and breaks.
    Returns a structured agenda that can be presented to the user.
    """
    d = target_date or date.today().isoformat()
    prefs = preferences or {}
    work_start = prefs.get("work_start_hour", 8)
    deep_work_start = prefs.get("deep_work_start_hour", 9)

    agenda = {
        "date": d,
        "timezone": settings.apex_user_timezone,
        "blocks": [
            {
                "time": f"{work_start:02d}:00 – {deep_work_start:02d}:00",
                "type": "morning_routine",
                "description": "Morning routine: exercise, breakfast (MIND diet), review daily goals",
                "duration_hours": deep_work_start - work_start,
            },
            {
                "time": f"{deep_work_start:02d}:00 – {deep_work_start + 5:02d}:00",
                "type": "deep_work",
                "description": "⚡ DEEP WORK BLOCK — phone off, notifications silenced",
                "duration_hours": 5.0,
                "recommended": True,
            },
            {
                "time": f"{deep_work_start + 5:02d}:00 – {deep_work_start + 5:02d}:30",
                "type": "break",
                "description": "Lunch break & walk",
                "duration_hours": 0.5,
            },
            {
                "time": f"{deep_work_start + 5:02d}:30 – {deep_work_start + 7:02d}:30",
                "type": "meetings_admin",
                "description": "Meetings, email, Slack — all async comms batched here",
                "duration_hours": 2.0,
            },
            {
                "time": f"{deep_work_start + 7:02d}:30 – {deep_work_start + 8:02d}:00",
                "type": "learning",
                "description": "Reading: arXiv digest, course material, or book chapter",
                "duration_hours": 0.5,
            },
            {
                "time": f"{deep_work_start + 8:02d}:00",
                "type": "shutdown",
                "description": "Shutdown ritual: tomorrow's plan, reflection log",
                "duration_hours": 0.25,
            },
        ],
        "deep_work_hours_target": _DEEP_WORK_BLOCK_HOURS,
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    mem = FirestoreMemory(user_id=user_id)
    await mem.set_agent_state("deep_work_agent", {f"agenda_{d}": agenda})
    return agenda


async def log_distraction(
    distraction_type: str,
    duration_minutes: int,
    context: str = "",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Record a distraction event during a deep work session.

    Args:
        distraction_type: e.g. "social_media", "slack", "email", "phone_call", "noise".
        duration_minutes: How long the distraction lasted.
        context: What triggered it.
    """
    record = {
        "type": "distraction",
        "distraction_type": distraction_type,
        "duration_minutes": duration_minutes,
        "context": context,
        "date": date.today().isoformat(),
        "time": datetime.now(tz=_TZ).strftime("%H:%M"),
    }

    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("deep_work_agent")
    key = f"distractions_{date.today().isoformat()}"
    distractions = state.get(key, [])
    distractions.append(record)
    await mem.set_agent_state("deep_work_agent", {key: distractions})
    return record

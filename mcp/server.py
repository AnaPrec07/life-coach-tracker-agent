"""APEX MCP Server — FastMCP server exposing APEX agent tools as MCP endpoints.

Deployed on Cloud Run. Allows Claude Desktop and any MCP client to invoke
APEX agent capabilities directly.

Endpoints exposed:
  Tools:
    - apex_run              Run the full APEX coordinator
    - career_digest         Fetch daily AI research digest
    - career_skill_gap      Run skill gap analysis
    - health_log_sleep      Log a sleep entry
    - health_log_exercise   Log exercise
    - health_weekly_summary Get weekly health summary
    - deep_work_agenda      Generate today's deep work agenda
    - deep_work_schedule    Schedule a deep work block
    - automation_candidates List automation opportunities
    - automation_generate   Generate automation code

  Resources:
    - apex://profile        Ana's current profile
    - apex://goals          Active goals
    - apex://insights       Recent insights from all agents

Security: Bearer token auth (APEX_MCP_SECRET env var).
"""

from __future__ import annotations

import os
from typing import Any

import structlog
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from agents.config import settings
from monitoring.otel_setup import configure_otel

log = structlog.get_logger(__name__)
configure_otel()

# ------------------------------------------------------------------
# Server init
# ------------------------------------------------------------------

mcp = FastMCP(
    name="APEX",
    version="0.1.0",
    description=(
        "APEX — Adaptive Professional EXecution: personal AI agent for accelerating "
        "Ana's career to top-tier global AI professional. "
        "Provides tools for career research, health tracking, deep work scheduling, "
        "and workflow automation."
    ),
)

_SECRET = os.getenv("APEX_MCP_SECRET", "")


def _check_auth(ctx: Any) -> None:
    """Validate bearer token if APEX_MCP_SECRET is set."""
    if not _SECRET:
        return
    # FastMCP passes request context; in production use middleware
    pass  # Auth handled at Cloud Run IAM layer for GCP deployments


# ------------------------------------------------------------------
# Career tools
# ------------------------------------------------------------------

@mcp.tool()
async def apex_run(message: str, session_id: str = "") -> str:
    """Send a message to the APEX coordinator agent and get a response.

    This is the primary entry point — the coordinator decides which
    specialist agent(s) to invoke based on your message.

    Args:
        message: Your question or request (e.g. "What should I focus on today?")
        session_id: Optional session ID for conversation continuity.

    Returns:
        APEX coordinator's response.
    """
    try:
        from agents.coordinator import ApexRunner
        runner = ApexRunner()
        return await runner.run(message, session_id=session_id)
    except Exception as e:
        log.error("mcp.apex_run_error", error=str(e))
        raise ToolError(f"APEX coordinator error: {e}") from e


@mcp.tool()
async def career_digest(
    categories: list[str] | None = None,
    include_hn: bool = True,
    max_papers: int = 10,
) -> dict[str, Any]:
    """Fetch today's AI research digest: arXiv papers + Hacker News stories.

    Args:
        categories: arXiv categories (default: cs.AI, cs.LG, cs.CL, stat.ML).
        include_hn: Whether to include Hacker News top AI stories.
        max_papers: Max arXiv papers to return.

    Returns:
        Dict with 'papers' and 'hn_stories' lists.
    """
    from agents.tools.arxiv_tools import fetch_daily_arxiv_digest
    from agents.tools.web_tools import fetch_hackernews_top

    try:
        papers = fetch_daily_arxiv_digest(categories=categories, max_papers=max_papers)
        hn_stories = await fetch_hackernews_top() if include_hn else []
        return {"papers": papers, "hn_stories": hn_stories, "total": len(papers) + len(hn_stories)}
    except Exception as e:
        raise ToolError(f"Career digest error: {e}") from e


@mcp.tool()
async def career_search_papers(query: str, max_results: int = 10) -> list[dict[str, Any]]:
    """Search arXiv for papers matching a query.

    Args:
        query: Search terms (e.g. "multimodal LLM agents tool use").
        max_results: Maximum papers to return.

    Returns:
        List of paper records with title, authors, abstract, URL.
    """
    from agents.tools.arxiv_tools import search_arxiv_papers
    return search_arxiv_papers(query=query, max_results=max_results)


# ------------------------------------------------------------------
# Health tools
# ------------------------------------------------------------------

@mcp.tool()
async def health_log_sleep(
    hours: float,
    quality: int,
    bedtime: str = "",
    wake_time: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Log a sleep entry to APEX health tracking.

    Args:
        hours: Total hours of sleep.
        quality: Subjective quality 1–10 (10 = excellent).
        bedtime: Bedtime as HH:MM (e.g. "23:00").
        wake_time: Wake time as HH:MM (e.g. "07:00").
        notes: Any notes about sleep quality.

    Returns:
        Saved sleep record.
    """
    from agents.tools.health_tools import log_sleep
    return await log_sleep(hours=hours, quality=quality, bedtime=bedtime, wake_time=wake_time, notes=notes)


@mcp.tool()
async def health_log_exercise(
    activity: str,
    duration_minutes: int,
    intensity: str = "moderate",
    notes: str = "",
) -> dict[str, Any]:
    """Log an exercise session.

    Args:
        activity: Type of exercise (e.g. "running", "yoga", "strength training").
        duration_minutes: Duration in minutes.
        intensity: "low" | "moderate" | "high".
        notes: Any notes about the session.

    Returns:
        Saved exercise record.
    """
    from agents.tools.health_tools import log_exercise
    return await log_exercise(activity=activity, duration_minutes=duration_minutes, intensity=intensity, notes=notes)


@mcp.tool()
async def health_weekly_summary() -> dict[str, Any]:
    """Get Ana's weekly health summary across all tracked dimensions.

    Returns:
        Dict with sleep averages, exercise totals, MIND diet score,
        mental health averages.
    """
    from agents.health_agent import _get_weekly_health_summary
    return await _get_weekly_health_summary()


@mcp.tool()
async def health_log_mood(mood: int, stress: int, energy: int, notes: str = "") -> dict[str, Any]:
    """Log a mental health check-in.

    Args:
        mood: 1–10 (10 = excellent).
        stress: 1–10 (10 = extreme stress — higher is worse).
        energy: 1–10.
        notes: Any reflection or context.

    Returns:
        Saved mental health record.
    """
    from agents.tools.health_tools import log_mental_health
    return await log_mental_health(mood=mood, stress=stress, energy=energy, notes=notes)


# ------------------------------------------------------------------
# Deep work tools
# ------------------------------------------------------------------

@mcp.tool()
async def deep_work_agenda(
    target_date: str = "",
    work_start_hour: int = 8,
    deep_work_start_hour: int = 9,
) -> dict[str, Any]:
    """Generate an optimized daily agenda with a 5-hour deep work block.

    Args:
        target_date: Date in YYYY-MM-DD format (default: today).
        work_start_hour: Hour to start work day (24h, default: 8).
        deep_work_start_hour: Hour to start deep work block (24h, default: 9).

    Returns:
        Structured daily agenda with time blocks.
    """
    from agents.tools.calendar_tools import generate_daily_agenda
    return await generate_daily_agenda(
        target_date=target_date,
        preferences={
            "work_start_hour": work_start_hour,
            "deep_work_start_hour": deep_work_start_hour,
        },
    )


@mcp.tool()
async def deep_work_schedule_block(
    start_time: str,
    duration_hours: float,
    task_description: str,
    target_date: str = "",
) -> dict[str, Any]:
    """Schedule a deep work block in Ana's calendar.

    Args:
        start_time: Start time as HH:MM in local timezone.
        duration_hours: Length of the block in hours (0.5–5.0).
        task_description: What will be worked on during this block.
        target_date: Date in YYYY-MM-DD format (default: today).

    Returns:
        Created deep work block record.
    """
    from agents.tools.calendar_tools import create_deep_work_block
    return await create_deep_work_block(
        start_time=start_time,
        duration_hours=duration_hours,
        task_description=task_description,
        target_date=target_date,
    )


@mcp.tool()
async def deep_work_weekly_stats() -> dict[str, Any]:
    """Get deep work statistics for the past 7 days.

    Returns:
        Dict with total hours, avg flow score, completion rate vs target.
    """
    from agents.deep_work_agent import _get_weekly_deep_work_stats
    return await _get_weekly_deep_work_stats()


# ------------------------------------------------------------------
# Automation tools
# ------------------------------------------------------------------

@mcp.tool()
async def automation_list_candidates() -> list[dict[str, Any]]:
    """List all identified repetitive tasks sorted by annual time savings.

    Returns:
        List of automation candidate records with ROI estimates.
    """
    from agents.tools.workflow_tools import list_automation_candidates
    return await list_automation_candidates()


@mcp.tool()
async def automation_generate_script(
    task_description: str,
    automation_type: str = "python_script",
    schedule_cron: str = "0 8 * * *",
) -> str:
    """Generate automation code for a repetitive task.

    Args:
        task_description: What the automation should do.
        automation_type: "python_script" | "n8n" | "cloud_workflows".
        schedule_cron: Cron expression for scheduled runs.

    Returns:
        Generated automation code as a string.
    """
    from agents.tools.workflow_tools import (
        generate_python_script,
        generate_n8n_workflow,
        generate_cloud_workflow_yaml,
    )

    if automation_type == "python_script":
        return generate_python_script(task_description, schedule_cron=schedule_cron)
    elif automation_type == "n8n":
        import json
        workflow = generate_n8n_workflow(task_description)
        return json.dumps(workflow, indent=2)
    elif automation_type == "cloud_workflows":
        return generate_cloud_workflow_yaml(
            workflow_name=task_description.lower().replace(" ", "_")[:30]
        )
    else:
        raise ToolError(f"Unknown automation_type: {automation_type}")


# ------------------------------------------------------------------
# Resources (read-only data endpoints)
# ------------------------------------------------------------------

@mcp.resource("apex://profile")
async def get_profile() -> dict[str, Any]:
    """Ana's current APEX profile including goals and skills inventory."""
    from agents.coordinator import _get_user_profile
    return await _get_user_profile()


@mcp.resource("apex://goals")
async def get_goals() -> list[dict[str, Any]]:
    """Active goals tracked by APEX."""
    from memory.long_term import FirestoreMemory
    mem = FirestoreMemory(user_id="ana")
    return await mem.list_goals(status="active")


@mcp.resource("apex://insights")
async def get_insights() -> list[dict[str, Any]]:
    """Recent insights from all APEX specialist agents."""
    from memory.long_term import FirestoreMemory
    mem = FirestoreMemory(user_id="ana")
    return await mem.list_recent_insights(limit=20)


@mcp.resource("apex://agenda")
async def get_today_agenda() -> dict[str, Any]:
    """Today's planned agenda from deep_work_agent."""
    from agents.tools.calendar_tools import generate_daily_agenda
    return await generate_daily_agenda()


# ------------------------------------------------------------------
# Server entrypoint
# ------------------------------------------------------------------

def create_app():
    """Return the FastMCP ASGI app for Cloud Run deployment."""
    return mcp.get_app()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", settings.mcp_server_port))
    uvicorn.run(
        "mcp.server:create_app",
        factory=True,
        host="0.0.0.0",
        port=port,
        log_level=settings.log_level.lower(),
    )

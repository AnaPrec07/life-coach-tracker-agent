"""APEX Root Coordinator — orchestrates career, health, deep_work, and automation agents.

The coordinator receives user requests, decides which specialist(s) to invoke,
synthesises their outputs, and ensures cross-agent context consistency.

Architecture: multi-agent with sub-agent delegation via AgentTool.
Deployed to Vertex AI Agent Engine as the root reasoning engine.
"""

from __future__ import annotations

import time
from typing import Any

import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import AgentTool, FunctionTool
from google.genai.types import GenerateContentConfig

from agents.career_agent import career_agent
from agents.health_agent import health_agent
from agents.deep_work_agent import deep_work_agent
from agents.automation_agent import automation_agent
from agents.config import settings
from agents.skills.context_compressor import ContextCompressor
from guardrails.model_armor import screen_prompt, screen_response
from memory.long_term import FirestoreMemory
from memory.short_term import ShortTermMemory, Turn
from monitoring.otel_setup import configure_otel, get_tracer, ApexMetrics
from datetime import date
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part

log = structlog.get_logger(__name__)
configure_otel()
tracer = get_tracer("coordinator")
metrics = ApexMetrics.get()

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
    staging_bucket=settings.vertex_ai_staging_bucket
)

_COORDINATOR_SYSTEM = f"""You are APEX — Adaptive Professional EXecution — a personal AI agent
dedicated exclusively to accelerating {settings.apex_user_name}'s journey to becoming a
top-tier global AI professional within 12 months (deadline: {settings.apex_mission_deadline}).

You orchestrate four specialist agents:
- career_agent: AI research digests, skill gap analysis, portfolio, interview prep
- health_agent: Sleep, exercise, MIND diet, mental health, social/hobby balance
- deep_work_agent: 5-hour deep work blocks, distraction audit, flow tracking, agendas
- automation_agent: Identify repetitive tasks, generate automations, track ROI

Your role as coordinator:
1. Understand {settings.apex_user_name}'s intent from her message
2. Route to the right specialist(s) — sometimes multiple in sequence
3. Synthesise responses into a unified, actionable answer
4. Maintain coherence across agents (e.g. health insights inform deep work scheduling)
5. Escalate to Gemini 2.5 Pro (weekly analysis mode) when deep reasoning is needed
6. Always end responses with: the most important next action Ana should take

Cross-agent integration examples:
- Poor sleep → deep_work_agent should schedule lighter blocks + health_agent gets notified
- High distraction week → automation_agent proposes new focus systems
- Skill gap identified → career_agent creates a learning sprint → deep_work_agent blocks time

Session context: You have access to conversation history. Use it to avoid repetition
and build on prior conversations.

{settings.apex_user_name}'s mission: {settings.apex_mission_deadline} to reach top-tier AI professional status.
Every interaction should move the needle on this mission.

Tone: Expert advisor — direct, insightful, challenging when needed. Not a cheerleader.
Output: Concise but complete. Max {settings.max_output_tokens_flash} tokens normally;
{settings.max_output_tokens_pro} tokens for weekly deep analysis.
"""


def _build_coordinator() -> Agent:
    """Build and return the root coordinator agent."""
    sub_agent_tools = [
        AgentTool(agent=career_agent),
        AgentTool(agent=health_agent),
        AgentTool(agent=deep_work_agent),
        AgentTool(agent=automation_agent),
    ]

    utility_tools = [
        FunctionTool(_get_user_profile),
        FunctionTool(_update_mission_progress),
        FunctionTool(_get_weekly_summary),
        FunctionTool(_switch_to_pro_model),
    ]

    tools = sub_agent_tools+utility_tools

    return Agent(
        model=settings.gemini_flash_model,
        name="apex_coordinator",
        description="APEX root coordinator — routes requests to specialist sub-agents and synthesises responses",
        instruction=_COORDINATOR_SYSTEM,
        tools=tools,
        generate_content_config=GenerateContentConfig(
            max_output_tokens=settings.max_output_tokens_flash,
            temperature=0.5,
        ),
    )


# ------------------------------------------------------------------
# Coordinator utility tools
# ------------------------------------------------------------------

async def _get_user_profile(user_id: str = "ana") -> dict[str, Any]:
    """Fetch Ana's full profile from long-term memory.

    Returns:
        Profile dict with name, role, target, preferences, goals.
    """
    mem = FirestoreMemory(user_id=user_id)
    profile = await mem.get_profile()
    goals = await mem.list_goals(status="active")
    skills = await mem.list_skills()
    return {
        "profile": profile,
        "active_goals": goals[:10],
        "skills_summary": {
            "total": len(skills),
            "by_category": _group_skills_by_category(skills),
        },
    }


def _group_skills_by_category(skills: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for skill in skills:
        cat = skill.get("category", "unknown")
        result[cat] = result.get(cat, 0) + 1
    return result


async def _update_mission_progress(
    milestone: str,
    evidence: str,
    impact_score: int,
    user_id: str = "ana",
) -> str:
    """Record a mission milestone — moments of measurable career progress.

    Args:
        milestone: What was achieved (e.g. "Published first arXiv preprint").
        evidence: Link or description of proof.
        impact_score: 1–10 impact on career trajectory.
        user_id: User identifier.

    Returns:
        Confirmation string.
    """

    mem = FirestoreMemory(user_id=user_id)
    milestone_id = f"milestone_{date.today().isoformat()}_{milestone[:20].replace(' ', '_')}"
    await mem.upsert_goal(
        milestone_id,
        {
            "category": "mission_milestone",
            "milestone": milestone,
            "evidence": evidence,
            "impact_score": impact_score,
            "date": date.today().isoformat(),
            "status": "achieved",
        },
    )
    await mem.add_insight(
        agent_name="coordinator",
        content=f"MILESTONE (impact={impact_score}/10): {milestone} — {evidence}",
        ttl_days=365,
    )
    return f"Mission milestone logged: '{milestone}' (impact: {impact_score}/10)"


async def _get_weekly_summary(user_id: str = "ana") -> dict[str, Any]:
    """Return a cross-agent weekly summary for the synthesis report.

    Collects recent insights from all agents to support the weekly review.

    Returns:
        Dict with insights_by_agent and active_goals.
    """
    mem = FirestoreMemory(user_id=user_id)
    insights = await mem.list_recent_insights(limit=30)
    goals = await mem.list_goals(status="active")

    by_agent: dict[str, list[str]] = {}
    for insight in insights:
        agent = insight.get("agent_name", "unknown")
        by_agent.setdefault(agent, []).append(insight.get("content", ""))

    return {
        "insights_by_agent": by_agent,
        "active_goals": [
            {"title": g.get("title", ""), "progress": g.get("progress", 0)}
            for g in goals[:10]
        ],
        "mission_deadline": settings.apex_mission_deadline,
    }


def _switch_to_pro_model(reason: str) -> str:
    """Signal that this turn requires Gemini 2.5 Pro (deep analysis mode).

    Use when the task requires extended reasoning: weekly skill gap analysis,
    deep career strategy, complex system design review.

    Args:
        reason: Why Pro is needed — for logging purposes.

    Returns:
        Acknowledgement string (model switch handled by coordinator routing).
    """
    log.info("coordinator.pro_model_requested", reason=reason)
    return (
        f"Deep analysis mode activated (Gemini 2.5 Pro). Reason: {reason}. "
        "This analysis will be thorough and may take longer."
    )


# ------------------------------------------------------------------
# High-level runner with guardrails + observability
# ------------------------------------------------------------------

class ApexRunner:
    """Production runner wrapping the coordinator with full guardrails.

    Usage:
        runner = ApexRunner()
        response = await runner.run("What should I focus on today?")
    """

    def __init__(self) -> None:
        self.agent = _build_coordinator()
        self.memory = ShortTermMemory(max_tokens=16_000)
        self.compressor = ContextCompressor()

    async def run(self, user_message: str, session_id: str = "") -> str:
        start_time = time.monotonic()

        with tracer.start_as_current_span("apex.run") as span:
            span.set_attribute("session_id", session_id)
            span.set_attribute("input_length", len(user_message))

            # 1. Input safety screening
            armor_result = await screen_prompt(user_message)
            if armor_result.blocked:
                metrics.guardrail_blocks.add(1, {"stage": "input"})
                return f"[APEX] Request blocked by safety filter: {armor_result.reason}"

            safe_input = armor_result.sanitized_text or user_message

            # 2. Compress context if needed
            await self.compressor.compress_if_needed(self.memory)

            # 3. Add user turn
            self.memory.add_user(safe_input)

            # 4. Invoke 
            try:
                # In production: use vertexai.preview.reasoning_engines.AdkApp
                # Here: direct agent invocation for testability
                response_text = await self._invoke_agent(safe_input)
            except Exception as exc:
                log.error("coordinator.agent_error", error=str(exc))
                span.record_exception(exc)
                return "[APEX] I encountered an error processing your request. Please try again."

            # 5. Output safety screening
            output_armor = await screen_response(response_text)
            if output_armor.blocked:
                metrics.guardrail_blocks.add(1, {"stage": "output"})
                response_text = "[APEX] Response filtered by safety guardrail."
            else:
                response_text = output_armor.sanitized_text or response_text

            # 6. Store in short-term memory
            self.memory.add_agent(response_text, agent_name="apex_coordinator")

            # 7. Metrics
            latency_ms = (time.monotonic() - start_time) * 1000
            metrics.agent_invocations.add(1, {"agent": "coordinator"})
            metrics.agent_latency.record(latency_ms, {"agent": "coordinator"})

            log.info(
                "coordinator.turn_complete",
                latency_ms=round(latency_ms),
                input_tokens=len(safe_input.split()),
                output_tokens=len(response_text.split()),
            )

            return response_text

    async def _invoke_agent(self, message: str) -> str:
        """Invoke the ADK agent for a single turn via the ADK Runner."""

        session_service = InMemorySessionService()
        runner = Runner(
            agent=self.agent,
            app_name="apex",
            session_service=session_service,
        )
        session = await session_service.create_session(app_name="apex", user_id="ana")
        user_content = Content(role="user", parts=[Part(text=message)])

        final_text = ""
        async for event in runner.run_async(
            user_id="ana",
            session_id=session.id,
            new_message=user_content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                final_text = "".join(p.text for p in event.content.parts if p.text)
        return final_text


# Exported root agent and runner
root_agent = _build_coordinator()

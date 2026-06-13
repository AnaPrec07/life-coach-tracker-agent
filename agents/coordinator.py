"""APEX Root Coordinator — orchestrates career, health, deep_work, and automation agents.

The coordinator receives user requests, decides which specialist(s) to invoke,
synthesises their outputs, and ensures cross-agent context consistency.

Architecture: multi-agent with sub-agent delegation via AgentTool.
Deployed to Vertex AI Agent Engine as the root reasoning engine.
"""

from __future__ import annotations

import time
from typing import Any
from typing import Any, List
from google.adk.agents.llm_agent import ToolUnion
import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import AgentTool
from google.genai.types import GenerateContentConfig

from agents.career_agent import learning_agent
from agents.config import settings
from guardrails.model_armor import screen_prompt, screen_response
from datetime import date
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai.types import Content, Part
from monitoring.otel_setup import configure_otel, get_tracer
from monitoring.callbacks import (
    otel_before_model,
    otel_after_model,
    otel_before_tool,
    otel_after_tool,
)


configure_otel()

log = structlog.get_logger(__name__)

tracer = get_tracer("coofdinator_agent")

# metrics = ApexMetrics.get()

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
    staging_bucket=settings.vertex_ai_staging_bucket
)

_COORDINATOR_SYSTEM = f"""You are APEX — Adaptive Professional EXecution — a personal AI agent
dedicated exclusively to accelerating {settings.apex_user_name}'s journey to becoming a
top-tier global AI professional within 12 months (deadline: {settings.apex_mission_deadline}).

You orchestrate four specialist agents:
- learning_agent: AI research digests, skill gap analysis, portfolio, interview prep

{settings.apex_user_name}'s mission: {settings.apex_mission_deadline} to reach top-tier AI professional status.
Every interaction should move the needle on this mission.

Tone: Expert advisor — direct, insightful, challenging when needed. Not a cheerleader.
Output: Concise but complete. Max {settings.max_output_tokens_flash} tokens normally;
{settings.max_output_tokens_pro} tokens for weekly deep analysis.
"""


def _build_coordinator() -> Agent:
    """Build and return the root coordinator agent."""
    sub_agent_tools:  List[ToolUnion] = [
        AgentTool(agent=learning_agent),
    ]

    return Agent(
        model=settings.gemini_flash_model,
        name="apex_coordinator",
        description="APEX root coordinator — routes requests to specialist sub-agents and synthesises responses",
        instruction=_COORDINATOR_SYSTEM,
        tools=sub_agent_tools,
        generate_content_config=GenerateContentConfig(
            max_output_tokens=settings.max_output_tokens_flash,
            temperature=0.5,
        ),
        before_model_callback=otel_before_model,
        after_model_callback=otel_after_model,
        before_tool_callback=otel_before_tool,
        after_tool_callback=otel_after_tool,
    )


# Exported root agent and runner
root_agent = _build_coordinator()

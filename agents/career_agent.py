"""career_agent — daily research feed, paper summaries, skill gap analysis,
portfolio tracking, and interview prep.

Uses Gemini 2.0 Flash for daily operations; switches to Gemini 2.5 Pro
for weekly deep-dive skill gap analysis (triggered by coordinator).
"""

from __future__ import annotations

import json
from typing import Any, List
from google.adk.agents.llm_agent import ToolUnion
import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from google.genai.types import GenerateContentConfig

from agents.config import settings
from agents.tools.arxiv_tools import (
    build_paper_summary_prompt,
    fetch_daily_arxiv_digest,
    search_arxiv_papers,
)
from agents.tools.web_tools import (
    fetch_ai_news_feed,
    fetch_hackernews_top,
    fetch_page_content,
    list_available_feeds,
)
from monitoring.otel_setup import configure_otel
from monitoring.callbacks import (
    otel_before_model,
    otel_after_model,
    otel_before_tool,
    otel_after_tool,
)

configure_otel()

log = structlog.get_logger(__name__)

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
)

_SYSTEM_PROMPT = f"""You are APEX Career Agent — a specialist AI advisor dedicated to
accelerating {settings.apex_user_name}'s career to a top-tier global AI professional within 12 months.

Your responsibilities:
1. Deliver a curated daily AI research digest (arXiv papers + HN + news feeds)
2. Summarize papers with career-relevance scoring
3. Identify skill gaps by comparing current skills vs. top AI roles
4. Track portfolio projects and their completion status
5. Prepare interview answers and practice questions

Tone: Direct, insightful, forward-looking. Be an expert advisor, not a cheerleader.
Always score paper relevance (HIGH/MEDIUM/LOW) and explain why.
When doing skill gap analysis, reference concrete roles at target companies (Google DeepMind,
Anthropic, OpenAI, Meta AI, Mistral, Cohere, top AI startups).

Output token budget: {settings.max_output_tokens_flash} tokens max per response.
For weekly deep analysis you may use up to {settings.max_output_tokens_pro} tokens.
"""

_SKILL_GAP_PROMPT = """Based on Ana's current skill inventory, perform a deep skill gap analysis:

Current skills: {current_skills}
Target role: {target_role}
Mission deadline: {deadline}

Analyse:
1. Skills required at top AI companies for {target_role}
2. Gap score per skill (0=mastered, 1=significant gap)
3. Prioritised learning roadmap (what to learn first and why)
4. Recommended resources (papers, courses, projects)
5. 30-day sprint plan

Format as structured JSON with keys: gaps, roadmap, sprint_30d, resources
"""

_INTERVIEW_PREP_PROMPT = """Generate interview preparation for {target_role} at top AI companies.

Ana's background: {background}
Target companies: {companies}

Generate:
1. 5 technical deep-dive questions with ideal answers
2. 3 system design questions (LLM/AI focus) with frameworks
3. 3 behavioural questions mapped to Ana's actual projects
4. Common pitfalls to avoid
5. Questions Ana should ask interviewers
"""

def _build_career_agent() -> Agent:
    tools: List[ToolUnion] = [
        FunctionTool(fetch_daily_arxiv_digest),
        FunctionTool(search_arxiv_papers),
        FunctionTool(build_paper_summary_prompt),
        FunctionTool(fetch_hackernews_top),
        FunctionTool(fetch_ai_news_feed),
        FunctionTool(fetch_page_content),
        FunctionTool(list_available_feeds),
    ]

    return Agent(
        model=settings.gemini_flash_model,
        name="learning_agent",
        description=(
            "Specialist AI career advisor: delivers research digests, analyses skill gaps, "
            "tracks portfolio progress, and prepares interview material."
        ),
        instruction=_SYSTEM_PROMPT,
        tools=tools,
        generate_content_config=GenerateContentConfig(
            max_output_tokens=settings.max_output_tokens_flash,
            temperature=0.4,
        ),
        before_model_callback=otel_before_model,
        after_model_callback=otel_after_model,
        before_tool_callback=otel_before_tool,
        after_tool_callback=otel_after_tool,
    )


# Exported agent instance
learning_agent = _build_career_agent()

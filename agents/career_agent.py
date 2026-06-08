"""career_agent — daily research feed, paper summaries, skill gap analysis,
portfolio tracking, and interview prep.

Uses Gemini 2.0 Flash for daily operations; switches to Gemini 2.5 Pro
for weekly deep-dive skill gap analysis (triggered by coordinator).
"""

from __future__ import annotations

import json
from typing import Any

import structlog
import vertexai
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from vertexai.generative_models import GenerationConfig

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
from memory.episodic import EpisodicMemory
from memory.long_term import FirestoreMemory
from monitoring.otel_setup import get_tracer

log = structlog.get_logger(__name__)
tracer = get_tracer("career_agent")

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
6. Log all insights to long-term memory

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


async def _get_user_context(user_id: str = "ana") -> dict[str, Any]:
    mem = FirestoreMemory(user_id=user_id)
    profile = await mem.get_profile()
    skills = await mem.list_skills()
    goals = await mem.list_goals(status="active")
    return {"profile": profile, "skills": skills, "goals": goals}


def _build_career_agent() -> Agent:
    tools = [
        FunctionTool(fetch_daily_arxiv_digest),
        FunctionTool(search_arxiv_papers),
        FunctionTool(build_paper_summary_prompt),
        FunctionTool(fetch_hackernews_top),
        FunctionTool(fetch_ai_news_feed),
        FunctionTool(fetch_page_content),
        FunctionTool(list_available_feeds),
        FunctionTool(_log_career_event),
        FunctionTool(_update_skill),
        FunctionTool(_get_skills),
        FunctionTool(_add_portfolio_item),
        FunctionTool(_list_portfolio),
    ]

    return Agent(
        model=settings.gemini_flash_model,
        name="career_agent",
        description=(
            "Specialist AI career advisor: delivers research digests, analyses skill gaps, "
            "tracks portfolio progress, and prepares interview material."
        ),
        instruction=_SYSTEM_PROMPT,
        tools=tools,
        generate_content_config=GenerationConfig(
            max_output_tokens=settings.max_output_tokens_flash,
            temperature=0.4,
        ),
    )


# ------------------------------------------------------------------
# Tool implementations
# ------------------------------------------------------------------

async def _log_career_event(
    event_type: str,
    content: str,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Log a career-related event to episodic memory (BigQuery).

    Args:
        event_type: e.g. "paper_read", "skill_updated", "portfolio_updated", "insight".
        content: Description of the event.
        metadata: Optional structured metadata.

    Returns:
        Confirmation string.
    """
    episodic = EpisodicMemory()
    episodic.log_event(
        agent_name="career_agent",
        event_type=event_type,
        content=content,
        metadata=metadata,
    )
    return f"Event '{event_type}' logged to episodic memory."


async def _update_skill(
    skill_name: str,
    category: str,
    proficiency: float,
    evidence: str = "",
    user_id: str = "ana",
) -> str:
    """Update a skill in Ana's skill inventory.

    Args:
        skill_name: Name of the skill (e.g. "RAG systems", "RLHF", "distributed training").
        category: "ml" | "infra" | "software" | "soft".
        proficiency: Current proficiency 0.0–1.0.
        evidence: Link or description of evidence (project, paper, course).
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    if not 0.0 <= proficiency <= 1.0:
        raise ValueError("proficiency must be 0.0–1.0")
    mem = FirestoreMemory(user_id=user_id)
    skill_id = skill_name.lower().replace(" ", "_")
    await mem.upsert_skill(
        skill_id,
        {
            "name": skill_name,
            "category": category,
            "proficiency": proficiency,
            "evidence": [evidence] if evidence else [],
        },
    )
    return f"Skill '{skill_name}' updated: proficiency={proficiency:.2f}"


async def _get_skills(user_id: str = "ana") -> list[dict[str, Any]]:
    """Return Ana's current skill inventory.

    Returns:
        List of skill records with name, category, proficiency.
    """
    mem = FirestoreMemory(user_id=user_id)
    return await mem.list_skills()


async def _add_portfolio_item(
    title: str,
    description: str,
    url: str = "",
    skills_demonstrated: list[str] | None = None,
    status: str = "in_progress",
    user_id: str = "ana",
) -> str:
    """Add or update a portfolio project.

    Args:
        title: Project title.
        description: What it does and why it's impressive.
        url: GitHub/live URL.
        skills_demonstrated: Skills this project evidences.
        status: "idea" | "in_progress" | "completed".
        user_id: User identifier.

    Returns:
        Confirmation string.
    """
    mem = FirestoreMemory(user_id=user_id)
    project_id = f"portfolio_{title.lower().replace(' ', '_')[:30]}"
    await mem.upsert_goal(
        project_id,
        {
            "category": "portfolio",
            "title": title,
            "description": description,
            "url": url,
            "skills_demonstrated": skills_demonstrated or [],
            "status": status,
        },
    )
    return f"Portfolio item '{title}' saved (status: {status})"


async def _list_portfolio(user_id: str = "ana") -> list[dict[str, Any]]:
    """Return all portfolio projects.

    Returns:
        List of portfolio project records.
    """
    mem = FirestoreMemory(user_id=user_id)
    all_goals = await mem.list_goals()
    return [g for g in all_goals if g.get("category") == "portfolio"]


# Exported agent instance
career_agent = _build_career_agent()

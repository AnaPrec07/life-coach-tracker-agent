"""Evaluation metrics for APEX agents.

Metrics:
  - response_quality: LLM-as-judge scoring (Gemini 2.5 Pro evaluates responses)
  - task_completion_rate: Did the agent complete the requested task?
  - tool_use_accuracy: Did the agent call the right tools with correct args?
  - goal_progress_rate: Weekly goal progress tracking (0–1)
  - response_latency: Time to first token and total response time
  - guardrail_block_rate: % of requests blocked by Model Armor or DLP
  - context_compression_rate: How often context compressor triggered
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import structlog
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

from agents.config import settings

log = structlog.get_logger(__name__)

vertexai.init(
    project=settings.gcp_project_id,
    location=settings.vertex_ai_location,
)

_JUDGE_MODEL = GenerativeModel(
    model_name=settings.gemini_pro_model,  # Use Pro for judging
    system_instruction="""You are an expert evaluator for AI agent responses.
Score responses objectively on the criteria provided.
Always output valid JSON with the exact keys requested.
Be critical — reserve scores above 8 for genuinely excellent responses.
""",
)

_JUDGE_PROMPT = """Evaluate this AI agent response on a scale of 1–10 for each criterion.

Agent: {agent_name}
User request: {user_request}
Agent response: {agent_response}
Expected elements: {expected_elements}

Score each criterion (1=very poor, 5=adequate, 10=excellent):
1. relevance: Does the response directly address the request?
2. completeness: Does it cover all expected elements?
3. accuracy: Is the information factually correct and specific?
4. actionability: Does it give concrete next steps Ana can act on?
5. conciseness: Is it appropriately concise (no filler, no padding)?

Output JSON only:
{{
  "relevance": <int>,
  "completeness": <int>,
  "accuracy": <int>,
  "actionability": <int>,
  "conciseness": <int>,
  "overall": <float>,
  "explanation": "<one sentence>"
}}
"""


@dataclass
class EvalResult:
    test_case_id: str
    agent_name: str
    score: float
    passed: bool
    latency_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str = ""


async def evaluate_response_quality(
    agent_name: str,
    user_request: str,
    agent_response: str,
    expected_elements: list[str],
    test_case_id: str,
    pass_threshold: float = 6.0,
) -> EvalResult:
    """Use Gemini 2.5 Pro as judge to score an agent response.

    Args:
        agent_name: Name of the agent being evaluated.
        user_request: The input request.
        agent_response: The agent's response.
        expected_elements: List of things the response should contain.
        test_case_id: Unique identifier for the test case.
        pass_threshold: Minimum score to pass (0–10).

    Returns:
        EvalResult with score, pass/fail, and detailed metrics.
    """
    start = time.monotonic()
    prompt = _JUDGE_PROMPT.format(
        agent_name=agent_name,
        user_request=user_request,
        agent_response=agent_response,
        expected_elements=json.dumps(expected_elements),
    )

    try:
        response = _JUDGE_MODEL.generate_content(
            [prompt],
            generation_config=GenerationConfig(
                max_output_tokens=512,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        scores = json.loads(response.text)
    except (json.JSONDecodeError, Exception) as e:
        log.error("eval.judge_error", error=str(e), test_case_id=test_case_id)
        return EvalResult(
            test_case_id=test_case_id,
            agent_name=agent_name,
            score=0.0,
            passed=False,
            latency_ms=(time.monotonic() - start) * 1000,
            error=str(e),
        )

    latency_ms = (time.monotonic() - start) * 1000
    overall = scores.get("overall", sum([
        scores.get("relevance", 0),
        scores.get("completeness", 0),
        scores.get("accuracy", 0),
        scores.get("actionability", 0),
        scores.get("conciseness", 0),
    ]) / 5)

    return EvalResult(
        test_case_id=test_case_id,
        agent_name=agent_name,
        score=overall,
        passed=overall >= pass_threshold,
        latency_ms=latency_ms,
        metrics=scores,
    )


def evaluate_task_completion(
    response: str,
    required_elements: list[str],
    forbidden_elements: list[str] | None = None,
) -> dict[str, Any]:
    """Rule-based task completion check.

    Checks that required_elements appear in the response and
    forbidden_elements do not.

    Returns:
        Dict with completion_rate, missing_elements, unexpected_elements.
    """
    response_lower = response.lower()
    missing = [e for e in required_elements if e.lower() not in response_lower]
    present = [e for e in required_elements if e.lower() in response_lower]
    unexpected = (
        [e for e in (forbidden_elements or []) if e.lower() in response_lower]
    )

    completion_rate = len(present) / len(required_elements) if required_elements else 1.0

    return {
        "completion_rate": round(completion_rate, 2),
        "present_elements": present,
        "missing_elements": missing,
        "unexpected_elements": unexpected,
        "passed": completion_rate >= 0.8 and not unexpected,
    }


def evaluate_tool_use_accuracy(
    expected_tools: list[str],
    actual_tools_called: list[str],
) -> dict[str, Any]:
    """Check that the agent called the right tools.

    Returns:
        Dict with precision, recall, f1, missing_tools, extra_tools.
    """
    expected_set = set(expected_tools)
    actual_set = set(actual_tools_called)

    true_positives = expected_set & actual_set
    false_positives = actual_set - expected_set
    false_negatives = expected_set - actual_set

    precision = len(true_positives) / len(actual_set) if actual_set else 0.0
    recall = len(true_positives) / len(expected_set) if expected_set else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1": round(f1, 2),
        "correctly_called": list(true_positives),
        "missing_tools": list(false_negatives),
        "extra_tools": list(false_positives),
        "passed": f1 >= 0.7,
    }

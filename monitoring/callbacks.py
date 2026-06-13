"""ADK OTel callbacks — capture prompts, responses, and tool I/O as span events.

Attach these to any LlmAgent to see the full request/response payloads inside
Cloud Trace Explorer, not just the span skeleton.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import structlog
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

log = structlog.get_logger(__name__)

# Cloud Trace attribute values are capped; truncate large payloads at this limit.
_MAX_ATTR_LEN = 8_000


def _truncate(text: str) -> str:
    if len(text) <= _MAX_ATTR_LEN:
        return text
    return text[:_MAX_ATTR_LEN] + f"…[truncated {len(text) - _MAX_ATTR_LEN} chars]"


def _contents_to_text(contents) -> str:
    """Render a list of genai Content objects to a readable string."""
    lines: list[str] = []
    for content in contents or []:
        role = getattr(content, "role", "unknown") or "unknown"
        parts_text: list[str] = []
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "text", None):
                parts_text.append(part.text)
            elif getattr(part, "inline_data", None):
                d = part.inline_data
                mime = getattr(d, "mime_type", "binary")
                size = len(getattr(d, "data", b"") or b"")
                parts_text.append(f"[{mime}, {size} bytes]")
            elif getattr(part, "function_call", None):
                fc = part.function_call
                args = getattr(fc, "args", {})
                parts_text.append(f"[tool_call: {fc.name}({json.dumps(args)})]")
            elif getattr(part, "function_response", None):
                fr = part.function_response
                parts_text.append(f"[tool_result: {fr.name} → {json.dumps(getattr(fr, 'response', {}))}]")
        if parts_text:
            lines.append(f"[{role}]: {''.join(parts_text)}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Model callbacks
# ---------------------------------------------------------------------------

def otel_before_model(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Record the full prompt (system + history + user turn) as a span event."""
    span = trace.get_current_span()
    if not span.is_recording():
        return None

    agent_name = getattr(callback_context, "agent_name", "unknown")
    model = getattr(llm_request, "model", "") or ""

    # System instruction lives in llm_request.config.system_instruction
    system_text = ""
    config = getattr(llm_request, "config", None)
    if config:
        si = getattr(config, "system_instruction", None)
        if si:
            system_text = _contents_to_text([si]) if not isinstance(si, str) else si

    history_text = _contents_to_text(llm_request.contents)

    span.add_event(
        "gen_ai.user.message",
        attributes={
            "agent.name": agent_name,
            "gen_ai.request.model": model,
            "gen_ai.system_prompt": _truncate(system_text),
            "gen_ai.prompt": _truncate(history_text),
        },
    )
    log.debug("llm.before_model", agent=agent_name, model=model, turns=len(llm_request.contents or []))
    return None


def otel_after_model(
    callback_context: CallbackContext,
    llm_response: LlmResponse,
) -> Optional[LlmResponse]:
    """Record the LLM response text and token usage as span attributes/events."""
    span = trace.get_current_span()
    if not span.is_recording():
        return None

    agent_name = getattr(callback_context, "agent_name", "unknown")

    # Extract response text
    response_text = ""
    content = getattr(llm_response, "content", None)
    if content:
        response_text = _contents_to_text([content])

    finish_reason = str(getattr(llm_response, "finish_reason", "") or "")
    model_version = getattr(llm_response, "model_version", "") or ""

    span.add_event(
        "gen_ai.assistant.message",
        attributes={
            "agent.name": agent_name,
            "gen_ai.model_version": model_version,
            "gen_ai.completion": _truncate(response_text),
            "gen_ai.finish_reason": finish_reason,
        },
    )

    # Token usage as span attributes (visible in Cloud Trace detail panel)
    usage = getattr(llm_response, "usage_metadata", None)
    if usage:
        if getattr(usage, "prompt_token_count", None) is not None:
            span.set_attribute("gen_ai.usage.input_tokens", usage.prompt_token_count)
        if getattr(usage, "candidates_token_count", None) is not None:
            span.set_attribute("gen_ai.usage.output_tokens", usage.candidates_token_count)
        if getattr(usage, "total_token_count", None) is not None:
            span.set_attribute("gen_ai.usage.total_tokens", usage.total_token_count)

    log.debug("llm.after_model", agent=agent_name, finish_reason=finish_reason)
    return None


# ---------------------------------------------------------------------------
# Tool callbacks
# ---------------------------------------------------------------------------

def otel_before_tool(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
) -> Optional[dict]:
    """Record tool name and input arguments as a span event."""
    span = trace.get_current_span()
    if not span.is_recording():
        return None

    try:
        args_str = _truncate(json.dumps(args, default=str))
    except Exception:
        args_str = str(args)[:_MAX_ATTR_LEN]

    span.add_event(
        "gen_ai.tool.call",
        attributes={
            "tool.name": tool.name,
            "tool.args": args_str,
        },
    )
    log.debug("tool.before_call", tool=tool.name)
    return None


def otel_after_tool(
    tool: BaseTool,
    args: dict[str, Any],
    tool_context: ToolContext,
    tool_response: dict,
) -> Optional[dict]:
    """Record tool output as a span event."""
    span = trace.get_current_span()
    if not span.is_recording():
        return None

    try:
        result_str = _truncate(json.dumps(tool_response, default=str))
    except Exception:
        result_str = str(tool_response)[:_MAX_ATTR_LEN]

    span.add_event(
        "gen_ai.tool.result",
        attributes={
            "tool.name": tool.name,
            "tool.result": result_str,
        },
    )
    log.debug("tool.after_call", tool=tool.name)
    return None

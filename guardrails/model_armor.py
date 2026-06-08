"""Model Armor integration for input/output safety screening.

Model Armor is a GCP managed service that provides safety screening
for LLM prompts and responses. This module wraps the REST API.
Docs: https://cloud.google.com/model-armor/docs
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx
import structlog
from google.auth.transport.requests import Request
from google.oauth2 import service_account
import google.auth
import google.auth.transport.requests

from agents.config import settings

log = structlog.get_logger(__name__)

_BASE_URL = (
    f"https://modelarmor.{settings.model_armor_location}.rep.googleapis.com/v1"
)
_TEMPLATE_NAME = (
    f"projects/{settings.gcp_project_id}/locations/{settings.model_armor_location}"
    f"/templates/{settings.model_armor_template_id}"
)


@dataclass
class ArmorResult:
    blocked: bool
    reason: str
    sanitized_text: str | None
    raw_response: dict[str, Any]


def _get_access_token() -> str:
    credentials, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    auth_req = google.auth.transport.requests.Request()
    credentials.refresh(auth_req)
    return credentials.token  # type: ignore[return-value]


async def screen_prompt(text: str) -> ArmorResult:
    """Screen an LLM prompt for safety before sending to Gemini."""
    if not settings.model_armor_template_id:
        return ArmorResult(blocked=False, reason="", sanitized_text=text, raw_response={})

    token = await asyncio.to_thread(_get_access_token)
    url = f"{_BASE_URL}/{_TEMPLATE_NAME}:sanitizeUserPrompt"
    payload = {"user_prompt_data": {"text": text}}

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        resp.raise_for_status()
        data = resp.json()

    sanitization = data.get("sanitizationResult", {})
    filter_results = sanitization.get("filterResults", {})

    # Check if any filter triggered a block
    blocked = False
    reason = ""
    for filter_name, result in filter_results.items():
        verdict = result.get("raiFilterResult", {}).get("executionState", "")
        if verdict == "EXECUTION_STATE_EXECUTED":
            match_state = result.get("raiFilterResult", {}).get("matchState", "")
            if match_state == "MATCH_FOUND":
                blocked = True
                reason = filter_name
                break

    sanitized = sanitization.get("sanitizedText") or text
    if blocked:
        log.warning("model_armor.prompt_blocked", reason=reason)
    return ArmorResult(
        blocked=blocked,
        reason=reason,
        sanitized_text=None if blocked else sanitized,
        raw_response=data,
    )


async def screen_response(text: str) -> ArmorResult:
    """Screen an LLM response for safety before returning to user."""
    if not settings.model_armor_template_id:
        return ArmorResult(blocked=False, reason="", sanitized_text=text, raw_response={})

    token = await asyncio.to_thread(_get_access_token)
    url = f"{_BASE_URL}/{_TEMPLATE_NAME}:sanitizeModelResponse"
    payload = {"model_response_data": {"text": text}}

    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            url,
            json=payload,
            headers={"Authorization": f"Bearer {token}"},
        )
        resp.raise_for_status()
        data = resp.json()

    sanitization = data.get("sanitizationResult", {})
    blocked = False
    reason = ""
    for filter_name, result in sanitization.get("filterResults", {}).items():
        match_state = result.get("raiFilterResult", {}).get("matchState", "")
        if match_state == "MATCH_FOUND":
            blocked = True
            reason = filter_name
            break

    sanitized = sanitization.get("sanitizedText") or text
    if blocked:
        log.warning("model_armor.response_blocked", reason=reason)
    return ArmorResult(
        blocked=blocked,
        reason=reason,
        sanitized_text=None if blocked else sanitized,
        raw_response=data,
    )

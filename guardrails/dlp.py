"""Cloud DLP wrapper — detects and de-identifies PII before data hits BigQuery.

PII types scanned by default:
  EMAIL_ADDRESS, PHONE_NUMBER, PERSON_NAME, STREET_ADDRESS, DATE_OF_BIRTH,
  CREDIT_CARD_NUMBER, US_SOCIAL_SECURITY_NUMBER, IP_ADDRESS, PASSPORT,
  MEDICAL_RECORD_NUMBER
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import structlog
from google.cloud import dlp_v2

from agents.config import settings

log = structlog.get_logger(__name__)

_DEFAULT_INFO_TYPES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "PERSON_NAME",
    "STREET_ADDRESS",
    "DATE_OF_BIRTH",
    "CREDIT_CARD_NUMBER",
    "US_SOCIAL_SECURITY_NUMBER",
    "IP_ADDRESS",
    "PASSPORT",
    "MEDICAL_RECORD_NUMBER",
]


@dataclass
class DlpResult:
    has_pii: bool
    findings: list[dict[str, Any]]
    redacted_text: str
    info_types_found: list[str] = field(default_factory=list)


class DlpGuard:
    """Async-friendly DLP client for APEX.

    Inspects text for PII and returns a redacted version for storage.
    The original text is never persisted to BigQuery/Firestore.
    """

    def __init__(self) -> None:
        self._client = dlp_v2.DlpServiceAsyncClient()
        self._parent = f"projects/{settings.gcp_project_id}/locations/global"

    async def inspect_and_redact(self, text: str, info_types: list[str] | None = None) -> DlpResult:
        """Inspect text for PII and return redacted version."""
        if not text.strip():
            return DlpResult(has_pii=False, findings=[], redacted_text=text)

        types = [{"name": t} for t in (info_types or _DEFAULT_INFO_TYPES)]

        inspect_config = {
            "info_types": types,
            "min_likelihood": dlp_v2.Likelihood.LIKELY,
            "include_quote": False,
            "limits": {"max_findings_per_request": 100},
        }

        deidentify_config = {
            "info_type_transformations": {
                "transformations": [
                    {
                        "primitive_transformation": {
                            "replace_with_info_type_config": {}
                        }
                    }
                ]
            }
        }

        item = {"value": text}

        request = dlp_v2.DeidentifyContentRequest(
            parent=self._parent,
            inspect_config=inspect_config,
            deidentify_config=deidentify_config,
            item=item,
        )

        response = await self._client.deidentify_content(request=request)

        findings: list[dict[str, Any]] = []
        info_types_found: list[str] = []

        if response.overview and response.overview.transformation_summaries:
            for summary in response.overview.transformation_summaries:
                it = summary.info_type.name if summary.info_type else "UNKNOWN"
                info_types_found.append(it)
                findings.append(
                    {
                        "info_type": it,
                        "count": summary.transformed_count,
                    }
                )

        redacted_text = response.item.value if response.item else text
        has_pii = len(findings) > 0

        if has_pii:
            log.info(
                "dlp.pii_detected",
                info_types=info_types_found,
                count=len(findings),
            )

        return DlpResult(
            has_pii=has_pii,
            findings=findings,
            redacted_text=redacted_text,
            info_types_found=info_types_found,
        )

    async def safe_text_for_storage(self, text: str) -> str:
        """Return PII-redacted text suitable for BigQuery storage."""
        result = await self.inspect_and_redact(text)
        return result.redacted_text


_guard: DlpGuard | None = None


def get_dlp_guard() -> DlpGuard:
    global _guard
    if _guard is None:
        _guard = DlpGuard()
    return _guard

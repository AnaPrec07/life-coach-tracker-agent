"""Long-term memory layer backed by Cloud Firestore.

Collections:
  apex_profiles/{user_id}        — stable user profile & preferences
  apex_goals/{user_id}/items     — tracked goals with progress
  apex_skills/{user_id}/items    — skill inventory with proficiency scores
  apex_tasks/{user_id}/items     — recurring & one-off tasks
  apex_insights/{user_id}/items  — agent-generated insights with TTL
"""

from __future__ import annotations

import time
from typing import Any
from datetime import datetime, timezone

import structlog
from google.cloud import firestore
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.config import settings

log = structlog.get_logger(__name__)

_PREFIX = settings.firestore_collection_prefix


class FirestoreMemory:
    """CRUD helper over Firestore for APEX long-term memory."""

    def __init__(self, user_id: str = "ana") -> None:
        self.user_id = user_id
        self._db = firestore.AsyncClient(
            project=settings.gcp_project_id,
            database=settings.firestore_database,
        )

    # ------------------------------------------------------------------
    # Profile
    # ------------------------------------------------------------------

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    async def get_profile(self) -> dict[str, Any]:
        doc = await self._db.collection(f"{_PREFIX}_profiles").document(self.user_id).get()
        return doc.to_dict() or {}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=8))
    async def upsert_profile(self, data: dict[str, Any]) -> None:
        data["updated_at"] = firestore.SERVER_TIMESTAMP
        await self._db.collection(f"{_PREFIX}_profiles").document(self.user_id).set(
            data, merge=True
        )
        log.info("profile.updated", user_id=self.user_id, keys=list(data.keys()))

    # ------------------------------------------------------------------
    # Goals
    # ------------------------------------------------------------------

    async def list_goals(self, status: str | None = None) -> list[dict[str, Any]]:
        ref = self._db.collection(f"{_PREFIX}_goals").document(self.user_id).collection("items")
        if status:
            ref = ref.where("status", "==", status)
        docs = ref.stream()
        return [{"id": d.id, **d.to_dict()} async for d in docs]

    async def upsert_goal(self, goal_id: str, data: dict[str, Any]) -> None:
        data["updated_at"] = firestore.SERVER_TIMESTAMP
        await (
            self._db.collection(f"{_PREFIX}_goals")
            .document(self.user_id)
            .collection("items")
            .document(goal_id)
            .set(data, merge=True)
        )

    async def update_goal_progress(self, goal_id: str, progress: float, note: str = "") -> None:
        await self.upsert_goal(
            goal_id,
            {
                "progress": progress,
                "last_progress_note": note,
                "last_updated": datetime.now(tz=timezone.utc).isoformat(),
            },
        )

    # ------------------------------------------------------------------
    # Skills
    # ------------------------------------------------------------------

    async def list_skills(self) -> list[dict[str, Any]]:
        ref = self._db.collection(f"{_PREFIX}_skills").document(self.user_id).collection("items")
        return [{"id": d.id, **d.to_dict()} async for d in ref.stream()]

    async def upsert_skill(self, skill_id: str, data: dict[str, Any]) -> None:
        data["updated_at"] = firestore.SERVER_TIMESTAMP
        await (
            self._db.collection(f"{_PREFIX}_skills")
            .document(self.user_id)
            .collection("items")
            .document(skill_id)
            .set(data, merge=True)
        )

    # ------------------------------------------------------------------
    # Insights (TTL via expire_at field)
    # ------------------------------------------------------------------

    async def add_insight(
        self, agent_name: str, content: str, ttl_days: int = 30
    ) -> str:
        expire_at = firestore.SERVER_TIMESTAMP  # placeholder; use a real future ts
        expire_ts = datetime.now(tz=timezone.utc).timestamp() + ttl_days * 86400
        doc_ref = (
            self._db.collection(f"{_PREFIX}_insights")
            .document(self.user_id)
            .collection("items")
            .document()
        )
        await doc_ref.set(
            {
                "agent_name": agent_name,
                "content": content,
                "created_at": firestore.SERVER_TIMESTAMP,
                "expire_at": datetime.fromtimestamp(expire_ts, tz=timezone.utc),
            }
        )
        return doc_ref.id

    async def list_recent_insights(
        self, agent_name: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        ref = (
            self._db.collection(f"{_PREFIX}_insights")
            .document(self.user_id)
            .collection("items")
            .where("expire_at", ">", datetime.now(tz=timezone.utc))
            .order_by("expire_at")
            .order_by("created_at", direction=firestore.Query.DESCENDING)
            .limit(limit)
        )
        if agent_name:
            ref = ref.where("agent_name", "==", agent_name)
        return [{"id": d.id, **d.to_dict()} async for d in ref.stream()]

    # ------------------------------------------------------------------
    # Agent state (arbitrary key-value per agent)
    # ------------------------------------------------------------------

    async def get_agent_state(self, agent_name: str) -> dict[str, Any]:
        doc = (
            await self._db.collection(f"{_PREFIX}_agent_state")
            .document(f"{self.user_id}_{agent_name}")
            .get()
        )
        return doc.to_dict() or {}

    async def set_agent_state(self, agent_name: str, data: dict[str, Any]) -> None:
        data["updated_at"] = firestore.SERVER_TIMESTAMP
        await (
            self._db.collection(f"{_PREFIX}_agent_state")
            .document(f"{self.user_id}_{agent_name}")
            .set(data, merge=True)
        )

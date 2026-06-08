"""Episodic memory — append-only event log in BigQuery for trend analysis.

Schema: apex_episodic.agent_events
Each row = one agent action / insight / metric reading.
Queried weekly by the eval harness and deep_work_agent for trend spotting.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import structlog
from google.cloud import bigquery
from tenacity import retry, stop_after_attempt, wait_exponential

from agents.config import settings

log = structlog.get_logger(__name__)

_DATASET = settings.bigquery_dataset

# BigQuery table IDs
TABLE_AGENT_EVENTS = f"{settings.gcp_project_id}.{_DATASET}.agent_events"
TABLE_METRICS = f"{settings.gcp_project_id}.{_DATASET}.metrics"
TABLE_EVAL_RESULTS = f"{settings.gcp_project_id}.{_DATASET}.eval_results"


class EpisodicMemory:
    """Append-only BigQuery writer for APEX episodic events."""

    def __init__(self) -> None:
        self._client = bigquery.Client(project=settings.gcp_project_id)

    # ------------------------------------------------------------------
    # Agent events
    # ------------------------------------------------------------------

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
    def log_event(
        self,
        agent_name: str,
        event_type: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        user_id: str = "ana",
    ) -> None:
        row = {
            "event_id": str(uuid.uuid4()),
            "user_id": user_id,
            "agent_name": agent_name,
            "event_type": event_type,
            "content": content,
            "metadata_json": json.dumps(metadata or {}),
            "created_at": datetime.now(tz=timezone.utc).isoformat(),
            "week_number": datetime.now(tz=timezone.utc).isocalendar().week,
            "year": datetime.now(tz=timezone.utc).year,
        }
        errors = self._client.insert_rows_json(TABLE_AGENT_EVENTS, [row])
        if errors:
            log.error("bq.insert_failed", table=TABLE_AGENT_EVENTS, errors=errors)
            raise RuntimeError(f"BigQuery insert failed: {errors}")
        log.debug("bq.event_logged", agent=agent_name, event_type=event_type)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def log_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = "",
        agent_name: str = "",
        user_id: str = "ana",
        tags: dict[str, str] | None = None,
    ) -> None:
        row = {
            "metric_id": str(uuid.uuid4()),
            "user_id": user_id,
            "agent_name": agent_name,
            "metric_name": metric_name,
            "value": value,
            "unit": unit,
            "tags_json": json.dumps(tags or {}),
            "recorded_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        errors = self._client.insert_rows_json(TABLE_METRICS, [row])
        if errors:
            log.warning("bq.metric_insert_failed", errors=errors)

    # ------------------------------------------------------------------
    # Eval results
    # ------------------------------------------------------------------

    def log_eval_result(
        self,
        eval_id: str,
        agent_name: str,
        test_case_id: str,
        score: float,
        pass_fail: bool,
        details: dict[str, Any],
    ) -> None:
        row = {
            "eval_run_id": eval_id,
            "agent_name": agent_name,
            "test_case_id": test_case_id,
            "score": score,
            "passed": pass_fail,
            "details_json": json.dumps(details),
            "evaluated_at": datetime.now(tz=timezone.utc).isoformat(),
        }
        errors = self._client.insert_rows_json(TABLE_EVAL_RESULTS, [row])
        if errors:
            log.warning("bq.eval_result_insert_failed", errors=errors)

    # ------------------------------------------------------------------
    # Read queries (for trend analysis)
    # ------------------------------------------------------------------

    def query_weekly_metrics(self, metric_name: str, weeks: int = 8) -> list[dict[str, Any]]:
        sql = f"""
            SELECT
                year,
                week_number,
                AVG(value) AS avg_value,
                MIN(value) AS min_value,
                MAX(value) AS max_value,
                COUNT(*) AS n
            FROM `{TABLE_METRICS}`
            WHERE metric_name = @metric_name
              AND recorded_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {weeks} * 7 DAY)
            GROUP BY year, week_number
            ORDER BY year DESC, week_number DESC
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("metric_name", "STRING", metric_name)]
        )
        rows = self._client.query(sql, job_config=job_config).result()
        return [dict(r) for r in rows]

    def query_event_trend(self, event_type: str, agent_name: str, days: int = 30) -> list[dict[str, Any]]:
        sql = f"""
            SELECT
                DATE(created_at) AS date,
                COUNT(*) AS count
            FROM `{TABLE_AGENT_EVENTS}`
            WHERE event_type = @event_type
              AND agent_name = @agent_name
              AND created_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL {days} DAY)
            GROUP BY date
            ORDER BY date
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("event_type", "STRING", event_type),
                bigquery.ScalarQueryParameter("agent_name", "STRING", agent_name),
            ]
        )
        rows = self._client.query(sql, job_config=job_config).result()
        return [dict(r) for r in rows]

    def query_goal_progress_trend(self, user_id: str = "ana") -> list[dict[str, Any]]:
        sql = f"""
            SELECT
                DATE(created_at) AS date,
                JSON_EXTRACT_SCALAR(metadata_json, '$.goal_id') AS goal_id,
                CAST(JSON_EXTRACT_SCALAR(metadata_json, '$.progress') AS FLOAT64) AS progress
            FROM `{TABLE_AGENT_EVENTS}`
            WHERE user_id = @user_id
              AND event_type = 'goal_progress_update'
            ORDER BY date DESC
            LIMIT 200
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("user_id", "STRING", user_id)]
        )
        rows = self._client.query(sql, job_config=job_config).result()
        return [dict(r) for r in rows]

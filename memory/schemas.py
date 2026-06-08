"""BigQuery DDL + Firestore logical schema definitions for APEX.

Run `python -m memory.schemas` to create all BQ tables.
Firestore is schemaless; document shapes are documented here.
"""

from __future__ import annotations

from google.cloud import bigquery

from agents.config import settings

_DATASET = settings.bigquery_dataset
_PROJECT = settings.gcp_project_id
_LOCATION = settings.bigquery_location

# ------------------------------------------------------------------
# BigQuery table schemas
# ------------------------------------------------------------------

AGENT_EVENTS_SCHEMA = [
    bigquery.SchemaField("event_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("user_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("agent_name", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("event_type", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("content", "STRING"),
    bigquery.SchemaField("metadata_json", "STRING"),
    bigquery.SchemaField("created_at", "TIMESTAMP", mode="REQUIRED"),
    bigquery.SchemaField("week_number", "INTEGER"),
    bigquery.SchemaField("year", "INTEGER"),
]

METRICS_SCHEMA = [
    bigquery.SchemaField("metric_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("user_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("agent_name", "STRING"),
    bigquery.SchemaField("metric_name", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("value", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("unit", "STRING"),
    bigquery.SchemaField("tags_json", "STRING"),
    bigquery.SchemaField("recorded_at", "TIMESTAMP", mode="REQUIRED"),
]

EVAL_RESULTS_SCHEMA = [
    bigquery.SchemaField("eval_run_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("agent_name", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("test_case_id", "STRING", mode="REQUIRED"),
    bigquery.SchemaField("score", "FLOAT64", mode="REQUIRED"),
    bigquery.SchemaField("passed", "BOOL", mode="REQUIRED"),
    bigquery.SchemaField("details_json", "STRING"),
    bigquery.SchemaField("evaluated_at", "TIMESTAMP", mode="REQUIRED"),
]

_TABLES = {
    "agent_events": AGENT_EVENTS_SCHEMA,
    "metrics": METRICS_SCHEMA,
    "eval_results": EVAL_RESULTS_SCHEMA,
}


def create_all_tables() -> None:
    """Idempotently create BigQuery dataset + tables."""
    client = bigquery.Client(project=_PROJECT)

    dataset_ref = bigquery.Dataset(f"{_PROJECT}.{_DATASET}")
    dataset_ref.location = _LOCATION
    client.create_dataset(dataset_ref, exists_ok=True)
    print(f"Dataset {_DATASET} ready.")

    for table_name, schema in _TABLES.items():
        table_id = f"{_PROJECT}.{_DATASET}.{table_name}"
        table = bigquery.Table(table_id, schema=schema)

        if table_name == "agent_events":
            table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field="created_at",
                expiration_ms=365 * 24 * 3600 * 1000,  # 1 year TTL
            )
        if table_name == "metrics":
            table.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field="recorded_at",
            )

        client.create_table(table, exists_ok=True)
        print(f"Table {table_name} ready.")


# ------------------------------------------------------------------
# Firestore logical schema (documentation only)
# ------------------------------------------------------------------

FIRESTORE_SCHEMA = """
# apex_profiles/{user_id}
{
  "name": str,
  "email": str,
  "timezone": str,
  "career_level": str,          # e.g. "mid", "senior", "staff"
  "current_role": str,
  "target_role": str,
  "mission_deadline": date,
  "preferences": {
    "work_start_hour": int,     # 24h
    "deep_work_blocks": int,    # hours per day target
    "preferred_news_sources": [str],
    "dietary_preferences": [str],
    "health_goals": [str],
  },
  "updated_at": timestamp
}

# apex_goals/{user_id}/items/{goal_id}
{
  "title": str,
  "description": str,
  "category": str,             # "career"|"health"|"skills"|"project"
  "status": str,               # "active"|"paused"|"completed"
  "target_date": date,
  "progress": float,           # 0.0–1.0
  "milestones": [{"title": str, "completed": bool, "due": date}],
  "last_progress_note": str,
  "last_updated": timestamp,
  "updated_at": timestamp
}

# apex_skills/{user_id}/items/{skill_id}
{
  "name": str,
  "category": str,             # "ml"|"infra"|"software"|"soft"
  "proficiency": float,        # 0.0–1.0
  "target_proficiency": float,
  "evidence": [str],           # links to projects/papers
  "last_practiced": date,
  "updated_at": timestamp
}

# apex_insights/{user_id}/items/{insight_id}
{
  "agent_name": str,
  "content": str,
  "created_at": timestamp,
  "expire_at": timestamp
}

# apex_agent_state/{user_id}_{agent_name}
{
  # agent-specific arbitrary state blob
  "updated_at": timestamp
}
"""


if __name__ == "__main__":
    create_all_tables()

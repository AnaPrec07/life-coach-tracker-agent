"""Centralised settings — read once at import, available everywhere."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # GCP
    gcp_project_id: str = Field("porygon-pipelines", alias="GCP_PROJECT_ID")
    gcp_region: str = Field("us-central1", alias="GCP_REGION")

    # Vertex AI
    vertex_ai_location: str = Field("us-central1", alias="VERTEX_AI_LOCATION")
    vertex_ai_staging_bucket: str = Field("gs://staging-bucket-life-coach", alias="VERTEX_AI_STAGING_BUCKET")

    # Gemini models
    gemini_flash_model: str = Field("gemini-2.5-flash", alias="GEMINI_FLASH_MODEL")
    gemini_pro_model: str = Field("gemini-2.5-pro-preview-06-05", alias="GEMINI_PRO_MODEL")

    # Agent Engine
    agent_engine_resource_id: str = Field("", alias="AGENT_ENGINE_RESOURCE_ID")

    # Firestore
    firestore_database: str = Field("(default)", alias="FIRESTORE_DATABASE")
    firestore_collection_prefix: str = Field("apex", alias="FIRESTORE_COLLECTION_PREFIX")

    # BigQuery
    bigquery_dataset: str = Field("apex_episodic", alias="BIGQUERY_DATASET")
    bigquery_location: str = Field("US", alias="BIGQUERY_LOCATION")

    # GCS
    gcs_bucket: str = Field("", alias="GCS_BUCKET")

    # MCP
    mcp_server_url: str = Field("http://localhost:8080", alias="MCP_SERVER_URL")
    mcp_server_port: int = Field(8080, alias="MCP_SERVER_PORT")

    # Model Armor
    model_armor_template_id: str = Field("", alias="MODEL_ARMOR_TEMPLATE_ID")
    model_armor_location: str = Field("us-central1", alias="MODEL_ARMOR_LOCATION")

    # DLP
    dlp_inspect_template: str = Field("", alias="DLP_INSPECT_TEMPLATE")
    dlp_deidentify_template: str = Field("", alias="DLP_DEIDENTIFY_TEMPLATE")

    # Observability
    otel_service_name: str = Field("apex-agent", alias="OTEL_SERVICE_NAME")
    otel_service_version: str = Field("0.1.0", alias="OTEL_SERVICE_VERSION")
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # User context
    apex_user_name: str = Field("Ana", alias="APEX_USER_NAME")
    apex_user_email: str = Field("", alias="APEX_USER_EMAIL")
    apex_user_timezone: str = Field("America/Los_Angeles", alias="APEX_USER_TIMEZONE")
    apex_mission_deadline: str = Field("2027-06-06", alias="APEX_MISSION_DEADLINE")

    # Token budget per agent turn (output guardrail)
    max_output_tokens_flash: int = Field(2048, alias="MAX_OUTPUT_TOKENS_FLASH")
    max_output_tokens_pro: int = Field(8192, alias="MAX_OUTPUT_TOKENS_PRO")
    context_compress_threshold: int = Field(12000, alias="CONTEXT_COMPRESS_THRESHOLD")

    # Api key
    google_api_key: str = Field("", alias="GOOGLE_API_KEY")

    # Environment
    run_environment: str = Field("development", alias="RUN_ENVIRONMENT")


settings = Settings()

"""Deploy APEX to Vertex AI Agent Engine.

Usage:
    python deploy.py deploy          # create or update the engine
    python deploy.py query "msg"     # test a deployed engine
    python deploy.py list-sessions   # show active sessions

Requires:
    - gcloud auth application-default login
    - VERTEX_AI_STAGING_BUCKET set in .env (gs://your-bucket)
    - AGENT_ENGINE_RESOURCE_ID set after first deploy
"""

from __future__ import annotations

import asyncio
import sys

import vertexai
from dotenv import load_dotenv
# from vertexai.preview import reasoning_engines
from vertexai import agent_engines
# Import here so vertexai.init() runs first
from agents.coordinator import root_agent
from vertexai.preview.reasoning_engines import AdkApp
from agents.config import settings

load_dotenv()


def _requirements() -> list[str]:
    return [
        "google-adk>=0.5.0",
        "google-cloud-aiplatform>=1.60.0",
        "google-cloud-firestore>=2.19.0",
        "google-cloud-bigquery>=3.27.0",
        "google-cloud-storage>=2.19.0",
        "google-cloud-dlp>=3.21.0",
        "google-cloud-logging>=3.11.0",
        "opentelemetry-sdk>=1.29.0",
        "opentelemetry-exporter-gcp-trace>=1.7.0",
        "opentelemetry-exporter-gcp-monitoring>=1.7.0",
        "structlog>=24.4.0",
        "pydantic>=2.10.0",
        "pydantic-settings>=2.7.0",
        "arxiv>=2.1.3",
        "feedparser>=6.0.11",
        "httpx>=0.28.0",
        "beautifulsoup4>=4.12.3",
        "tenacity>=9.0.0",
        "cachetools>=5.5.0",
        "python-dateutil>=2.9.0",
        "pytz>=2024.2",
        "tiktoken>=0.8.0",
        "python-dotenv>=1.0.1",
    ]


def deploy() -> str:
    """Package and deploy the APEX coordinator to Agent Engine."""
    vertexai.init(
        project=settings.gcp_project_id,
        location=settings.vertex_ai_location,
        staging_bucket=settings.vertex_ai_staging_bucket,
    )


    app = AdkApp(agent=root_agent, enable_tracing=True)

    print(f"Deploying APEX to Agent Engine in {settings.vertex_ai_location}...")
    print(f"Staging bucket: {settings.vertex_ai_staging_bucket}")

    remote_app = agent_engines.create(
        #reasoning_engines.ReasoningEngine.create(
        app,
        requirements=_requirements(),
        # Ship your local packages into the container
        extra_packages=["agents", "guardrails", "monitoring"],
        display_name="APEX Life Coach Agent",
        description="APEX multi-agent coordinator: career, health, deep work, automation",
    )

    resource_name = remote_app.resource_name
    print(f"\nDeployed successfully!")
    print(f"Resource name: {resource_name}")
    print(f"\nAdd this to your .env:")
    print(f"AGENT_ENGINE_RESOURCE_ID={resource_name}")
    return resource_name


def query(message: str, user_id: str = "ana") -> None:
    """Send a message to the deployed engine and stream the response."""
    if not settings.agent_engine_resource_id:
        print("Set AGENT_ENGINE_RESOURCE_ID in .env first (run `python deploy.py deploy`)")
        sys.exit(1)

    vertexai.init(
        project=settings.gcp_project_id,
        location=settings.vertex_ai_location,
    )

    remote_app = reasoning_engines.ReasoningEngine(settings.agent_engine_resource_id)

    # Create a session (or reuse one — here we always create fresh for the CLI)
    session = remote_app.create_session(user_id=user_id)
    session_id = session["id"]
    print(f"Session: {session_id}\n")

    print("APEX: ", end="", flush=True)
    for event in remote_app.stream_query(
        user_id=user_id,
        session_id=session_id,
        message=message,
    ):
        # Events can be text chunks or tool-call events
        if "content" in event and "parts" in event["content"]:
            for part in event["content"]["parts"]:
                if "text" in part:
                    print(part["text"], end="", flush=True)
    print()


def list_sessions(user_id: str = "ana") -> None:
    """List active sessions for a user."""
    if not settings.agent_engine_resource_id:
        print("Set AGENT_ENGINE_RESOURCE_ID in .env first.")
        sys.exit(1)

    vertexai.init(
        project=settings.gcp_project_id,
        location=settings.vertex_ai_location,
    )

    remote_app = reasoning_engines.ReasoningEngine(settings.agent_engine_resource_id)
    sessions = remote_app.list_sessions(user_id=user_id)
    for s in sessions:
        print(s)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"

    if cmd == "deploy":
        deploy()
    elif cmd == "query":
        msg = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "What should I focus on today?"
        query(msg)
    elif cmd == "list-sessions":
        list_sessions()
    else:
        print(__doc__)

deploy()
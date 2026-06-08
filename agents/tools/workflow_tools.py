"""Workflow automation tools for automation_agent.

Identifies repetitive tasks, proposes automations, and tracks implementation.
Output: n8n workflow JSON, Cloud Workflows YAML, or Python script stubs.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import structlog

from memory.long_term import FirestoreMemory

log = structlog.get_logger(__name__)

_AUTOMATION_CATEGORIES = [
    "daily_digest",       # morning brief, paper summaries
    "report_generation",  # weekly progress reports
    "data_pipeline",      # fetching/transforming data
    "notification",       # reminders and alerts
    "file_organization",  # sorting, naming, archiving
    "calendar_management",# scheduling, reminders
    "research",           # automated search and summarization
    "monitoring",         # metric checks, threshold alerts
]


async def log_repetitive_task(
    task_description: str,
    frequency: str,
    time_cost_minutes: int,
    category: str = "data_pipeline",
    user_id: str = "ana",
) -> dict[str, Any]:
    """Log a repetitive task that could be automated.

    Args:
        task_description: Clear description of what Ana does manually.
        frequency: How often it occurs: "daily" | "weekly" | "monthly".
        time_cost_minutes: Typical time spent per occurrence.
        category: Automation category (see _AUTOMATION_CATEGORIES).
        user_id: User identifier.

    Returns:
        Logged task record.
    """
    if category not in _AUTOMATION_CATEGORIES:
        raise ValueError(f"category must be one of {_AUTOMATION_CATEGORIES}")

    annual_hours = {
        "daily": time_cost_minutes * 365 / 60,
        "weekly": time_cost_minutes * 52 / 60,
        "monthly": time_cost_minutes * 12 / 60,
    }.get(frequency, 0)

    record = {
        "description": task_description,
        "frequency": frequency,
        "time_cost_minutes": time_cost_minutes,
        "category": category,
        "annual_hours_saved": round(annual_hours, 1),
        "status": "identified",
        "automation_type": None,
        "logged_at": datetime.now(tz=timezone.utc).isoformat(),
    }

    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("automation_agent")
    tasks = state.get("repetitive_tasks", [])
    tasks.append(record)
    await mem.set_agent_state("automation_agent", {"repetitive_tasks": tasks})

    log.info(
        "automation.task_logged",
        category=category,
        annual_hours=annual_hours,
    )
    return record


async def list_automation_candidates(user_id: str = "ana") -> list[dict[str, Any]]:
    """Return all identified repetitive tasks sorted by annual time savings."""
    mem = FirestoreMemory(user_id=user_id)
    state = await mem.get_agent_state("automation_agent")
    tasks = state.get("repetitive_tasks", [])
    return sorted(tasks, key=lambda t: t.get("annual_hours_saved", 0), reverse=True)


def generate_n8n_workflow(
    task_description: str,
    trigger_type: str = "schedule",
    trigger_cron: str = "0 8 * * *",
    steps: list[str] | None = None,
) -> dict[str, Any]:
    """Generate an n8n workflow JSON skeleton for a described automation.

    Args:
        task_description: What the workflow should do.
        trigger_type: "schedule" | "webhook" | "manual".
        trigger_cron: Cron expression (only used if trigger_type="schedule").
        steps: List of high-level step descriptions.

    Returns:
        n8n-compatible workflow JSON dict.
    """
    workflow_steps = steps or ["Fetch data", "Process / transform", "Store result", "Send notification"]

    nodes: list[dict[str, Any]] = []

    # Trigger node
    if trigger_type == "schedule":
        nodes.append(
            {
                "id": "trigger-1",
                "name": "Schedule Trigger",
                "type": "n8n-nodes-base.scheduleTrigger",
                "typeVersion": 1,
                "position": [0, 0],
                "parameters": {
                    "rule": {"interval": [{"field": "cronExpression", "expression": trigger_cron}]}
                },
            }
        )
    else:
        nodes.append(
            {
                "id": "trigger-1",
                "name": "Manual Trigger",
                "type": "n8n-nodes-base.manualTrigger",
                "typeVersion": 1,
                "position": [0, 0],
            }
        )

    # Step nodes
    for i, step in enumerate(workflow_steps):
        nodes.append(
            {
                "id": f"step-{i + 1}",
                "name": step,
                "type": "n8n-nodes-base.code",
                "typeVersion": 2,
                "position": [(i + 1) * 200, 0],
                "parameters": {
                    "jsCode": f"// TODO: Implement: {step}\nreturn items;"
                },
            }
        )

    connections: dict[str, Any] = {}
    all_nodes = ["trigger-1"] + [f"step-{i + 1}" for i in range(len(workflow_steps))]
    for i in range(len(all_nodes) - 1):
        connections[all_nodes[i]] = {
            "main": [[{"node": all_nodes[i + 1], "type": "main", "index": 0}]]
        }

    return {
        "name": f"APEX: {task_description[:60]}",
        "nodes": nodes,
        "connections": connections,
        "settings": {"executionOrder": "v1"},
        "description": task_description,
        "meta": {"generated_by": "APEX automation_agent"},
    }


def generate_python_script(
    task_description: str,
    schedule_cron: str = "0 8 * * *",
    imports: list[str] | None = None,
) -> str:
    """Generate a Python automation script skeleton.

    Returns a fully-formed Python script string ready for Cloud Run Jobs.
    """
    import_lines = "\n".join(imports or ["import asyncio", "import httpx", "import structlog"])
    return f'''#!/usr/bin/env python3
"""APEX Automation: {task_description}

Schedule: {schedule_cron} (cron format)
Generated by APEX automation_agent on {datetime.now(tz=timezone.utc).date().isoformat()}
"""
{import_lines}

log = structlog.get_logger(__name__)


async def run() -> None:
    """Main automation logic."""
    log.info("automation.start", task="{task_description}")

    # TODO: Implement automation steps
    # 1. Fetch / collect data
    # 2. Process / transform
    # 3. Store results
    # 4. Send notification if needed

    log.info("automation.complete")


if __name__ == "__main__":
    asyncio.run(run())
'''


def generate_cloud_workflow_yaml(
    workflow_name: str,
    steps: list[dict[str, str]] | None = None,
) -> str:
    """Generate a Cloud Workflows YAML skeleton.

    Args:
        workflow_name: Snake-case name for the workflow.
        steps: List of dicts with 'name' and 'description'.

    Returns:
        YAML string.
    """
    step_list = steps or [
        {"name": "init", "description": "Initialize and validate inputs"},
        {"name": "process", "description": "Core processing logic"},
        {"name": "store", "description": "Persist results"},
        {"name": "notify", "description": "Send completion notification"},
    ]

    step_yaml = ""
    for i, step in enumerate(step_list):
        is_last = i == len(step_list) - 1
        next_step = "end" if is_last else step_list[i + 1]["name"]
        step_yaml += f"""
  - {step["name"]}:
      # {step["description"]}
      call: http.get
      args:
        url: ${{sys.get_env("BASE_URL") + "/{step["name"]}"}}
      result: {step["name"]}_result
      next: {next_step}
"""

    return f"""# Cloud Workflow: {workflow_name}
# Generated by APEX automation_agent

main:
  params: [args]
  steps:{step_yaml}
  - end:
      return: "completed"
"""

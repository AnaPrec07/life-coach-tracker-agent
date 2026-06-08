"""In-session short-term memory backed by a simple list with token-aware trimming."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import tiktoken

_ENCODING = tiktoken.get_encoding("cl100k_base")


@dataclass
class Turn:
    role: str  # "user" | "agent" | "tool"
    content: str
    agent_name: str = ""
    tool_name: str = ""
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return len(_ENCODING.encode(self.content))


class ShortTermMemory:
    """Ring-buffer conversation memory with token-budget enforcement.

    When total tokens exceed `max_tokens`, oldest turns are dropped until
    the budget is satisfied. The system-prompt turn (index 0) is preserved.
    """

    def __init__(self, max_tokens: int = 16_000, session_id: str = "") -> None:
        self.max_tokens = max_tokens
        self.session_id = session_id
        self._turns: list[Turn] = []
        self._total_tokens: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, turn: Turn) -> None:
        self._turns.append(turn)
        self._total_tokens += turn.tokens
        self._evict_if_needed()

    def add_user(self, content: str, **meta: Any) -> None:
        self.add(Turn(role="user", content=content, metadata=meta))

    def add_agent(self, content: str, agent_name: str = "", **meta: Any) -> None:
        self.add(Turn(role="agent", content=content, agent_name=agent_name, metadata=meta))

    def add_tool(self, tool_name: str, content: str, **meta: Any) -> None:
        self.add(Turn(role="tool", content=content, tool_name=tool_name, metadata=meta))

    def as_messages(self) -> list[dict[str, str]]:
        """Return turns in the Gemini/OpenAI messages format."""
        msgs: list[dict[str, str]] = []
        for t in self._turns:
            role = "model" if t.role == "agent" else t.role
            msgs.append({"role": role, "content": t.content})
        return msgs

    def summary_context(self, last_n: int = 10) -> str:
        """Return the last N turns as a formatted string for injection."""
        recent = self._turns[-last_n:]
        lines: list[str] = []
        for t in recent:
            prefix = t.agent_name or t.tool_name or t.role
            lines.append(f"[{prefix}] {t.content}")
        return "\n".join(lines)

    @property
    def total_tokens(self) -> int:
        return self._total_tokens

    def clear(self) -> None:
        self._turns.clear()
        self._total_tokens = 0

    def __len__(self) -> int:
        return len(self._turns)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evict_if_needed(self) -> None:
        # Keep index-0 (system prompt) intact; drop from index-1 onward
        while self._total_tokens > self.max_tokens and len(self._turns) > 1:
            evicted = self._turns.pop(1)
            self._total_tokens -= evicted.tokens

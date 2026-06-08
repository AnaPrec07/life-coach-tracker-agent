"""ContextCompressor — summarizes conversation history before LLM injection.

When session tokens exceed the threshold, this skill calls Gemini Flash to
compress the oldest half of the conversation into a dense summary, then
replaces those turns with a single compressed-context turn.

This enables indefinite conversation length without growing the prompt
beyond the model's effective context window.
"""

from __future__ import annotations

import structlog
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig

from agents.config import settings
from memory.short_term import ShortTermMemory, Turn

log = structlog.get_logger(__name__)

_COMPRESS_SYSTEM = """You are a context compression assistant.
You receive a conversation log between an AI coach (APEX) and its user (Ana).
Your job is to compress it into a dense factual summary that preserves:
- Decisions made
- Goals set or updated
- Key facts about Ana's situation
- Action items assigned
- Any important context future turns will need

Be extremely dense — remove all pleasantries, repetition, and filler.
Output a bulleted list under these headings:
**Decisions & Commitments**
**Active Goals**
**Key Facts**
**Open Action Items**
"""


class ContextCompressor:
    """Compress ShortTermMemory when token budget is exceeded.

    Usage:
        compressor = ContextCompressor()
        await compressor.compress_if_needed(memory)
    """

    def __init__(self, threshold: int | None = None) -> None:
        self.threshold = threshold or settings.context_compress_threshold
        vertexai.init(
            project=settings.gcp_project_id,
            location=settings.vertex_ai_location,
        )
        self._model = GenerativeModel(
            model_name=settings.gemini_flash_model,
            system_instruction=_COMPRESS_SYSTEM,
        )

    async def compress_if_needed(self, memory: ShortTermMemory) -> bool:
        """Compress memory in-place if token count exceeds threshold.

        Returns True if compression was performed.
        """
        if memory.total_tokens < self.threshold:
            return False

        log.info(
            "context_compressor.triggered",
            current_tokens=memory.total_tokens,
            threshold=self.threshold,
        )

        turns = list(memory._turns)
        if len(turns) < 4:
            return False  # not enough to compress

        # Compress the older half, keep the newest quarter intact
        midpoint = len(turns) // 2
        to_compress = turns[1:midpoint]  # skip index-0 (system prompt)

        conversation_text = "\n".join(
            f"[{t.agent_name or t.role}]: {t.content}" for t in to_compress
        )

        response = self._model.generate_content(
            [conversation_text],
            generation_config=GenerationConfig(
                max_output_tokens=1024,
                temperature=0.1,
            ),
        )
        summary = response.text

        # Replace compressed turns with a single summary turn
        memory.clear()
        # Re-add system prompt if present
        if turns and turns[0].role == "system":
            memory.add(turns[0])

        memory.add(
            Turn(
                role="agent",
                agent_name="context_compressor",
                content=f"[COMPRESSED CONTEXT]\n{summary}",
            )
        )

        # Re-add the newer turns
        for turn in turns[midpoint:]:
            memory.add(turn)

        log.info(
            "context_compressor.done",
            new_tokens=memory.total_tokens,
            compressed_turns=len(to_compress),
        )
        return True

    def estimate_compression_savings(self, memory: ShortTermMemory) -> dict[str, int]:
        """Return estimated token savings without performing compression."""
        turns = list(memory._turns)
        if len(turns) < 4:
            return {"current": memory.total_tokens, "estimated_after": memory.total_tokens}
        midpoint = len(turns) // 2
        to_compress = turns[1:midpoint]
        compressed_tokens = sum(t.tokens for t in to_compress)
        return {
            "current": memory.total_tokens,
            "tokens_to_compress": compressed_tokens,
            "estimated_after": memory.total_tokens - compressed_tokens + 300,
        }

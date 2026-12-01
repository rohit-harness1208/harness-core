"""A prompt provider for a client that writes its prompt as a markdown file.

A lean client pack ships ``prompts/base.md`` and no Python: the core builds
this provider from the config (``prompts.base``). It answers the adaptive
agent's chat prompt (``pre_call`` on the chat channel) with the file's text,
where ``{today}`` is replaced by the date; every other prompt kind raises, as
a client with no such prompt must (loudly, never another client's wording).
A pack that needs more registers its own ``BasePromptProvider``, which wins.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from control_plane.prompts.base import RenderedPrompt
from control_plane.prompts.context import Channel, PromptContext
from control_plane.prompts.provider import BasePromptProvider
from control_plane.prompts.skills import SkillError

NEUTRAL_PROMPT = (
    "You are Harness, an assistant for field teams. Today is {today}. Keep "
    "answers factual, say when you do not know, and do not give medical advice "
    "or make product claims."
)


class MarkdownPromptProvider(BasePromptProvider):
    """``pre_call`` (chat) from one markdown file, or a neutral built-in text."""

    def __init__(self, client: str, path: Optional[Path] = None) -> None:
        self.client = client  # type: ignore[misc]  # per-instance, not per-class
        self.path = Path(path) if path else None

    def text(self) -> str:
        if self.path is None:
            return NEUTRAL_PROMPT
        return self.path.read_text(encoding="utf-8")

    def render(self, kind: str, ctx: PromptContext) -> RenderedPrompt:
        if kind == "pre_call" and ctx.channel == Channel.CHAT:
            text = self.text().replace("{today}", ctx.now.strftime("%A %Y-%m-%d"))
            return RenderedPrompt(text=text.strip(), variant=f"{self.client}_markdown")
        return super().render(kind, ctx)

    def skill_files(self, ctx: PromptContext) -> dict[str, str]:
        """A markdown prompt offers no skills (the deep agent asks for them each turn)."""
        return {}

    def load_skill(self, name: str, ctx: PromptContext) -> str:
        raise SkillError("No skills are available in this session.")

    def build_context(
        self,
        user_id: str,
        tenant_id: str,
        channel: Channel,
        *,
        summary: Optional[str] = None,
        focus: Optional[Mapping[str, Any]] = None,
        realtime_enabled: bool = False,
        s2s_enabled: bool = False,
    ) -> PromptContext:
        return PromptContext(
            tenant=tenant_id,
            channel=channel,
            user_id=user_id,
            now=datetime.now(timezone.utc),
            summary=summary,
            focus=focus,
            realtime_enabled=realtime_enabled,
            s2s_enabled=s2s_enabled,
        )


__all__ = ["MarkdownPromptProvider", "NEUTRAL_PROMPT"]

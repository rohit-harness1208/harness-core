"""The agent's system prompts (chat and voice): core's lean bases plus what a
client appends."""

from control_plane.prompts.agent.prompt import (
    BASE,
    CORE_TAGS,
    VOICE_BASE,
    AgentPrompt,
    AppendOnlyError,
    VoiceAgentPrompt,
)

__all__ = [
    "AgentPrompt",
    "AppendOnlyError",
    "BASE",
    "CORE_TAGS",
    "VOICE_BASE",
    "VoiceAgentPrompt",
]

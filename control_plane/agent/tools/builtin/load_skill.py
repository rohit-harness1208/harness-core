"""``load_skill`` — read one of the client's skills (its full instructions).

The system prompt lists the skills the session is offered (name and one-line
description); this tool returns one skill's instructions, rendered for the
session (a skill may carry per-rep text, such as a schema scoped to the rep's
sleeve). Only a skill the session's prompt offers can be loaded, so a tier
that is offered none gets none.

The session's prompt is the client's chat agent prompt (``AgentPrompt``),
picked for the rep exactly as the system prompt was; the deep agent runtime
reads the same skills through its own skills support instead (see
``agent.runtime.deep_agent``), so it does not bind this tool.
"""

# Copied from ``libs/tenant_configs/gene/workflow_tools/skill_tools.py``
# (``load_skill``). Changes: a core builtin tool (``LoadSkill``, enabled per
# client with ``builtin_tools``) over the client's prompt provider instead of the
# Gene skill loader; the rep and tenant are injected (``Need``); an unknown or
# unoffered skill answers with the offered names; ``list_skills``,
# ``read_skill_file``, ``ask_clarification`` and ``plan_analysis`` are not copied
# (the catalog is in the prompt).

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from langchain_core.tools import InjectedToolArg, tool
from typing_extensions import Annotated

from control_plane.agent.tools.base import Need
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.agent.tools.spec import ParamSpec, ToolSpec
from control_plane.prompts.context import Channel
from control_plane.prompts.provider import BasePromptProvider
from control_plane.prompts.skills import SkillError
from control_plane.tenancy import get_extensions

logger = logging.getLogger(__name__)

CHAT_DESCRIPTION = """Load a skill: the full instructions for one kind of task.

Call it with a skill name from the skills list in your instructions before you
start a task that skill covers, then follow what it returns. Load a skill once
per conversation."""

SPEC = ToolSpec(
    name="load_skill",
    chat_description=CHAT_DESCRIPTION,
    params=(ParamSpec("skill_name"),),
)


def skill_text(
    skill_name: str, provider_user_id: Optional[str], tenant_name: Optional[str]
) -> str:
    """The skill's instructions for this rep, or a message naming the offered
    skills."""
    provider = get_extensions().get(BasePromptProvider)
    ctx = provider.build_context(
        provider_user_id or "", tenant_name or "", Channel.CHAT
    )
    try:
        return provider.load_skill(skill_name.strip(), ctx)
    except SkillError as error:
        return str(error)


@tool(description=CHAT_DESCRIPTION)
async def load_skill(
    skill_name: str,
    provider_user_id: Annotated[Optional[str], InjectedToolArg] = None,
    tenant_name: Annotated[Optional[str], InjectedToolArg] = None,
) -> dict:
    """Load a skill by name."""
    # Building the rep's context may read the database: off the event loop.
    text = await asyncio.to_thread(
        skill_text, skill_name, provider_user_id, tenant_name
    )
    return {"context": text, "extra_kwargs": {"tool_display_name": "Instructions"}}


class LoadSkill(LangChainTool):
    """The builtin ``load_skill``: the session's rep and tenant are injected."""

    read_only = True  # draws or reads: nothing outside the turn changes

    def __init__(self) -> None:
        super().__init__(
            load_skill,
            needs={"provider_user_id": Need.SELECTED_REP, "tenant_name": Need.TENANT},
            spec=SPEC,
        )


__all__ = ["CHAT_DESCRIPTION", "LoadSkill", "SPEC", "load_skill", "skill_text"]

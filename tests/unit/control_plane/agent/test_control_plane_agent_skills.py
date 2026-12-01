"""Skills in both runtimes (fake models, no network).

- ``langgraph_agent``: the ``load_skill`` builtin runs through the harness's
  tool node, the rep and tenant injected, and returns the skill's text.
- ``deep_agent``: ``deepagents`` has its own skills support, so the session's
  skills are handed to it as ``/skills/<name>/SKILL.md`` state files, core's
  catalog is left out of the system prompt and ``load_skill`` is not bound;
  the model reads a skill with the deep agent's ``read_file``.
"""

from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from control_plane.agent.context.builder import build_context
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.runtime.base import RunFinished, TurnTimer
from control_plane.agent.runtime.deep_agent import DeepAgent
from control_plane.agent.runtime.langgraph_agent import LangGraphRun
from control_plane.agent.tools.builtin import load_skill as module
from control_plane.agent.tools.builtin.load_skill import LoadSkill
from control_plane.prompts.base import RenderedPrompt

SKILL = (
    "---\nname: alpha\ndescription: Does alpha.\n---\n\nAlpha: step one, step two.\n"
)
CATALOG = "<skills>\n- alpha: Does alpha.\n</skills>"


class _Provider:
    def __init__(self):
        self.calls = []

    def build_context(self, user_id, tenant_id, channel):
        self.calls.append((user_id, tenant_id))
        return {"rep": user_id}

    def load_skill(self, name, ctx):
        if name != "alpha":
            from control_plane.prompts.skills import SkillError

            raise SkillError(f"No skill named {name!r}. Available skills: alpha.")
        return f"Alpha for {ctx['rep']}."


@pytest.fixture
def provider(monkeypatch):
    provider = _Provider()
    extensions = MagicMock()
    extensions.get.return_value = provider
    monkeypatch.setattr(module, "get_extensions", lambda: extensions)
    return provider


def _context(**kw):
    ctx = build_context(
        RunRequest(
            message=None,
            tenant_id="acme",
            session_id="s1",
            run_id="r1",
            provider_user_id="rep-1",
            **kw,
        )
    )
    ctx.messages = [HumanMessage("Rank my accounts", id="h1")]
    ctx.timer = TurnTimer(ctx)
    return ctx


@pytest.mark.asyncio
async def test_load_skill_in_the_langgraph_runtime(provider):
    run = LangGraphRun(MagicMock(), [LoadSkill()], MagicMock(), _context())
    last = MagicMock(
        tool_calls=[
            {"name": "load_skill", "args": {"skill_name": "alpha"}, "id": "t1"},
            {"name": "load_skill", "args": {"skill_name": "beta"}, "id": "t2"},
        ]
    )
    result = await run._tool_node({"messages": [last]})
    first, second = result["messages"]
    assert first.content == "Alpha for rep-1."
    assert "Available skills: alpha" in second.content
    assert provider.calls[0] == ("rep-1", "acme")


def test_the_model_fills_only_the_skill_name():
    schema = LoadSkill().as_langchain().tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"skill_name"}


BOUND: list = []
SEEN: list = []


class _FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        BOUND[:] = [getattr(t, "name", None) for t in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        SEEN.append(messages)
        return super()._generate(messages, *args, **kwargs)


class _Prompt:
    """A ``SystemPrompt`` stand-in with one skill."""

    text = f"Core rules.\n\n{CATALOG}\n\nCurrent Date: 2026-10-27"

    def message(self, with_skills_catalog=True):
        if with_skills_catalog:
            return SystemMessage(self.text)
        return SystemMessage(self.text.replace(f"\n\n{CATALOG}", ""))

    def skill_files(self):
        return {"alpha": SKILL}

    def for_model(self):
        return RenderedPrompt(self.text, "test", skills_catalog=CATALOG)


class _Model:
    def __init__(self, chat):
        self.chat = chat

    def chat_model(self, prompt):
        return self.chat


@pytest.mark.asyncio
async def test_the_deep_agent_reads_skills_with_its_own_support(provider):
    chat = _FakeModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "read_file",
                            "args": {"file_path": "/skills/alpha/SKILL.md"},
                            "id": "c1",
                        }
                    ],
                ),
                AIMessage(content="Done."),
            ]
        ),
        disable_streaming=True,
    )
    BOUND.clear()
    SEEN.clear()
    items = [
        item
        async for item in DeepAgent().run(
            _Model(chat), [LoadSkill()], _Prompt(), _context()
        )
    ]

    finished = items[-1]
    assert isinstance(finished, RunFinished)
    # load_skill is not bound: the deep agent's read_file reads the skill
    assert "load_skill" not in BOUND and "read_file" in BOUND
    tool_messages = [m for m in finished.messages if m["type"] == "tool"]
    assert "Alpha: step one, step two." in tool_messages[0]["data"]["content"]
    # core's catalog is left out; the deep agent lists the skill itself
    content = SEEN[0][0].content
    system = (
        content
        if isinstance(content, str)
        else "".join(b if isinstance(b, str) else b.get("text", "") for b in content)
    )
    assert CATALOG not in system and system.startswith("Core rules.")
    assert "alpha" in system and "/skills/alpha/SKILL.md" in system
    assert provider.calls == []


def test_the_system_prompt_hands_out_skills_and_drops_its_catalog(monkeypatch):
    from control_plane.agent.context import builder

    rendered = RenderedPrompt(_Prompt.text, "acme", skills_catalog=CATALOG)
    provider = MagicMock()
    provider.render.return_value = rendered
    provider.skill_files.return_value = {"alpha": SKILL}
    extensions = MagicMock()
    extensions.get.return_value = provider
    monkeypatch.setattr(builder, "get_extensions", lambda: extensions)

    prompt = builder.SystemPrompt(_context())
    assert prompt.message().content == _Prompt.text
    assert prompt.message(with_skills_catalog=False).content == (
        "Core rules.\n\nCurrent Date: 2026-10-27"
    )
    assert prompt.skill_files() == {"alpha": SKILL}
    provider.skill_files.assert_called_once_with(provider.build_context.return_value)
    assert provider.render.call_count == 1  # rendered once per run


def test_a_caller_supplied_prompt_has_no_skills():
    from control_plane.agent.context import builder

    prompt = builder.SystemPrompt(_context(client_system_prompt="Be brief."))
    assert prompt.skill_files() == {}
    assert prompt.message(with_skills_catalog=False).content == "Be brief."

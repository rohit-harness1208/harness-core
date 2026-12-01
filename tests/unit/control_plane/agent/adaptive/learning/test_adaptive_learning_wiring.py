"""The learner as a registered job, the gateway-backed model, the config, and
the architecture guards of the learning package."""

import ast
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import control_plane.agent.adaptive.learning as learning_package
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.gateway_model import GatewayLearnerModel
from control_plane.agent.adaptive.learning.wiring import (
    JOB_NAME,
    QUEUE,
    RunFinishedForLearning,
    bus_publisher,
    register_learner_job,
)
from control_plane.config.settings import EventSettings
from control_plane.events import EventBus, JobRegistry, UnknownJob

ROOT = Path(learning_package.__file__).parent


class FakeLearner:
    def __init__(self):
        self.passes = []

    async def run_pass(self, scope):
        self.passes.append(scope.key)


class TestTheJob:
    def test_it_is_registered_on_its_queue_and_only_runs_where_listed(self):
        registry = JobRegistry()
        register_learner_job(registry, lambda: None)
        assert registry.names() == [JOB_NAME]
        assert EventSettings().queue_urls().get(QUEUE, "missing") != "missing"
        with pytest.raises(UnknownJob):
            JobRegistry().consumers(EventBus(), {QUEUE: "u"}, [JOB_NAME])

    async def test_a_finished_run_reaches_the_learner_for_that_users_scope(self):
        registry, bus, learner = JobRegistry(), EventBus(), FakeLearner()
        register_learner_job(registry, lambda: learner)
        registry._jobs[JOB_NAME].subscribe(bus)
        publish = bus_publisher(bus)
        await publish(Scope("tenant-a", "user-1"), "run-1")
        await publish(Scope("tenant-a"), "run-2")  # tenant scope: no runs, no job
        assert learner.passes == ["tenant-a/user-1"]

    async def test_without_a_learner_the_message_is_ignored(self):
        registry, bus = JobRegistry(), EventBus()
        register_learner_job(registry, lambda: None)
        registry._jobs[JOB_NAME].subscribe(bus)
        await bus.publish(RunFinishedForLearning("t", "u", "r"))

    def test_the_event_round_trips_through_a_queue_message(self):
        event = RunFinishedForLearning("t", "u", "r")
        assert RunFinishedForLearning.matches(event.to_message())
        assert RunFinishedForLearning.from_message(event.to_message()) == event


class FakeGateway:
    def __init__(self):
        self.calls = []

    async def acreate(self, use_case, prompt, **request):
        self.calls.append((use_case, prompt, request))
        usage = SimpleNamespace(
            input_tokens=120,
            output_tokens=30,
            input_tokens_details=SimpleNamespace(cached_tokens=64),
        )
        return SimpleNamespace(output_text=json.dumps({"ok": True}), usage=usage)


class TestTheGatewayModel:
    async def test_a_judgement_is_one_structured_responses_call(self):
        gateway = FakeGateway()
        model = GatewayLearnerModel(gateway)
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
        reply = await model.json(
            purpose="lint", system="be strict", user="the skill", schema=schema
        )
        use_case, prompt, request = gateway.calls[0]
        assert use_case == "pre_call_agent" and prompt.text == "the skill"
        assert prompt.variant == "adaptive_learner:lint"
        assert request["api"] == "responses" and request["instructions"] == "be strict"
        assert request["text"]["format"]["strict"] is True
        assert reply.data == {"ok": True}
        assert (reply.tokens_in, reply.tokens_out, reply.cached_in) == (120, 30, 64)


class TestConfig:
    def test_it_is_off_by_default_and_validated(self):
        from control_plane.agent.adaptive.services import AdaptiveServices

        assert AdaptiveServices.__dataclass_fields__["learning"].default is None
        assert LearningConfig.from_mapping(
            {"prefetch": "hint", "core_names": ["a-b"]}
        ).core_names == ("a-b",)
        with pytest.raises(ValueError):
            LearningConfig.from_mapping({"nope": 1})
        with pytest.raises(ValueError):
            LearningConfig(prefetch="always")
        with pytest.raises(ValueError):
            LearningConfig(core_cap=21)


def imports_of(path):
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


class TestArchitecture:
    def test_the_learning_domain_is_pure(self):
        import sys

        stdlib = set(sys.stdlib_module_names)
        for path in (ROOT / "domain").glob("*.py"):
            for module in imports_of(path):
                top = module.split(".")[0]
                assert (
                    top in stdlib
                    or module.startswith("control_plane.agent.adaptive.domain")
                    or module.startswith("control_plane.agent.adaptive.learning.domain")
                ), (path.name, module)

    def test_no_llm_sdk_no_langchain_no_env_no_client_names(self):
        for path in ROOT.rglob("*.py"):
            text = path.read_text()
            for module in imports_of(path):
                assert module.split(".")[0] not in {
                    "openai",
                    "langchain",
                    "langchain_core",
                    "langchain_openai",
                    "langgraph",
                    "anthropic",
                }, (path, module)
            assert "os.environ" not in text and "getenv" not in text, path
            assert not re.search(r"\b(clienta|gene|clientb|sanofi)\b", text, re.I), path

    def test_no_keyword_or_regex_agent_logic(self):
        """Judgement is the model's: no module of learning matches request or
        answer TEXT with a regex or keyword list (structure checks are fine)."""
        allowed = {"skill.py", "retrieval.py", "citations.py", "digest.py", "watch.py"}
        for path in ROOT.rglob("*.py"):
            if path.name in allowed:
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in {
                    "search",
                    "match",
                    "findall",
                    "sub",
                }:
                    owner = getattr(node.func.value, "id", "")
                    assert owner not in {"re"}, (path.name, node.lineno)

"""Describer (cache, failure, source-written purposes), CatalogLayer (prefetch block, which entities a
turn used, refresh, a source down), the hub, and the turn: the block reaches the model's prompt before
its first round and a finished turn is recorded."""

import asyncio
import zlib
from pathlib import Path

from control_plane.agent.adaptive.catalog import (
    CatalogSearch,
    CatalogSource,
    CatalogSourceProvider,
    Entity,
    Field,
    Relation,
)
from control_plane.agent.adaptive.catalog.describe import Describer
from control_plane.agent.adaptive.catalog.layer import (
    HEADER,
    CatalogLayer,
    successful_call_args,
)
from control_plane.agent.adaptive.learning.ports import (
    Embedder,
    LearnerModel,
    ModelReply,
)
from control_plane.agent.runtime.adaptive_catalog import CatalogHub
from control_plane.tenancy.domain.client_config import CatalogConfig


class WordEmbedder(Embedder):
    model_id = "words-test"

    async def embed(self, texts):
        out = []
        for t in texts:
            v = [0.0] * 64
            for w in t.lower().replace("_", " ").split():
                v[zlib.crc32(w.encode()) % 64] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out


class ScriptedDescriber(LearnerModel):
    """Writes 'purpose of <name>' for every entity it is shown; counts calls."""

    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def json(self, *, purpose, system, user, schema, max_output_tokens=3000):
        self.calls.append(user)
        if self.fail:
            raise RuntimeError("model down")
        names = [line.split(" [")[0].split(".")[-1] for line in user.split("\n\n")]
        return ModelReply(
            {
                "entities": [
                    {
                        "name": n,
                        "purpose": f"purpose of {n}",
                        "questions": [f"q about {n}"] * 3,
                    }
                    for n in names
                ]
            },
            tokens_in=10,
            tokens_out=5,
        )


def ent(name, desc="", cols=("id",), rels=(), source="db"):
    return Entity(
        source, name, desc, [Field(c) for c in cols], [Relation(*r) for r in rels]
    )


def run(c):
    return asyncio.run(c)


class Src(CatalogSource):
    name = "src"

    def __init__(self, entities, fail=False):
        self._e, self.fail, self.reads = entities, fail, 0

    async def entities(self, *, allowed=None):
        self.reads += 1
        if self.fail:
            raise RuntimeError("source down")
        return self._e


# ---- Describer ------------------------------------------------------------------------------
def test_descriptions_are_written_once_and_cached_by_content():
    model, es = ScriptedDescriber(), [ent("hcp", cols=("hcp_id", "tier")), ent("task")]
    d = Describer(model)
    out = run(d.describe(es))
    assert [e.purpose for e in out] == ["purpose of hcp", "purpose of task"] and len(
        out[0].questions
    ) == 3
    run(d.describe(es))
    assert len(model.calls) == 1  # the second pass is all cache
    changed = [ent("hcp", cols=("hcp_id", "tier", "region")), ent("task")]
    run(d.describe(changed))
    assert (
        len(model.calls) == 2 and "db.task" not in model.calls[1]
    )  # only the changed one


def test_a_source_written_purpose_is_never_overwritten_and_a_failed_batch_changes_nothing():
    es = [Entity("db", "hcp", "x", purpose="the source's own words"), ent("task")]
    model = ScriptedDescriber(fail=True)
    out = run(Describer(model).describe(es))
    assert (
        out[0].purpose == "the source's own words"
        and out[1].purpose == ""
        and len(model.calls) == 1
    )
    ok = ScriptedDescriber()
    out = run(Describer(ok).describe(es))
    assert (
        out[0].purpose == "the source's own words"
        and out[1].purpose == "purpose of task"
    )


def test_descriptions_persist_in_a_file_cache(tmp_path: Path):
    from control_plane.agent.adaptive.catalog.describe import DescriptionCache

    path = tmp_path / "d.json"
    run(
        Describer(ScriptedDescriber(), cache=DescriptionCache(path)).describe(
            [ent("hcp")]
        )
    )
    model = ScriptedDescriber()
    out = run(Describer(model, cache=DescriptionCache(path)).describe([ent("hcp")]))
    assert not model.calls and out[0].purpose == "purpose of hcp"


# ---- CatalogLayer ---------------------------------------------------------------------------
def _layer(sources, **kw):
    return CatalogLayer(sources, CatalogSearch(WordEmbedder()), **kw)


def _corpus():
    return [
        ent("hcp", "doctors the rep covers", ("hcp_id", "tier")),
        ent(
            "rx_monthly",
            "monthly prescriptions",
            ("hcp_id", "trx"),
            [("hcp_id", "hcp")],
        ),
        ent("task", "follow ups the rep owes", ("task_id",)),
    ]


def test_prefetch_gives_a_block_of_compact_cards_and_nothing_for_an_empty_request():
    layer = _layer([Src(_corpus())])
    block = run(layer.prefetch("which doctors wrote the most prescriptions"))
    assert (
        block.startswith(HEADER)
        and "db.rx_monthly" in block
        and "joins: hcp_id -> hcp" in block
    )
    assert run(layer.prefetch("   ")) == ""


def test_the_caller_only_sees_what_it_is_allowed_to():
    layer = _layer([Src(_corpus())])
    block = run(layer.prefetch("prescriptions", allowed={"task"}))
    assert "rx_monthly" not in block and "db.task" in block


def test_a_source_that_fails_does_not_blind_the_others_and_the_index_is_reused_until_stale():
    good, bad = Src(_corpus()), Src([], fail=True)
    now = [0.0]
    layer = _layer([bad, good], refresh_seconds=100, clock=lambda: now[0])
    assert "db.task" in run(layer.prefetch("follow ups"))
    run(layer.prefetch("again")), run(layer.prefetch("and again"))
    assert good.reads == 1
    now[0] = 101
    run(layer.prefetch("after the refresh interval"))
    assert good.reads == 2


def test_used_entities_are_whole_identifiers_in_the_call_arguments():
    layer = _layer([Src(_corpus())])
    run(layer.ensure())
    args = [
        {"sql": "select name from hcp join rx_monthly using (hcp_id) where tasks > 1"},
        "subtask",
    ]
    assert layer.used(args) == [
        "db.hcp",
        "db.rx_monthly",
    ]  # 'tasks' and 'subtask' are not 'task'


def _msgs(calls, results):
    ai = {
        "type": "ai",
        "data": {
            "content": "",
            "tool_calls": [{"id": i, "name": "t", "args": a} for i, a in calls],
        },
    }
    tools = [
        {"type": "tool", "data": {"tool_call_id": i, "content": "x", "status": s}}
        for i, s in results
    ]
    return [
        {"type": "human", "data": {"content": "old"}},
        {"type": "human", "data": {"content": "q"}},
        ai,
        *tools,
    ]


def test_only_successful_calls_of_the_last_turn_count():
    msgs = _msgs(
        [
            ("a", {"sql": "select * from task"}),
            ("b", {"sql": "select * from hcp"}),
            ("c", {"sql": "from org"}),
        ],
        [("a", "success"), ("b", "error")],
    )
    assert successful_call_args(msgs) == [
        {"sql": "select * from task"}
    ]  # b failed, c never answered


def test_a_recorded_turn_makes_the_same_question_find_those_entities_first():
    layer = _layer([Src(_corpus())])
    q = "who owes me a callback this week"
    run(layer.ensure())
    assert run(layer.record_turn(q, [{"sql": "select * from task"}])) == ["db.task"]
    first = run(layer.search.search(q, 3, expand=False))[0].entity.name
    assert first == "task"


# ---- Hub ------------------------------------------------------------------------------------
class Provider(CatalogSourceProvider):
    def __init__(self, entities):
        self._e = entities

    def sources(self, tenant_id):
        return [Src(self._e)]

    def visible(self, context):
        return {"task", "hcp"}


def _hub(provider="yes", describe=False):
    cfg = CatalogConfig(enabled=True, describe=describe)
    return CatalogHub(
        cfg,
        provider_for=lambda t: Provider(_corpus()) if provider == "yes" else None,
        search_factory=lambda: CatalogSearch(WordEmbedder()),
        model_factory=ScriptedDescriber,
    )


class Ctx:
    tenant_id = "t"


def test_the_hub_applies_the_providers_visibility_and_never_raises():
    hub = _hub()
    block = run(hub.prefetch(Ctx(), "which doctors wrote the most prescriptions"))
    assert "db.hcp" in block and "rx_monthly" not in block
    assert run(_hub(provider="none").prefetch(Ctx(), "anything")) == ""
    broken = _hub()
    broken._search_factory = lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    assert run(broken.prefetch(Ctx(), "x")) == ""


def test_warming_builds_the_index_so_the_first_request_reads_nothing():
    src = Src(_corpus())
    hub = CatalogHub(
        CatalogConfig(enabled=True, describe=False),
        provider_for=lambda t: type(
            "P", (CatalogSourceProvider,), {"sources": lambda self, t: [src]}
        )(),
        search_factory=lambda: CatalogSearch(WordEmbedder()),
    )
    run(hub.warm("t"))
    assert src.reads == 1
    assert "db.task" in run(hub.prefetch(Ctx(), "follow ups the rep owes"))
    assert src.reads == 1  # served from the warm index


def test_warm_never_raises():
    hub = _hub()
    hub._provider_for = lambda t: (_ for _ in ()).throw(RuntimeError("boom"))
    run(hub.warm("t"))

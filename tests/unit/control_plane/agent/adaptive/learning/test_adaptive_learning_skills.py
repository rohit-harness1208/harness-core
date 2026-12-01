"""Skills: SKILL.md parsing, sections, versions and lifecycle, the event-sourced
store with precedence, retrieval, the frozen index, section loading, prefetch."""

import json

import pytest
from adaptive_learning_support import SCOPE, context, make_services

from control_plane.agent.adaptive.domain.errors import (
    HashMismatch,
    IllegalTransition,
    InvalidRequest,
    NotPermitted,
)
from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.learning.config import LearningConfig
from control_plane.agent.adaptive.learning.domain.skill import (
    TRANSITIONS,
    SkillRecord,
    SkillState,
    SkillVersion,
    parse_sections,
    parse_skill_md,
    render_skill_md,
)
from control_plane.agent.adaptive.learning.layer import (
    SkillLayer,
    SkillSearch,
    core_block,
    handle_skill_op,
)
from control_plane.agent.adaptive.learning.skills import (
    PlatformSkills,
    VisibleSkill,
)
from control_plane.agent.adaptive.learning.testing import HashEmbedder

BODY = (
    "# Account lookup\n\n## When this applies\nLooking up an account by name.\n\n"
    "## Procedure\n1. call crm_search with the exact legal name.\n\n"
    "## Pitfalls\nNever pass a nickname.\n"
)


def version(name="account-lookup", number=1, body=BODY, **kw):
    return SkillVersion(
        name=name,
        number=number,
        description=kw.pop("description", "How to find an account by name."),
        when_to_use=kw.pop("when_to_use", "the user names an account"),
        tags=tuple(kw.pop("tags", ("crm", "accounts"))),
        body=body,
        **kw,
    )


class TestSkillFiles:
    def test_a_skill_md_round_trips(self):
        v = version()
        doc = parse_skill_md(render_skill_md(v))
        assert (doc.name, doc.description, doc.tags) == (
            v.name,
            v.description,
            v.tags,
        )
        assert doc.body == v.body.strip()

    def test_frontmatter_lists_and_unknown_keys(self):
        doc = parse_skill_md(
            "---\nname: x-skill\ndescription: d\ntags:\n  - a\n  - b\nowner: ops\n---\nbody\n"
        )
        assert doc.tags == ("a", "b") and doc.extra == {"owner": "ops"}

    def test_an_unclosed_frontmatter_is_refused(self):
        with pytest.raises(InvalidRequest):
            parse_skill_md("---\nname: x\nbody")

    def test_sections_split_at_the_level_that_repeats_and_ignore_fences(self):
        parsed = parse_sections(BODY)
        assert [s.id for s in parsed.sections] == [
            "when-this-applies",
            "procedure",
            "pitfalls",
        ]
        assert parsed.preamble.startswith("# Account lookup")
        fenced = "## A\n```\n## not a heading\n```\n## B\ntext"
        assert [s.id for s in parse_sections(fenced).sections] == ["a", "b"]

    def test_duplicate_headings_get_distinct_ids(self):
        ids = [s.id for s in parse_sections("## Notes\na\n## Notes\nb").sections]
        assert ids == ["notes", "notes-2"]


class TestVersionsAndLifecycle:
    def test_the_hash_covers_content_and_is_checked(self):
        v = version()
        assert version().hash == v.hash
        assert version(body=BODY + "\nmore").hash != v.hash
        assert version(probes=({"claim": "x", "quote": "y"},)).hash != v.hash
        with pytest.raises(HashMismatch):
            SkillVersion.from_dict({**v.to_dict(), "body": "tampered body"})

    @pytest.mark.parametrize(
        "bad",
        [
            {"name": "Bad_Name"},
            {"description": ""},
            {"body": " "},
            {"description": "x" * 301},
            {"tags": tuple("abcdefghi")},
        ],
    )
    def test_invalid_content_is_refused(self, bad):
        with pytest.raises(Exception):
            fields = dict(
                name="ok-name",
                number=1,
                description="d",
                when_to_use="",
                tags=(),
                body="b",
            )
            fields.update(bad)
            SkillVersion(**fields)

    def test_every_illegal_transition_is_refused(self):
        for src in SkillState:
            for dst in SkillState:
                record = SkillRecord("account-lookup").with_version(version(), "x", {})
                path = {
                    SkillState.CANDIDATE: [],
                    SkillState.NEEDS_REVIEW: [SkillState.NEEDS_REVIEW],
                    SkillState.ACTIVE: [SkillState.ACTIVE],
                    SkillState.REJECTED: [SkillState.REJECTED],
                    SkillState.DEPRECATED: [SkillState.ACTIVE, SkillState.DEPRECATED],
                    SkillState.ARCHIVED: [SkillState.ACTIVE, SkillState.ARCHIVED],
                }[src]
                for step in path:
                    record = record.transition(1, step)
                if dst in TRANSITIONS[src]:
                    record.transition(1, dst)
                else:
                    with pytest.raises(IllegalTransition):
                        record.transition(1, dst)

    def test_only_one_version_is_active(self):
        record = SkillRecord("account-lookup").with_version(version(), "x", {})
        record = record.transition(1, SkillState.ACTIVE)
        record = record.with_version(version(number=2, body=BODY + "x"), "x", {})
        with pytest.raises(IllegalTransition):
            record.transition(2, SkillState.ACTIVE)


@pytest.fixture
def skills(clock, ids, sandbox):
    services = make_services(clock, ids, sandbox)
    return services.learning.skills


async def stage(skills, scope=SCOPE, name="account-lookup", body=BODY, **kw):
    return await skills.propose(
        scope,
        name=name,
        description=kw.pop("description", "How to find an account by name."),
        when_to_use="the user names an account",
        tags=["crm"],
        body=body,
        by=kw.pop("by", "learner"),
        **kw,
    )


class TestTheStore:
    async def test_a_candidate_is_invisible_until_promoted(self, skills):
        v = await stage(skills)
        assert await skills.visible(SCOPE) == {}
        await skills.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        assert (await skills.visible(SCOPE))[v.name].origin == "user"

    async def test_skills_are_events_in_the_hash_chained_log(self, skills):
        v = await stage(skills)
        log = await skills.store.read_log(SCOPE)
        assert [e.type for e in log] == ["skill_version"]
        assert json.loads(log[0].body_json)["hash"] == v.hash

    async def test_identical_content_is_refused_and_a_new_version_supersedes(
        self, skills
    ):
        await stage(skills)
        with pytest.raises(InvalidRequest):
            await stage(skills)
        await skills.move(SCOPE, "account-lookup", 1, SkillState.ACTIVE, by="gate")
        await stage(skills, body=BODY + "\n## More\nx")
        await skills.move(SCOPE, "account-lookup", 2, SkillState.ACTIVE, by="gate")
        record = await skills.record(SCOPE, "account-lookup")
        assert [e.state.value for e in record.entries] == ["deprecated", "active"]

    async def test_precedence_platform_tenant_user(self, clock, ids, sandbox):
        platform = PlatformSkills([version(description="platform one")])
        services = make_services(clock, ids, sandbox, platform=platform)
        s = services.learning.skills
        assert (await s.visible(SCOPE))["account-lookup"].origin == "platform"
        tenant_scope = SCOPE.tenant_scope()
        # tenant skills are written by promotion, not by propose
        s.store  # noqa: B018
        from control_plane.agent.adaptive.domain.events import Actor, Event
        from control_plane.agent.adaptive.learning.domain.events import (
            SkillVersionEvent,
        )

        tv = version(description="tenant one", body=BODY + "\ntenant")
        await s.store.append(
            tenant_scope,
            [
                Event(
                    "t1",
                    SkillVersionEvent(
                        skill=tv.name,
                        version=1,
                        hash=tv.hash,
                        state="candidate",
                        by="admin-1",
                        content=tv.to_dict(),
                    ),
                )
            ],
            actor=Actor("admin"),
        )
        await s.move(tenant_scope, tv.name, 1, SkillState.ACTIVE, by="admin-2")
        assert (await s.visible(SCOPE))["account-lookup"].origin == "tenant"
        v = await stage(s, description="user one", body=BODY + "\nuser")
        await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        assert (await s.visible(SCOPE))[
            "account-lookup"
        ].version.description == "user one"
        # another user of the tenant sees the tenant's, not the first user's
        other = Scope("tenant-a", "user-2")
        assert (await s.visible(other))["account-lookup"].origin == "tenant"

    async def test_learned_skills_cannot_be_written_to_the_tenant_scope(self, skills):
        with pytest.raises(NotPermitted):
            await stage(skills, scope=SCOPE.tenant_scope())

    async def test_user_scopes_are_isolated(self, skills):
        v = await stage(skills)
        await skills.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        assert await skills.visible(Scope("tenant-a", "user-2")) == {}
        assert await skills.visible(Scope("tenant-b", "user-1")) == {}

    async def test_approval_rules(self, skills):
        v = await stage(skills)
        await skills.move(SCOPE, v.name, 1, SkillState.NEEDS_REVIEW, by="gate")
        for who in ("agent", "learner", "gate:promotion-v1", "adaptive"):
            with pytest.raises(NotPermitted):
                await skills.approve(
                    SCOPE, v.name, 1, approver=who, expected_hash=v.hash
                )
        with pytest.raises(NotPermitted):  # the author
            await skills.approve(
                SCOPE, v.name, 1, approver="learner", expected_hash=v.hash
            )
        with pytest.raises(InvalidRequest):  # a stale hash
            await skills.approve(
                SCOPE, v.name, 1, approver="admin-1", expected_hash="0" * 64
            )
        await skills.approve(SCOPE, v.name, 1, approver="admin-1", expected_hash=v.hash)
        assert (await skills.visible(SCOPE))[v.name].version.hash == v.hash

    async def test_outcomes_are_counted_by_code_and_idempotent(self, skills):
        v = await stage(skills)
        await skills.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        for run, ok in (("r1", True), ("r2", False), ("r2", False)):
            await skills.outcome(SCOPE, v.name, v, run_id=run, helpful=ok)
        entry = (await skills.record(SCOPE, v.name)).active_entry
        assert (
            entry.outcomes.used,
            entry.outcomes.helpful,
            entry.outcomes.harmful,
        ) == (
            2,
            1,
            1,
        )

    async def test_platform_skills_load_from_files(self, tmp_path):
        folder = tmp_path / "account-lookup"
        folder.mkdir()
        (folder / "SKILL.md").write_text(render_skill_md(version()))
        platform = PlatformSkills.from_directory(tmp_path)
        assert list(platform.versions) == ["account-lookup"]
        assert PlatformSkills.from_directory(tmp_path / "missing").versions == {}


def visible_of(*versions, origin="user"):
    return {v.name: VisibleSkill(v, origin) for v in versions}


class TestSearch:
    async def test_lexical_ranking_and_filtering_before_ranking(self):
        crm = version("account-lookup")
        cal = version(
            "calendar-booking",
            description="Book a meeting on the calendar.",
            when_to_use="the user wants a meeting",
            tags=("calendar",),
            body="## A\nbook\n## B\nmeeting",
        )
        search = SkillSearch()
        hits = await search.search("find the account by name", visible_of(crm, cal))
        assert hits[0].name == "account-lookup"
        # a filtered skill never takes a slot
        hits = await search.search(
            "find the account by name", visible_of(crm, cal), exclude=["account-lookup"]
        )
        assert [h.name for h in hits] == [] or hits[0].name != "account-lookup"

    async def test_hybrid_uses_embeddings_once_per_card_and_falls_back(self):
        crm, other = (
            version("account-lookup"),
            version(
                "other-skill",
                description="Something else entirely",
                body="## A\nx\n## B\ny",
            ),
        )
        embedder = HashEmbedder()
        search = SkillSearch(embedder)
        skills = visible_of(crm, other)
        await search.search("account name lookup", skills)
        await search.search("another account query", skills)
        assert search.last_mode == "hybrid"
        assert embedder.calls == 3  # cards once, then one query each

        class Broken(HashEmbedder):
            async def embed(self, texts):
                raise RuntimeError("down")

        fallback = SkillSearch(Broken())
        hits = await fallback.search("account name lookup", skills)
        assert fallback.last_mode == "lexical" and hits[0].name == "account-lookup"


async def layer_for(services, ctx=None):
    belt = services.toolbelt(ctx or context())
    return belt.skill_layer


class TestTheLayer:
    async def test_the_core_block_does_not_move_when_skills_are_learned(
        self, clock, ids, sandbox
    ):
        platform = PlatformSkills([version("platform-basics", description="Basics.")])
        services = make_services(clock, ids, sandbox, platform=platform)
        before = await (await layer_for(services)).core_block()
        s = services.learning.skills
        v = await stage(s)
        await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        after = await (await layer_for(services)).core_block()
        assert before == after
        assert "platform-basics" in before and "account-lookup" not in before

    async def test_core_is_capped_and_ordered(self, clock, ids, sandbox):
        platform = PlatformSkills([version(f"skill-{i:02d}") for i in range(30)])
        services = make_services(
            clock,
            ids,
            sandbox,
            platform=platform,
            config=LearningConfig(core_names=("skill-29",), core_cap=20),
        )
        block = core_block(
            await services.learning.skills.visible(SCOPE), services.learning.config
        )
        lines = [ln for ln in block.splitlines() if ln.startswith("- ")]
        assert len(lines) == 20 and lines[0].startswith("- skill-29")

    async def test_search_and_read_through_the_tool_surface(self, clock, ids, sandbox):
        services = make_services(clock, ids, sandbox)
        s = services.learning.skills
        v = await stage(s)
        await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        layer = await layer_for(services)
        found = await handle_skill_op(
            layer, {"op": "search", "query": "account by name"}
        )
        assert found["ok"] and found["skills"][0]["name"] == "account-lookup"
        read = await handle_skill_op(layer, {"op": "read", "name": "account-lookup"})
        assert read["ok"] and "crm_search" in read["content"]
        again = await handle_skill_op(layer, {"op": "read", "name": "account-lookup"})
        assert again["content"] == "" and "already loaded" in again["note"]
        missing = await handle_skill_op(layer, {"op": "read", "name": "nope-skill"})
        assert missing["error"]["code"] == "tool_not_found"
        assert (await handle_skill_op(layer, {"op": "write"}))["ok"] is False

    async def test_long_bodies_load_by_section(self, clock, ids, sandbox):
        services = make_services(
            clock, ids, sandbox, config=LearningConfig(small_body_tokens=20)
        )
        s = services.learning.skills
        v = await stage(s)
        await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        layer = await layer_for(services)
        outline = await handle_skill_op(layer, {"op": "read", "name": "account-lookup"})
        assert "procedure" in outline["sections"] and "content" not in outline
        part = await handle_skill_op(
            layer, {"op": "read", "name": "account-lookup", "sections": ["procedure"]}
        )
        assert "crm_search" in part["content"] and "Pitfalls" not in part["content"]
        bad = await handle_skill_op(
            layer, {"op": "read", "name": "account-lookup", "sections": ["nope"]}
        )
        assert bad["error"]["code"] == "invalid_request"
        again = await handle_skill_op(
            layer, {"op": "read", "name": "account-lookup", "sections": ["procedure"]}
        )
        assert again["content"] == ""

    async def test_prefetch_attaches_only_clear_matches_at_the_end(
        self, clock, ids, sandbox
    ):
        services = make_services(
            clock, ids, sandbox, config=LearningConfig(prefetch="load")
        )
        s = services.learning.skills
        v = await stage(s)
        await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        layer = await layer_for(services)
        block = await layer.prefetch("find the crm account by name")
        assert "account-lookup" in block and "crm_search" in block
        assert (
            await (await layer_for(services)).prefetch("what is the weather in Paris")
            == ""
        )
        assert "account-lookup" in layer.in_context

    async def test_the_body_is_indexed_so_a_request_in_its_words_matches(self):
        v = version(description="Aggregates.", when_to_use="totals", tags=())
        search = SkillSearch()
        hits = await search.search("the Procedure with crm_search", visible_of(v))
        assert hits and hits[0].coverage > 0.3  # words only the body has

    async def test_route_mode_lets_a_model_pick_and_code_keeps_only_offered_names(
        self, clock, ids, sandbox
    ):
        from control_plane.agent.adaptive.learning.testing import ScriptedLearner

        model = ScriptedLearner(
            {"route": {"names": ["account-lookup", "invented-skill"]}}
        )
        services = make_services(
            clock, ids, sandbox, model=model, config=LearningConfig(prefetch="route")
        )
        s = services.learning.skills
        v = await stage(s)
        await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
        # a request that shares no words with the skill is still routed by meaning
        block = await (await layer_for(services)).prefetch("Delphi Q3 revenue please")
        assert "account-lookup" in block and "invented-skill" not in block
        assert "crm_search" in block  # the body of a routed skill is loaded
        assert model.count("route") == 1
        none = ScriptedLearner({"route": {"names": []}})
        services = make_services(
            clock, ids, sandbox, model=none, config=LearningConfig(prefetch="route")
        )
        v = await stage(services.learning.skills)
        await services.learning.skills.move(
            SCOPE, v.name, 1, SkillState.ACTIVE, by="gate"
        )
        assert await (await layer_for(services)).prefetch("anything") == ""

    async def test_a_failing_router_means_no_prefetch_not_a_failed_turn(
        self, clock, ids, sandbox
    ):
        from control_plane.agent.adaptive.learning.testing import ScriptedLearner

        class Down(ScriptedLearner):
            async def json(self, **kwargs):
                raise RuntimeError("model down")

        services = make_services(
            clock, ids, sandbox, model=Down({}), config=LearningConfig(prefetch="route")
        )
        v = await stage(services.learning.skills)
        await services.learning.skills.move(
            SCOPE, v.name, 1, SkillState.ACTIVE, by="gate"
        )
        assert await (await layer_for(services)).prefetch("find the crm account") == ""

    async def test_hint_mode_offers_the_best_matches_by_rank_without_bodies(
        self, clock, ids, sandbox
    ):
        services = make_services(
            clock, ids, sandbox, config=LearningConfig(prefetch="hint")
        )
        v = await stage(services.learning.skills)
        await services.learning.skills.move(
            SCOPE, v.name, 1, SkillState.ACTIVE, by="gate"
        )
        layer = await layer_for(services)
        block = await layer.prefetch("account")
        assert "account-lookup" in block and "crm_search" not in block
        # a description is not a use: nothing is in context until the agent reads it
        assert layer.in_context == {}
        assert not [
            e for e in await services.store.read_log(SCOPE) if e.type == "skill_loaded"
        ]
        await handle_skill_op(layer, {"op": "read", "name": "account-lookup"})
        assert "account-lookup" in layer.in_context

    async def test_prefetch_can_be_off_or_hint_only(self, clock, ids, sandbox):
        for mode, has_body in (("off", False), ("hint", False), ("load", True)):
            services = make_services(
                clock, ids, sandbox, config=LearningConfig(prefetch=mode)
            )
            s = services.learning.skills
            if not (await s.record(SCOPE, "account-lookup")):
                v = await stage(s)
                await s.move(SCOPE, v.name, 1, SkillState.ACTIVE, by="gate")
            block = await (await layer_for(services)).prefetch(
                "find the crm account by name"
            )
            assert (mode == "off") == (block == "")
            assert ("crm_search" in block) == has_body

    async def test_skill_layer_class_is_importable(self):
        assert SkillLayer

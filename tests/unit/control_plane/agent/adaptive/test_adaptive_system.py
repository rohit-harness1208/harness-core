"""The small ports' default adapters: clocks, ids, approvals (one-shot, bound to
the payload hash, monotonic expiry), artifacts, scrubber, and the test seams."""

import pytest

from control_plane.agent.adaptive.domain.scope import Scope
from control_plane.agent.adaptive.ports import ApprovalRequest, ArtifactRef
from control_plane.agent.adaptive.system import (
    DenyAllApprover,
    ExactValueScrubber,
    InMemoryApprovalStore,
    InMemoryArtifactStore,
    NullMeter,
    SystemClock,
    UuidIds,
    payload_hash,
)
from control_plane.agent.adaptive.testing import FakeClock, SequentialIds


def test_real_clock_and_ids():
    clock = SystemClock()
    assert clock.now_ms() > 1_600_000_000_000 and clock.monotonic_ms() >= 0
    assert UuidIds().new_id() != UuidIds().new_id()
    assert NullMeter().record("x", 1.0, a="b") is None


def test_fake_clock_wall_can_step_back_but_monotonic_cannot():
    clock = FakeClock(start_ms=1000, step=1)
    assert clock.now_ms() == 1001
    clock.set_wall(10)
    assert clock.now_ms() == 11
    clock.advance(500)
    assert clock.monotonic_ms() == 500


async def test_deny_all_approver_says_why():
    request = ApprovalRequest(Scope("t", "u"), "abc_tool", "h" * 64, ("io.mediated",))
    decision = await DenyAllApprover().decide(request)
    assert not decision.approved and "not enabled" in decision.reason


def test_payload_hash_is_canonical():
    assert payload_hash("t", {"a": 1, "b": 2}) == payload_hash("t", {"b": 2, "a": 1})
    assert payload_hash("t", {"a": 1}) != payload_hash("u", {"a": 1})
    assert payload_hash("t", {"a": 1}) != payload_hash("t", {"a": 2})


class TestApprovals:
    def make(self):
        clock = FakeClock()
        return clock, InMemoryApprovalStore(clock, SequentialIds("ap"), ttl_ms=1000)

    async def test_one_approval_per_call_not_per_payload(self):
        _, store = self.make()
        a = await store.request("call-1", "send", {"to": "x"})
        b = await store.request("call-2", "send", {"to": "x"})
        assert a != b

    async def test_approve_then_claim_once_with_the_stored_args(self):
        _, store = self.make()
        approval = await store.request("c1", "send", {"to": "x"})
        await store.resolve(approval, True, "alice-admin")
        claimed = await store.claim(approval, payload_hash("send", {"to": "x"}))
        assert claimed.ok and claimed.args == {"to": "x"}
        again = await store.claim(approval, payload_hash("send", {"to": "x"}))
        assert not again.ok and "claimed" in again.reason  # one shot

    async def test_a_different_payload_is_refused(self):
        _, store = self.make()
        approval = await store.request("c1", "send", {"to": "x"})
        await store.resolve(approval, True, "alice-admin")
        claimed = await store.claim(approval, payload_hash("send", {"to": "attacker"}))
        assert not claimed.ok and "does not match" in claimed.reason

    async def test_unapproved_denied_and_unknown(self):
        _, store = self.make()
        pending = await store.request("c1", "send", {})
        assert (
            "pending" in (await store.claim(pending, payload_hash("send", {}))).reason
        )
        denied = await store.request("c2", "send", {})
        await store.resolve(denied, False, "alice-admin")
        assert "denied" in (await store.claim(denied, payload_hash("send", {}))).reason
        assert "unknown" in (await store.claim("nope", "h")).reason
        with pytest.raises(KeyError):
            await store.resolve("nope", True, "alice-admin")
        with pytest.raises(KeyError):
            await store.resolve(denied, True, "alice-admin")  # already resolved

    @pytest.mark.parametrize("who", ["agent", "harness", "learner", ""])
    async def test_the_agent_cannot_approve(self, who):
        _, store = self.make()
        approval = await store.request("c1", "send", {})
        with pytest.raises(PermissionError):
            await store.resolve(approval, True, who)

    async def test_expiry_follows_the_monotonic_clock_only(self):
        clock, store = self.make()
        approval = await store.request("c1", "send", {})
        clock.set_wall(0)  # the wall clock stepping back must not extend life
        clock.advance(1001)
        with pytest.raises(TimeoutError):
            await store.resolve(approval, True, "alice-admin")
        late = await store.request("c2", "send", {})
        await store.resolve(late, True, "alice-admin")
        clock.advance(1001)
        assert "expired" in (await store.claim(late, payload_hash("send", {}))).reason

    async def test_wall_clock_stepping_back_does_not_revive_an_expired_approval(self):
        clock, store = self.make()
        approval = await store.request("c1", "send", {})
        clock.advance(2000)
        clock.set_wall(1)  # back in time
        with pytest.raises(TimeoutError):
            await store.resolve(approval, True, "alice-admin")


async def test_artifacts_are_content_addressed():
    store = InMemoryArtifactStore()
    ref = await store.put("hello")
    assert ref == await store.put("hello") and ref.size == 5
    assert await store.get(ref) == "hello"
    assert str(ref).startswith("artifact:") and isinstance(ref, ArtifactRef)


def test_exact_value_scrubber_only_touches_registered_values():
    scrubber = ExactValueScrubber(("hunter2-secret", "abc"))
    assert (
        scrubber.scrub("pw=hunter2-secret, abc") == "pw=[redacted], abc"
    )  # too short to register
    assert ExactValueScrubber().scrub("anything") == "anything"

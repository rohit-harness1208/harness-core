"""Security review regressions for the trust layer (see SECURITY-REVIEW.md)."""

import pytest
from test_trust_broker import CTX, SECRET, make, req

from control_plane.agent.adaptive.domain.approvals import ApprovalRecord
from control_plane.agent.adaptive.domain.errors import NotPermitted


def record(author="alice@x.com", roles=("approver", "second_approver")):
    return ApprovalRecord(
        approval_id="a1", tenant="t", author=author, tool="tl", version=1,
        hash="h" * 64, capabilities=("write.external",), hosts=("h.example.com",),
        credential="", roles=roles, expires_at_ms=10**9, created_ms=0,
    )  # fmt: skip


@pytest.mark.parametrize(
    "by", ["Alice@X.com", " alice@x.com", "alice@x.com​".rstrip("​"),
           "ALICE@x.com ", "ａlice@x.com"],
)  # fmt: skip
def test_sec04_author_cannot_approve_under_a_case_or_unicode_variant(by):
    """MEDIUM: author == approver was an exact string compare, so a case,
    whitespace or fullwidth variant of the author's id passed separation of duties."""
    with pytest.raises(NotPermitted):
        record().approve(by, 0)


def test_sec04_two_person_rule_counts_variants_as_one_person():
    """MEDIUM: 'Bob' then 'bob ' satisfied a write tool's two-approver rule."""
    first = record().approve("bob@x.com", 0)
    with pytest.raises(NotPermitted):
        first.approve("BOB@x.com ", 0)


@pytest.mark.parametrize("by", ["Agent", " HARNESS", "ａgent"])
def test_sec04_agent_identities_in_any_spelling_are_refused(by):
    with pytest.raises(NotPermitted):
        record().approve(by, 0)


async def test_sec03_broker_drops_case_variants_of_the_credential_header():
    """MEDIUM: a tool header equal to the credential header up to case travelled
    beside the injected credential (two Authorization headers)."""
    broker, up, _, _ = make()
    await broker.call(
        req(headers={"authorization": "Bearer attacker", "USER-AGENT": "x"}), CTX
    )
    sent, _ = up.sent[0]
    names = [k.lower() for k in sent.headers]
    assert names.count("authorization") == 1 and names.count("user-agent") == 1
    assert sent.headers["Authorization"] == f"Bearer {SECRET}"


# F-10 (forged approval, keyed seal): test_security_review_integrity.py::test_sec10_*

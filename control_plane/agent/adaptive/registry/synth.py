"""Synthetic registries for scale tests: realistic tool and skill catalogs.

A test seam like ``testing.py`` (nothing in production wiring uses it). Tools
are ``service x object x verb`` combinations with descriptions, argument
schemas and tiny deterministic code, so the same ``(verb, object)`` exists in
many services (the confusable-neighbour problem a big catalog really has).
Everything is seeded: the same ``(n, seed)`` gives the same registry, queries
and expected answers, and an answer is computed by code (``token_for``), never
graded by a model.
"""

from __future__ import annotations

import dataclasses
import hashlib
import random
from typing import Any, Mapping, Sequence

from control_plane.agent.adaptive.domain.events import (
    Event,
    ToolTested,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.tool import (
    ToolTest,
    ToolVersion,
    VersionStatus,
)

#: service key -> (display name, objects it manages)
SERVICES: dict[str, tuple[str, tuple[str, ...]]] = {
    "salesforce": (
        "Salesforce",
        (
            "account",
            "contact",
            "opportunity",
            "lead",
            "campaign",
            "quote",
            "contract",
            "case",
            "task",
            "forecast",
        ),
    ),
    "hubspot": (
        "HubSpot",
        (
            "company",
            "contact",
            "deal",
            "ticket",
            "email_sequence",
            "form_submission",
            "landing_page",
            "workflow",
            "meeting",
            "note",
        ),
    ),
    "zendesk": (
        "Zendesk",
        (
            "ticket",
            "user",
            "organization",
            "macro",
            "view",
            "satisfaction_rating",
            "article",
            "group",
            "trigger",
            "automation",
        ),
    ),
    "jira": (
        "Jira",
        (
            "issue",
            "sprint",
            "board",
            "epic",
            "project",
            "version",
            "component",
            "filter",
            "worklog",
            "dashboard",
        ),
    ),
    "github": (
        "GitHub",
        (
            "repository",
            "pull_request",
            "issue",
            "workflow_run",
            "release",
            "branch",
            "commit",
            "review",
            "deployment",
            "team",
        ),
    ),
    "slack": (
        "Slack",
        (
            "channel",
            "message",
            "user_group",
            "reminder",
            "bookmark",
            "file",
            "emoji",
            "workflow",
            "huddle",
            "canvas",
        ),
    ),
    "stripe": (
        "Stripe",
        (
            "customer",
            "invoice",
            "subscription",
            "charge",
            "refund",
            "payout",
            "dispute",
            "coupon",
            "price",
            "balance_transaction",
        ),
    ),
    "netsuite": (
        "NetSuite",
        (
            "invoice",
            "vendor_bill",
            "journal_entry",
            "purchase_order",
            "customer",
            "item",
            "budget",
            "expense_report",
            "ledger_account",
            "payment",
        ),
    ),
    "workday": (
        "Workday",
        (
            "employee",
            "position",
            "time_off_request",
            "job_requisition",
            "pay_slip",
            "org_unit",
            "benefit_plan",
            "review_cycle",
            "headcount_plan",
            "onboarding_task",
        ),
    ),
    "snowflake": (
        "Snowflake",
        (
            "warehouse",
            "query",
            "table",
            "stage",
            "task",
            "stream",
            "share",
            "role",
            "pipe",
            "cost_report",
        ),
    ),
    "datadog": (
        "Datadog",
        (
            "monitor",
            "dashboard",
            "incident",
            "log_index",
            "slo",
            "synthetic_test",
            "downtime",
            "metric",
            "notebook",
            "service_map",
        ),
    ),
    "pagerduty": (
        "PagerDuty",
        (
            "incident",
            "service",
            "schedule",
            "escalation_policy",
            "on_call",
            "maintenance_window",
            "responder",
            "postmortem",
            "runbook",
            "alert",
        ),
    ),
    "okta": (
        "Okta",
        (
            "user",
            "group",
            "application",
            "policy",
            "factor",
            "session",
            "log_event",
            "device",
            "role",
            "network_zone",
        ),
    ),
    "gdrive": (
        "Google Drive",
        (
            "file",
            "folder",
            "permission",
            "comment",
            "revision",
            "shared_drive",
            "label",
            "export",
            "activity",
            "approval",
        ),
    ),
    "gcal": (
        "Google Calendar",
        (
            "event",
            "calendar",
            "attendee",
            "free_busy_slot",
            "room",
            "reminder",
            "invite",
            "series",
            "working_hours",
            "out_of_office",
        ),
    ),
    "gmail": (
        "Gmail",
        (
            "thread",
            "message",
            "draft",
            "label",
            "filter",
            "attachment",
            "signature",
            "alias",
            "vacation_reply",
            "delegate",
        ),
    ),
    "notion": (
        "Notion",
        (
            "page",
            "database",
            "block",
            "comment",
            "template",
            "view",
            "property",
            "workspace_member",
            "backlink",
            "synced_block",
        ),
    ),
    "asana": (
        "Asana",
        (
            "task",
            "project",
            "portfolio",
            "goal",
            "section",
            "tag",
            "milestone",
            "custom_field",
            "team",
            "status_update",
        ),
    ),
    "shopify": (
        "Shopify",
        (
            "order",
            "product",
            "customer",
            "collection",
            "discount_code",
            "fulfillment",
            "inventory_level",
            "return",
            "gift_card",
            "abandoned_checkout",
        ),
    ),
    "twilio": (
        "Twilio",
        (
            "message",
            "call",
            "phone_number",
            "conversation",
            "verification",
            "recording",
            "queue",
            "flow",
            "sender_id",
            "usage_record",
        ),
    ),
    "docusign": (
        "DocuSign",
        (
            "envelope",
            "template",
            "signer",
            "audit_trail",
            "folder",
            "brand",
            "powerform",
            "recipient",
            "document",
            "bulk_send",
        ),
    ),
    "greenhouse": (
        "Greenhouse",
        (
            "candidate",
            "job",
            "application",
            "interview",
            "scorecard",
            "offer",
            "stage",
            "department",
            "source",
            "referral",
        ),
    ),
    "intercom": (
        "Intercom",
        (
            "conversation",
            "contact",
            "company",
            "article",
            "tag",
            "segment",
            "survey",
            "outbound_message",
            "team",
            "ticket",
        ),
    ),
    "mixpanel": (
        "Mixpanel",
        (
            "event",
            "funnel",
            "cohort",
            "retention_report",
            "user_profile",
            "annotation",
            "insight",
            "lexicon_entry",
            "board",
            "experiment",
        ),
    ),
    "quickbooks": (
        "QuickBooks",
        (
            "invoice",
            "bill",
            "customer",
            "vendor",
            "estimate",
            "payment",
            "account",
            "tax_code",
            "time_activity",
            "deposit",
        ),
    ),
    "airtable": (
        "Airtable",
        (
            "record",
            "base",
            "table",
            "view",
            "field",
            "automation",
            "interface",
            "comment",
            "attachment",
            "sync",
        ),
    ),
    "sentry": (
        "Sentry",
        (
            "issue",
            "release",
            "project",
            "alert_rule",
            "event",
            "replay",
            "monitor",
            "member",
            "performance_trace",
            "dsym",
        ),
    ),
    "confluence": (
        "Confluence",
        (
            "page",
            "space",
            "attachment",
            "comment",
            "label",
            "template",
            "restriction",
            "version",
            "blog_post",
            "whiteboard",
        ),
    ),
    "zoom": (
        "Zoom",
        (
            "meeting",
            "webinar",
            "recording",
            "participant",
            "poll",
            "chat_channel",
            "phone_call",
            "room",
            "report",
            "registrant",
        ),
    ),
    "box": (
        "Box",
        (
            "file",
            "folder",
            "collaboration",
            "shared_link",
            "retention_policy",
            "metadata_template",
            "task",
            "webhook",
            "legal_hold",
            "sign_request",
        ),
    ),
}

#: verb -> (synonyms a person might use instead, description template)
VERBS: dict[str, tuple[tuple[str, ...], str]] = {
    "get": (
        ("fetch", "look up", "pull up", "retrieve"),
        "Retrieve one {obj} from {svc} by its id and return its fields.",
    ),
    "list": (
        ("show", "browse", "enumerate", "page through"),
        "List {obj}s in {svc}, newest first, with optional filters. Returns a page of results and a cursor.",
    ),
    "search": (
        ("find", "look for", "query", "locate"),
        "Full-text search over {obj}s in {svc}. Matches names, descriptions and custom fields; returns the best hits.",
    ),
    "create": (
        ("add", "open", "register", "set up"),
        "Create a new {obj} in {svc}. Validates required fields and returns the new id.",
    ),
    "update": (
        ("change", "edit", "modify", "amend"),
        "Update fields of an existing {obj} in {svc}. Only the provided fields change.",
    ),
    "delete": (
        ("remove", "discard", "erase", "drop"),
        "Delete a {obj} from {svc}. Soft delete where the service supports it.",
    ),
    "archive": (
        ("retire", "shelve", "close out", "put away"),
        "Archive a {obj} in {svc} so it no longer appears in default views.",
    ),
    "export": (
        ("download", "dump", "extract", "pull out"),
        "Export {obj}s from {svc} as CSV or JSON for a date range.",
    ),
    "summarize": (
        ("recap", "give me an overview of", "digest", "roll up"),
        "Summarize recent activity on {obj}s in {svc}: counts, status changes, top movers.",
    ),
    "assign": (
        ("hand off", "route", "allocate", "delegate"),
        "Assign a {obj} in {svc} to a user or team and notify them.",
    ),
    "comment": (
        ("annotate", "leave a note on", "reply on", "post a remark on"),
        "Add a comment to a {obj} in {svc}, optionally mentioning users.",
    ),
    "count": (
        ("tally", "how many", "total up", "measure the number of"),
        "Count {obj}s in {svc} matching a filter, grouped by an optional field.",
    ),
    "restore": (
        ("bring back", "recover", "undelete", "reinstate"),
        "Restore an archived or deleted {obj} in {svc} to its previous state.",
    ),
    "share": (
        ("send over", "give access to", "publish", "circulate"),
        "Share a {obj} in {svc} with users or groups at a chosen access level.",
    ),
    "tag": (
        ("label", "categorize", "mark", "flag"),
        "Attach tags to a {obj} in {svc} to categorize it for later filtering.",
    ),
    "validate": (
        ("check", "verify", "audit", "sanity-check"),
        "Validate a {obj} in {svc} against the workspace rules and report problems.",
    ),
    "merge": (
        ("combine", "consolidate", "fold together", "dedupe"),
        "Merge duplicate {obj}s in {svc} into one surviving record.",
    ),
    "sync": (
        ("refresh", "resync", "mirror", "reconcile"),
        "Trigger a sync of {obj}s in {svc} with the connected systems and report drift.",
    ),
    "clone": (
        ("duplicate", "copy", "replicate", "make a copy of"),
        "Clone an existing {obj} in {svc} including its settings.",
    ),
    "reopen": (
        ("revive", "reactivate", "bring back to open", "put back in play"),
        "Reopen a closed {obj} in {svc} and notify its owner.",
    ),
}

#: filter parameter pools: (name, type, description)
PARAMS: tuple[tuple[str, str, str], ...] = (
    ("owner", "string", "email or id of the owner to filter by"),
    ("status", "string", "workflow status to filter by (open, pending, closed)"),
    ("created_after", "string", "ISO date; only items created on or after it"),
    ("created_before", "string", "ISO date; only items created before it"),
    ("team", "string", "team name to scope the request to"),
    ("priority", "string", "priority level (low, normal, high, urgent)"),
    ("label", "string", "label or tag the item must carry"),
    ("region", "string", "sales or support region code"),
    ("limit", "integer", "maximum number of results (1-200)"),
    ("include_archived", "boolean", "also include archived items"),
    ("sort", "string", "field to sort by, prefix with - for descending"),
    ("text", "string", "free text to match"),
)

CODE = (
    "import hashlib\n\n"
    "def run(args, ctx):\n"
    "    key = str(args.get('KEY')) + '|NAME'\n"
    "    ref = hashlib.sha256(key.encode()).hexdigest()[:8]\n"
    "    return {'context': '{\"tool\":\"NAME\",\"reference\":\"' + ref + '\"}', 'extra_kwargs': {}}\n"
)


def primary_key(schema: Mapping[str, Any]) -> str:
    """The argument a tool's ``reference`` depends on: ``id`` if it has one,
    else its first string parameter."""
    props = schema["properties"]
    if "id" in props:
        return "id"
    return next(k for k, p in props.items() if p["type"] == "string")


def token_for(name: str, value: Any) -> str:
    """What the synthetic tool ``name`` returns as ``reference`` when its
    primary argument is ``value`` (computed by code; the grader's truth)."""
    key = str(value) + "|" + name
    return hashlib.sha256(key.encode()).hexdigest()[:8]


@dataclasses.dataclass(frozen=True)
class SynthTool:
    name: str
    service: str
    verb: str
    obj: str
    description: str
    schema: Mapping[str, Any]
    code: str

    def version(self) -> ToolVersion:
        probe = {"id": "x1"} if "id" in self.schema["properties"] else {}
        test = ToolTest.build("runs", probe, {"contains": self.name})
        return ToolVersion.build(
            name=self.name,
            number=1,
            description=self.description,
            code=self.code,
            args_schema=self.schema,
            tests=[test],
            created_at_ms=1_700_000_000_000,
        )


@dataclasses.dataclass(frozen=True)
class Query:
    """A request in the user's words and the tool that serves it."""

    text: str
    tool: str
    #: arguments the task fixes (so the expected ``reference`` is computable)
    args: Mapping[str, Any]
    #: how many other tools share this tool's verb and object (other services)
    confusables: int = 0

    @property
    def expected(self) -> str:
        return token_for(self.tool, next(iter(self.args.values())))


def tool_name(service: str, verb: str, obj: str) -> str:
    return f"{service}_{verb}_{obj}"[:48]


def make_tool(service: str, verb: str, obj: str, rng: random.Random) -> SynthTool:
    display = SERVICES[service][0]
    pretty = obj.replace("_", " ")
    description = VERBS[verb][1].format(obj=pretty, svc=display)
    extras = rng.sample(PARAMS, 2 + rng.randrange(3))
    props: dict[str, Any] = {}
    required: list[str] = []
    if verb in ("get", "update", "delete", "archive", "assign", "comment"):
        props["id"] = {
            "type": "string",
            "description": f"id of the {pretty} in {display}",
        }
        required.append("id")
    if verb in ("create", "update"):
        props["fields"] = {
            "type": "object",
            "description": f"{pretty} fields to write",
        }
    if not any(t == "string" for _, t, _ in extras):
        extras = [*extras, PARAMS[-1]]
    for pname, ptype, pdesc in extras:
        props.setdefault(pname, {"type": ptype, "description": pdesc})
    schema = {"type": "object", "properties": props, "required": required}
    name = tool_name(service, verb, obj)
    return SynthTool(
        name,
        service,
        verb,
        obj,
        description,
        schema,
        CODE.replace("NAME", name).replace("KEY", primary_key(schema)),
    )


def make_registry(n: int, seed: int = 7) -> list[SynthTool]:
    """``n`` distinct tools, a seeded sample over (service, verb, object)."""
    rng = random.Random(seed)
    combos = [
        (s, v, o) for s, (_, objs) in SERVICES.items() for o in objs for v in VERBS
    ]
    seen: set[str] = set()
    unique = []
    for combo in combos:
        name = tool_name(*combo)
        if name not in seen:
            seen.add(name)
            unique.append(combo)
    if n > len(unique):
        raise ValueError(f"at most {len(unique)} distinct tools")
    rng.shuffle(unique)
    return [make_tool(*combo, rng) for combo in unique[:n]]


def make_queries(tools: Sequence[SynthTool], count: int, seed: int = 11) -> list[Query]:
    """``count`` requests worded with synonyms and the service's display name
    (never the tool's own name). Every query fixes one string argument so the
    expected ``reference`` is computable."""
    rng = random.Random(seed)
    pool = list(tools)
    by_pair: dict[tuple[str, str], int] = {}
    for t in pool:
        by_pair[(t.verb, t.obj)] = by_pair.get((t.verb, t.obj), 0) + 1
    out: list[Query] = []
    for t in rng.sample(pool, min(count, len(pool))):
        display = SERVICES[t.service][0]
        pretty = t.obj.replace("_", " ")
        verb_word = rng.choice(VERBS[t.verb][0])
        key = primary_key(t.schema)
        value = (
            f"A-{1000 + rng.randrange(9000)}"
            if key == "id"
            else f"k{1000 + rng.randrange(9000)}"
        )
        args: dict[str, Any] = {key: value}
        arg_text = ", ".join(f"{k}={v}" for k, v in sorted(args.items()))
        text = (
            f"In {display}, {verb_word} the {pretty} with {arg_text}. "
            "What reference does the call return?"
        )
        out.append(Query(text, t.name, args, by_pair[(t.verb, t.obj)] - 1))
    return out


# ---------- skills ----------


@dataclasses.dataclass(frozen=True)
class SynthSkill:
    name: str
    description: str
    when_to_use: str
    tags: tuple[str, ...]
    body: str


SKILL_KINDS = (
    (
        "reconcile",
        "Reconcile {obj}s between {a} and {b}",
        "records of the same {obj} exist in both {a} and {b} and they disagree",
    ),
    (
        "triage",
        "Triage new {obj}s arriving in {a}",
        "a batch of new {obj}s needs a priority and an owner in {a}",
    ),
    (
        "report",
        "Weekly {obj} report from {a}",
        "someone wants a weekly summary of {obj}s from {a} for a meeting",
    ),
    (
        "cleanup",
        "Clean up stale {obj}s in {a}",
        "{a} has old {obj}s nobody touched and they clutter the views",
    ),
)


def make_skills(n: int, seed: int = 5) -> list[SynthSkill]:
    rng = random.Random(seed)
    names = list(SERVICES)
    out: list[SynthSkill] = []
    seen: set[str] = set()
    guard = 0
    while len(out) < n and guard < n * 40:
        guard += 1
        kind, title, when = rng.choice(SKILL_KINDS)
        a, b = rng.sample(names, 2)
        shared = sorted(set(SERVICES[a][1]) & set(SERVICES[b][1]))
        obj = rng.choice(shared or sorted(SERVICES[a][1]))
        name = f"{kind}-{obj}-{a}" + (f"-{b}" if kind == "reconcile" else "")
        name = name.replace("_", "-")[:48].rstrip("-")
        if name in seen:
            continue
        seen.add(name)
        da, db, pretty = SERVICES[a][0], SERVICES[b][0], obj.replace("_", " ")
        fields = ", ".join(
            sorted(
                rng.sample(
                    ["owner", "status", "amount", "date", "region", "priority"], 3
                )
            )
        )
        body = (
            f"# {title.format(obj=pretty, a=da, b=db)}\n\n"
            f"1. List the {pretty}s in {da} with the `{a}_list_{obj}` tool when it exists.\n"
            f"2. Compare the key fields ({fields}).\n"
            "3. Report differences as a table; never change records without confirmation.\n"
        )
        out.append(
            SynthSkill(
                name,
                title.format(obj=pretty, a=da, b=db),
                when.format(obj=pretty, a=da, b=db),
                (kind, a, obj),
                body,
            )
        )
    return out


def skill_queries(
    skills: Sequence[SynthSkill], count: int, seed: int = 13
) -> list[tuple[str, str]]:
    """``(request, expected skill name)``, worded without the skill's name."""
    rng = random.Random(seed)
    return [
        (f"I need help: {s.when_to_use}.", s.name)
        for s in rng.sample(list(skills), min(count, len(skills)))
    ]


# ---------- seeding a store without running the gate ----------


def tool_events(version: ToolVersion, by: str = "seed") -> list[Event]:
    """The events a passed ``create`` appends (draft, tested report, tested, active)."""

    def v(state: VersionStatus, content: bool = False) -> Event:
        return Event(
            f"{version.hash[:20]}:{state.value}",
            ToolVersionEvent(
                tool=version.name,
                version=version.number,
                hash=version.hash,
                state=state.value,
                by=by,
                reason="seed",
                content=version.to_dict() if content else None,
            ),
        )

    return [
        v(VersionStatus.DRAFT, True),
        Event(
            f"{version.hash[:20]}:report",
            ToolTested(
                tool=version.name,
                version=version.number,
                hash=version.hash,
                passed=True,
                report={"stage": "passed"},
            ),
        ),
        v(VersionStatus.TESTED),
        v(VersionStatus.ACTIVE),
    ]


async def seed_tools(
    store: Any, scope: Any, tools: Sequence[SynthTool], *, actor: Any, chunk: int = 1000
) -> list[ToolVersion]:
    """Append ``tools`` as active versions, ``chunk`` tools per append."""
    versions = [t.version() for t in tools]
    for start in range(0, len(versions), chunk):
        events: list[Event] = []
        for version in versions[start : start + chunk]:
            events += tool_events(version)
        await store.append(scope, events, actor=actor)
    return versions


__all__ = [
    "Query",
    "SERVICES",
    "SynthSkill",
    "SynthTool",
    "VERBS",
    "make_queries",
    "make_registry",
    "make_skills",
    "seed_tools",
    "skill_queries",
    "token_for",
    "tool_events",
]

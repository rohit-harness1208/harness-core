"""The grant table. The broker authorises from this table, never from claims in
a token (ported from harness-next ``obo-grants.ts``).

Invariant: a child grant is never wider than its parent (scopes, hosts,
methods, budget, expiry, depth); its principal and connector equal the
parent's; it is usable only while every ancestor is. A state other than
``active`` cascades down; ``revoked`` is terminal.

Durability (``streams``): one keyed, hash-chained stream per grant TREE (a root
and its descendants), one entry per change (``root_minted``, ``child_minted``,
``charged``, ``state``). The in-memory table is a cache of the streams.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Optional

from control_plane.agent.adaptive.ports import Clock, IdGen
from control_plane.agent.adaptive.trust.obo.streams import (
    TREE,
    Owner,
    StreamRace,
    StreamStore,
)
from control_plane.agent.adaptive.trust.obo.types import (
    AttenuationError,
    AuthMode,
    Grant,
    GrantChange,
    GrantLimits,
    GrantState,
    OboActor,
    OboError,
    OboPrincipal,
)

_RETRIES = 8


def host_covered(child: str, parent: str) -> bool:
    c, p = child.lower(), parent.lower()
    if c == p:
        return True
    if p.startswith("*."):
        suffix = p[1:]
        cs = c[1:] if c.startswith("*.") else c
        return cs.endswith(suffix) and cs != suffix[1:]
    return False


def host_allowed(host: str, patterns: frozenset[str]) -> bool:
    name = host.lower()
    bare = name.rsplit(":", 1)[0] if name.count(":") == 1 else name
    return any(
        host_covered(name, p) or host_covered(bare, p)
        for p in (x.lower() for x in patterns)
    )


class _Stale(Exception):
    """The tree changed under us (another process); it was reloaded: retry."""


def root_id_of(grant_id: str) -> str:
    """A child grant's id is ``<root id>~<own id>``, so any grant's tree is
    known from its id alone (the durable store keeps one stream per tree)."""
    return grant_id.split("~", 1)[0]


def _fold(grants: dict[str, Grant], kind: str, body: dict[str, Any]) -> None:
    """One stream entry applied to a tree: the single definition of what an
    entry means (a reload folds the whole stream)."""
    if kind in ("root_minted", "child_minted"):
        g = Grant.from_dict(body["grant"])
        grants[g.id] = g
    elif kind == "charged":
        for gid in body["ids"]:
            if gid in grants:
                grants[gid].used += 1
    elif kind == "state":
        to = GrantState(body["to"])
        for gid in body["targets"]:
            g = grants.get(gid)
            if g is not None and g.state is not GrantState.REVOKED:
                g.state, g.state_reason = to, body["reason"]


class GrantStore:
    """In memory by default; with ``streams`` every change is one entry in the
    tree's stream and the table is a cache that is reloaded whenever the stream
    moved (a revocation in another process is seen by the next read). A change
    commits with a compare-and-swap on the tree's sequence number, so budgets
    and state changes are exact across processes: the loser reloads and
    retries."""

    def __init__(
        self,
        clock: Clock,
        ids: IdGen,
        on_change: Optional[Callable[[GrantChange], None]] = None,
        streams: Optional[StreamStore] = None,
    ) -> None:
        self.clock = clock
        self.ids = ids
        self.on_change = on_change
        self.streams = streams
        self._grants: dict[str, Grant] = {}
        self._seq: dict[str, int] = {}

    # ---------- durable plumbing ----------

    def _load_tree(self, root_id: str) -> None:
        assert self.streams is not None
        fresh: dict[str, Grant] = {}
        entries = self.streams.read(TREE, root_id)
        for e in entries:
            _fold(fresh, e.kind, e.body)
        for gid, g in fresh.items():
            held = self._grants.get(gid)
            if held is None:
                self._grants[gid] = g
            else:  # keep the object other code holds, update what moves
                held.state, held.state_reason, held.used = (
                    g.state,
                    g.state_reason,
                    g.used,
                )
        self._seq[root_id] = len(entries)

    def _sync(self, root_id: str) -> None:
        if self.streams is None:
            return
        if self.streams.head_seq(TREE, root_id) != self._seq.get(root_id, 0):
            self._load_tree(root_id)

    def refresh(
        self,
        *,
        tenant: Optional[str] = None,
        user: Optional[str] = None,
        connector: Optional[str] = None,
    ) -> None:
        """Pick up trees other processes created or changed."""
        if self.streams is None:
            return
        for root_id in self.streams.find(
            TREE, tenant=tenant, user=user, connector=connector
        ):
            self._sync(root_id)

    def _owner(self, root_id: str, state: Optional[GrantState] = None) -> Owner:
        root = self._grants[root_id]
        return Owner(
            root.principal.tenant,
            root.principal.user,
            root.connector,
            (state or root.state).value,
        )

    def _commit(
        self,
        root_id: str,
        kind: str,
        body: dict[str, Any],
        owner: Optional[Owner] = None,
    ) -> None:
        if self.streams is None:
            return
        expect = self._seq.get(root_id, 0)
        try:
            self.streams.append(
                TREE,
                root_id,
                kind,
                body,
                expect_seq=expect,
                owner=owner or self._owner(root_id),
            )
        except StreamRace:
            self._load_tree(root_id)
            raise _Stale() from None
        self._seq[root_id] = expect + 1

    # ---------- reads ----------

    def get(self, grant_id: str) -> Optional[Grant]:
        self._sync(root_id_of(grant_id))
        return self._grants.get(grant_id)

    def all(self) -> list[Grant]:
        return list(self._grants.values())

    def children(self, grant_id: str) -> list[Grant]:
        return [g for g in self._grants.values() if g.parent_id == grant_id]

    def descendants(self, grant_id: str) -> list[Grant]:
        out: list[Grant] = []
        for child in self.children(grant_id):
            out.append(child)
            out.extend(self.descendants(child.id))
        return out

    def root_of(self, grant: Grant) -> Grant:
        while grant.parent_id:
            grant = self._grants[grant.parent_id]
        return grant

    def root_for(self, principal: OboPrincipal, connector: str) -> Optional[Grant]:
        """The rep's NEWEST root grant (a revoked one is reported as such,
        never skipped for an older identity)."""
        self.refresh(tenant=principal.tenant, user=principal.user, connector=connector)
        roots = [
            g
            for g in self._grants.values()
            if g.parent_id is None
            and g.connector == connector
            and g.principal == principal
        ]
        return max(roots, key=lambda g: g.created_ms, default=None)

    def listing(
        self,
        tenant: str,
        *,
        user: Optional[str] = None,
        connector: Optional[str] = None,
    ) -> list[Grant]:
        """Every grant of a tenant (roots and children), newest first."""
        self.refresh(tenant=tenant, user=user, connector=connector)
        found = [
            g
            for g in self._grants.values()
            if g.principal.tenant == tenant
            and (user is None or g.principal.user == user)
            and (connector is None or g.connector == connector)
        ]
        return sorted(found, key=lambda g: (-g.created_ms, g.id))

    def restore(self, grants: list[Grant]) -> None:
        for g in grants:
            self._grants[g.id] = g

    # ---------- minting ----------

    def mint_root(
        self,
        *,
        principal: OboPrincipal,
        actor: OboActor,
        connector: str,
        mode: AuthMode,
        limits: GrantLimits,
    ) -> Grant:
        _validate(limits)
        grant = Grant(
            id=f"grt_{self.ids.new_id()}",
            principal=principal,
            actor=actor,
            connector=connector,
            mode=mode,
            limits=_normalise(limits),
            created_ms=self.clock.now_ms(),
        )
        self._grants[grant.id] = grant
        try:
            self._commit(
                grant.id,
                "root_minted",
                {"grant": grant.to_dict()},
                Owner(principal.tenant, principal.user, connector, grant.state.value),
            )
        except _Stale:  # a fresh id cannot already exist
            self._grants.pop(grant.id, None)
            raise OboError("busy", "grant tree id collision") from None
        return grant

    def mint_child(self, parent_id: str, *, worker: str, limits: GrantLimits) -> Grant:
        """A grant for a delegated worker. Raises ``AttenuationError`` when any
        dimension is wider than the parent's."""
        for _ in range(_RETRIES):
            parent = self.get(parent_id)
            if parent is None:
                raise AttenuationError("unknown parent grant")
            grant = self._child(parent, worker, limits)
            self._grants[grant.id] = grant
            try:
                self._commit(
                    root_id_of(grant.id), "child_minted", {"grant": grant.to_dict()}
                )
            except _Stale:
                self._grants.pop(grant.id, None)
                continue
            return grant
        raise OboError("busy", "grant tree is changing; retry")

    def _child(self, parent: Grant, worker: str, limits: GrantLimits) -> Grant:
        why = self.usability(parent)
        if why:
            raise AttenuationError(f"parent grant not usable: {why}")
        _validate(limits)
        pl = parent.limits
        if pl.max_depth < 1:
            raise AttenuationError("parent may not delegate (max_depth 0)")
        if not limits.scopes <= pl.scopes:
            raise AttenuationError("scopes wider than parent")
        if not all(host_allowed(h, pl.hosts) for h in limits.hosts):
            raise AttenuationError("hosts wider than parent")
        if not {m.upper() for m in limits.methods} <= pl.methods:
            raise AttenuationError("methods wider than parent")
        if limits.budget > pl.budget - parent.used:
            raise AttenuationError("budget wider than parent's remaining budget")
        if limits.expires_at_ms > pl.expires_at_ms:
            raise AttenuationError("expiry later than parent")
        if limits.max_depth > pl.max_depth - 1:
            raise AttenuationError("depth wider than parent allows")
        return Grant(
            id=f"{root_id_of(parent.id)}~{self.ids.new_id()}",
            principal=parent.principal,
            actor=parent.actor.extended(worker),
            connector=parent.connector,
            mode=parent.mode,
            limits=_normalise(limits),
            created_ms=self.clock.now_ms(),
            parent_id=parent.id,
            depth=parent.depth + 1,
        )

    # ---------- use ----------

    def usability(self, grant: Grant) -> Optional[str]:
        """Why this grant cannot be used now (own state, expiry, or any
        ancestor's), else None."""
        cur: Optional[Grant] = grant
        now = self.clock.now_ms()
        while cur is not None:
            if cur.state is not GrantState.ACTIVE:
                who = "grant" if cur.id == grant.id else f"ancestor {cur.id}"
                return f"{who} is {cur.state.value}"
            if now >= cur.limits.expires_at_ms:
                return "expired"
            cur = self._grants.get(cur.parent_id) if cur.parent_id else None
        return None

    def charge(self, grant: Grant) -> bool:
        """Check and charge one call against the grant and every ancestor
        (exact across processes: a lost compare-and-swap re-checks)."""
        for _ in range(_RETRIES):
            self._sync(root_id_of(grant.id))
            chain: list[Grant] = []
            cur: Optional[Grant] = self._grants.get(grant.id, grant)
            while cur is not None:
                chain.append(cur)
                cur = self._grants.get(cur.parent_id) if cur.parent_id else None
            if any(g.used >= g.limits.budget for g in chain):
                return False
            try:
                self._commit(
                    root_id_of(grant.id), "charged", {"ids": [g.id for g in chain]}
                )
            except _Stale:
                continue
            for g in chain:
                g.used += 1
            return True
        raise OboError("busy", "grant tree is changing; retry")

    def set_state(
        self, grant_id: str, to: GrantState, reason: str
    ) -> list[GrantChange]:
        """``revoked`` is terminal. Anything but ``active`` cascades to every
        descendant (they never outlive the authority they were cut from).
        Re-activating applies to that grant only; children are re-minted."""
        for _ in range(_RETRIES):
            grant = self.get(grant_id)
            if grant is None:
                return []
            targets = self._targets(grant, to)
            if not targets:
                return []
            root_id = root_id_of(grant_id)
            root = self._grants[root_id]
            after = to if any(t.id == root_id for t in targets) else root.state
            try:
                self._commit(
                    root_id,
                    "state",
                    {
                        "to": to.value,
                        "reason": reason,
                        "from": grant_id,
                        "targets": [t.id for t in targets],
                    },
                    self._owner(root_id, after),
                )
            except _Stale:
                continue
            return self._apply_state(grant_id, targets, to, reason)
        raise OboError("busy", "grant tree is changing; retry")

    def _targets(self, grant: Grant, to: GrantState) -> list[Grant]:
        def open_(g: Grant) -> bool:
            return g.state is not GrantState.REVOKED and g.state is not to

        if to is GrantState.ACTIVE:
            if grant.state is GrantState.REVOKED:
                return []
            parent = self._grants.get(grant.parent_id) if grant.parent_id else None
            if parent is not None and parent.state is not GrantState.ACTIVE:
                return []
            return [grant] if open_(grant) else []
        return [g for g in (grant, *self.descendants(grant.id)) if open_(g)]

    def _apply_state(
        self, from_id: str, targets: list[Grant], to: GrantState, reason: str
    ) -> list[GrantChange]:
        changes: list[GrantChange] = []
        for g in targets:
            before = g.state
            g.state, g.state_reason = to, reason
            change = GrantChange(
                g.id,
                g.connector,
                g.principal,
                before,
                to,
                reason,
                None if g.id == from_id else from_id,
                root=g.parent_id is None,
            )
            changes.append(change)
            if self.on_change:
                self.on_change(change)
        return changes


def _validate(limits: GrantLimits) -> None:
    if limits.budget < 0:
        raise AttenuationError("invalid budget")
    if limits.max_depth < 0:
        raise AttenuationError("invalid depth")
    if any(m != m.upper() for m in limits.methods):
        raise AttenuationError("methods must be upper-case")


def _normalise(limits: GrantLimits) -> GrantLimits:
    return dataclasses.replace(limits, hosts=frozenset(h.lower() for h in limits.hosts))


__all__ = ["GrantStore", "host_allowed", "host_covered", "root_id_of"]

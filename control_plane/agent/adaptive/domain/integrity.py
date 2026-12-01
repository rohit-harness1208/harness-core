"""Keyed integrity of the event log (the fix of review finding F-10).

The hash chain alone proves the log is internally consistent, not that the
service wrote it: anyone who can write the store can recompute a chain. So each
event also carries ``key_id`` and ``mac``, an HMAC (or a signature, depending
on the ``KeyRing`` adapter) over the event's chain hash, made with a key the
store never holds. The hash covers the previous hash, so one MAC authenticates
the whole prefix.

``KeyRing`` is the port (KMS in production, an environment keyring for dev).
Purposes separate the uses of one key: ``event`` seals log events, ``approval``
binds a ``tool_approval`` to the person and the exact hash (so even something
that may seal ordinary events can not mint an approval).

Rules ``verify_keyed`` enforces (see ``events.verify_chain``):

- a keyed event must verify under the key named in it; an unknown or retired
  key id is a failure, not a skip;
- after the first keyed event, every later event must be keyed (no downgrade);
- events written before keys were configured ("legacy", unkeyed) are accepted
  only when a keyed ``integrity_anchor`` event, which records the sequence
  number and hash of the last legacy event, follows them (re-anchoring). That
  is the one place the store's earlier content is trusted: the operator who
  runs it vouches for the log as it stood.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

PURPOSE_EVENT = "event"
PURPOSE_APPROVAL = "approval"
PURPOSE_CACHE = "cache"
PURPOSE_OBO = "obo"


class KeyRing(ABC):
    """Signs and verifies with keys held outside the store."""

    @abstractmethod
    def current_key_id(self) -> str:
        """The id new events are sealed with."""

    @abstractmethod
    def sign(self, key_id: str, purpose: str, data: bytes) -> str:
        """The MAC (text) of ``data`` under ``key_id`` for ``purpose``."""

    @abstractmethod
    def verify(self, key_id: str, purpose: str, data: bytes, mac: str) -> bool:
        """True only for a MAC made by ``sign`` with this key and purpose.
        An unknown, retired or revoked ``key_id`` gives False."""


def event_mac_input(seq: int, key_id: str, chain_hash: str, version: int) -> bytes:
    """What an event's MAC covers: its position, key and chain hash (which in
    turn covers the previous hash and every field of the event)."""
    return f"adaptive-event\nv{version}\n{seq}\n{key_id}\n{chain_hash}".encode()


def approval_mac_input(
    tenant: str,
    user: str,
    tool: str,
    version_hash: str,
    approver: str,
    role: str,
) -> bytes:
    """What an approval's proof covers: who approved which exact version, in
    which scope, in which role."""
    parts = ("adaptive-approval", tenant, user, tool, version_hash, approver, role)
    return "\n".join(parts).encode()


def obo_mac_input(
    stream: str, key: str, seq: int, key_id: str, chain_hash: str
) -> bytes:
    """What an OBO stream entry's MAC covers: which stream, which entry, which
    key and the chain hash (which covers the body and the previous hash)."""
    return f"adaptive-obo\n{stream}\n{key}\n{seq}\n{key_id}\n{chain_hash}".encode()


__all__ = [
    "KeyRing",
    "PURPOSE_OBO",
    "obo_mac_input",
    "PURPOSE_APPROVAL",
    "PURPOSE_CACHE",
    "PURPOSE_EVENT",
    "approval_mac_input",
    "event_mac_input",
]

"""Keyed, hash-chained, append-only streams: the storage primitive of the
durable OBO state (the same pattern as the approvals store, DT1 to DT8).

An entry is ``(seq, ts_ms, kind, body_json, prev_hash, hash, key_id, mac)``. The
hash chains to the previous entry and covers the stream and the exact body. With
a ``KeyRing`` configured, each entry also carries a MAC over its chain hash made
with a key the store never holds (``PURPOSE_OBO``), so someone who can write the
database cannot forge or splice entries (the fix of review finding F-10, applied
here too). Rules ``verify`` enforces:

- with a key ring, every entry must carry a valid MAC under a known key;
- without one, an entry that carries a MAC is refused (the ring was dropped:
  fail closed, never silently accept sealed history unchecked);
- ``seq`` is consecutive from 1 and the chain is unbroken from genesis.

``StreamStore`` has two implementations with identical rules: ``MemoryStreams``
(process only) and ``DbStreams`` (database, safe across processes by a
compare-and-swap on the sequence number). A stream is *kinded* (``tree``,
``custody``, ``reg``, ``consent``) and owned (tenant, user, connector) so lists
can be filtered without folding every stream.
"""

from __future__ import annotations

import dataclasses
import json
import threading
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any, Callable, Mapping, Optional

from control_plane.agent.adaptive.domain.durable import GENESIS, link_hash
from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.integrity import (
    PURPOSE_OBO,
    KeyRing,
    obo_mac_input,
)
from control_plane.agent.adaptive.domain.schema import canonical_json
from control_plane.agent.repositories.adaptive_obo import (
    EntryRow,
    OboRace,
    OboStreamRepository,
)

TransactionFactory = Callable[[], AbstractContextManager[Any]]

TREE, CUSTODY, REG, CONSENT = "tree", "custody", "reg", "consent"


class StreamRace(Exception):
    """The stream moved since ``expect_seq`` (another writer appended first)."""


@dataclasses.dataclass(frozen=True)
class Entry:
    seq: int
    ts_ms: int
    kind: str
    body_json: str
    prev_hash: str
    hash: str
    key_id: str = ""
    mac: str = ""

    @property
    def body(self) -> dict[str, Any]:
        return json.loads(self.body_json)


@dataclasses.dataclass(frozen=True)
class Owner:
    tenant: str
    user: str = ""
    connector: str = ""
    state: str = ""


def _scope(stream: str, key: str) -> str:
    return f"obo:{stream}:{key}"


def seal(
    stream: str,
    key: str,
    seq: int,
    ts_ms: int,
    kind: str,
    body: Mapping[str, Any],
    prev_hash: str,
    keys: Optional[KeyRing],
) -> Entry:
    body_json = canonical_json(body)
    chain = link_hash(_scope(stream, key), seq, ts_ms, kind, body_json, prev_hash)
    key_id = mac = ""
    if keys is not None:
        key_id = keys.current_key_id()
        mac = keys.sign(
            key_id, PURPOSE_OBO, obo_mac_input(stream, key, seq, key_id, chain)
        )
    return Entry(seq, ts_ms, kind, body_json, prev_hash, chain, key_id, mac)


def verify(
    stream: str, key: str, entries: list[Entry], keys: Optional[KeyRing]
) -> None:
    prev = GENESIS
    for index, e in enumerate(entries, start=1):
        chain = link_hash(
            _scope(stream, key), e.seq, e.ts_ms, e.kind, e.body_json, e.prev_hash
        )
        ok = e.seq == index and e.prev_hash == prev and e.hash == chain
        if ok and keys is not None:
            ok = bool(e.key_id and e.mac) and keys.verify(
                e.key_id,
                PURPOSE_OBO,
                obo_mac_input(stream, key, e.seq, e.key_id, chain),
                e.mac,
            )
        elif ok and (e.key_id or e.mac):
            ok = False  # sealed history but no key ring to check it with
        if not ok:
            raise IntegrityError(
                f"the OBO stream {stream}:{key} is broken at entry {index}",
                hint="the stored history was edited, forged or the key ring changed",
            )
        prev = e.hash


class StreamStore(ABC):
    """Synchronous (the broker's grant path is), safe across processes."""

    keys: Optional[KeyRing] = None

    @abstractmethod
    def read(self, stream: str, key: str) -> list[Entry]:
        """Every entry, verified (``IntegrityError`` when broken)."""

    @abstractmethod
    def append(
        self,
        stream: str,
        key: str,
        kind: str,
        body: Mapping[str, Any],
        *,
        expect_seq: int,
        owner: Owner,
    ) -> Entry:
        """Append one entry only if the stream still ends at ``expect_seq``
        (0 = it does not exist yet); ``StreamRace`` otherwise."""

    @abstractmethod
    def head_seq(self, stream: str, key: str) -> int: ...

    @abstractmethod
    def find(
        self,
        stream: str,
        *,
        tenant: Optional[str] = None,
        user: Optional[str] = None,
        connector: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[str]: ...

    @abstractmethod
    def verify_all(self) -> int:
        """Verify every stream and repair every head; the count checked."""

    @abstractmethod
    def high_water_ms(self) -> int: ...


class MemoryStreams(StreamStore):
    def __init__(
        self, now_ms: Callable[[], int], keys: Optional[KeyRing] = None
    ) -> None:
        self.now_ms = now_ms
        self.keys = keys
        self._lock = threading.RLock()
        self._entries: dict[tuple[str, str], list[Entry]] = {}
        self._owner: dict[tuple[str, str], Owner] = {}

    def read(self, stream: str, key: str) -> list[Entry]:
        with self._lock:
            entries = list(self._entries.get((stream, key), ()))
        verify(stream, key, entries, self.keys)
        return entries

    def append(  # type: ignore[no-untyped-def]
        self, stream, key, kind, body, *, expect_seq, owner
    ):
        now = self.now_ms()
        with self._lock:
            held = self._entries.get((stream, key), [])
            if len(held) != expect_seq:
                raise StreamRace(f"{stream}:{key}")
            verify(stream, key, held, self.keys)
            prev = held[-1].hash if held else GENESIS
            entry = seal(stream, key, expect_seq + 1, now, kind, body, prev, self.keys)
            self._entries[(stream, key)] = [*held, entry]
            self._owner[(stream, key)] = owner
            return entry

    def head_seq(self, stream: str, key: str) -> int:
        with self._lock:
            return len(self._entries.get((stream, key), ()))

    def find(  # type: ignore[no-untyped-def]
        self, stream, *, tenant=None, user=None, connector=None, state=None
    ):
        with self._lock:
            out = []
            for (s, k), owner in sorted(self._owner.items()):
                if s != stream:
                    continue
                if tenant is not None and owner.tenant != tenant:
                    continue
                if user is not None and owner.user != user:
                    continue
                if connector is not None and owner.connector != connector:
                    continue
                if state is not None and owner.state != state:
                    continue
                out.append(k)
            return out

    def verify_all(self) -> int:
        with self._lock:
            for (s, k), entries in self._entries.items():
                verify(s, k, entries, self.keys)
            return len(self._entries)

    def high_water_ms(self) -> int:
        with self._lock:
            return max(
                (e.ts_ms for es in self._entries.values() for e in es), default=0
            )


def _transaction(factory: Optional[TransactionFactory]):  # type: ignore[no-untyped-def]
    if factory is not None:
        return factory()
    from control_plane.database.engine import transaction

    return transaction()


def _entry(r: EntryRow) -> Entry:
    return Entry(
        r.seq, r.ts_ms, r.kind, r.body_json, r.prev_hash, r.hash, r.key_id, r.mac
    )


class DbStreams(StreamStore):
    def __init__(
        self,
        now_ms: Callable[[], int],
        keys: Optional[KeyRing] = None,
        *,
        transaction: Optional[TransactionFactory] = None,
    ) -> None:
        self.now_ms = now_ms
        self.keys = keys
        self._transaction = transaction

    def _tx(self):  # type: ignore[no-untyped-def]
        return _transaction(self._transaction)

    def read(self, stream: str, key: str) -> list[Entry]:
        with self._tx() as session:
            entries = [
                _entry(r) for r in OboStreamRepository(session).entries(stream, key)
            ]
        verify(stream, key, entries, self.keys)
        return entries

    def append(  # type: ignore[no-untyped-def]
        self, stream, key, kind, body, *, expect_seq, owner
    ):
        now = self.now_ms()  # before the transaction: the clock may read the db
        with self._tx() as session:
            repo = OboStreamRepository(session)
            head = repo.lock(stream, key)
            entries = [_entry(r) for r in repo.entries(stream, key)]
            if len(entries) != expect_seq:
                raise StreamRace(f"{stream}:{key}")
            verify(stream, key, entries, self.keys)
            prev = entries[-1].hash if entries else GENESIS
            entry = seal(stream, key, expect_seq + 1, now, kind, body, prev, self.keys)
            try:
                repo.append(
                    stream,
                    key,
                    EntryRow(*dataclasses.astuple(entry)),
                    tenant=owner.tenant,
                    user=owner.user,
                    connector=owner.connector,
                    state=owner.state,
                    create=head is None,
                )
            except OboRace as race:
                raise StreamRace(f"{stream}:{key}") from race
            return entry

    def head_seq(self, stream: str, key: str) -> int:
        with self._tx() as session:
            head = OboStreamRepository(session).head(stream, key)
            return head.last_seq if head else 0

    def find(  # type: ignore[no-untyped-def]
        self, stream, *, tenant=None, user=None, connector=None, state=None
    ):
        with self._tx() as session:
            return OboStreamRepository(session).keys(
                stream, tenant=tenant, user=user, connector=connector, state=state
            )

    def verify_all(self) -> int:
        with self._tx() as session:
            repo = OboStreamRepository(session)
            pairs = repo.all_keys()
            for s, k in pairs:
                entries = [_entry(r) for r in repo.entries(s, k)]
                verify(s, k, entries, self.keys)
                head = repo.head(s, k)
                if head is not None and (
                    head.last_seq != entries[-1].seq
                    or head.last_hash != entries[-1].hash
                ):
                    repo.refold(
                        s,
                        k,
                        state=head.state,
                        seq=entries[-1].seq,
                        hash=entries[-1].hash,
                        ts_ms=entries[-1].ts_ms,
                    )
            return len(pairs)

    def high_water_ms(self) -> int:
        with self._tx() as session:
            return OboStreamRepository(session).max_ts()


__all__ = [
    "CONSENT",
    "CUSTODY",
    "DbStreams",
    "Entry",
    "MemoryStreams",
    "Owner",
    "REG",
    "StreamRace",
    "StreamStore",
    "TREE",
    "seal",
    "verify",
]

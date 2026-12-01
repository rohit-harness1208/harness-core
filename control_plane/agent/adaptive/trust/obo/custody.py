"""Refresh-token custody: the crown jewel, encrypted, rotated, scoped, audited.

Envelope encryption: each write draws a fresh data key (AES-256-GCM, 96-bit
nonce) for the record; the data key is wrapped by a pluggable ``KmsPort`` (an
AWS KMS / Azure Key Vault adapter implements two methods). Grant id and
principal are bound as AAD, so a ciphertext cannot be moved to another grant.
Plaintext leaves only through ``get``, which only the broker's code calls.
Every put / get / rotate / delete is audited (grant id and action, never a
value).

Where the ciphertext lives is a ``CustodyBackend``: a dict in the process
(default) or a keyed, hash-chained stream in the database (``StreamCustody``),
which also makes a refresh crash-safe and cross-process exclusive (below).

Rotating a refresh token (``begin_refresh`` / ``commit_refresh`` / ``abort_refresh``):

- ``begin_refresh`` is a write-ahead intent with a lease: at most one worker
  holds it (a compare-and-swap on the stream), so two workers racing to refresh
  produce one rotation; the loser waits, then finds the winner's result.
- the old token stays in custody until ``commit_refresh`` stores the new one.
  A process that dies between the IdP answering and the commit leaves the
  lease open; after it expires the next worker takes over (``recovering``) and
  presents the OLD token again, which an IdP with a rotation grace window (Okta,
  Entra and Auth0 offer one) accepts. An IdP without one reports reuse and the
  grant goes to ``needs_reconsent``: fail closed, never silent.
"""

from __future__ import annotations

import base64
import dataclasses
import json
import os
import threading
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from control_plane.agent.adaptive.trust.obo.streams import (
    CUSTODY,
    Entry,
    Owner,
    StreamRace,
    StreamStore,
)
from control_plane.agent.adaptive.trust.obo.types import OboPrincipal


class KmsPort(ABC):
    """Wraps and unwraps small data keys. ``context`` is authenticated (the
    KMS encryption context): a wrapped key does not unwrap under another one."""

    @abstractmethod
    def wrap(self, data_key: bytes, context: bytes) -> bytes: ...

    @abstractmethod
    def unwrap(self, wrapped: bytes, context: bytes) -> bytes: ...


class LocalKms(KmsPort):
    """A master key held in process memory (development, tests, and a
    deployment that supplies the key by configuration). Production plugs a real
    KMS adapter in its place."""

    def __init__(self, master_key: Optional[bytes] = None) -> None:
        key = master_key or AESGCM.generate_key(256)
        if len(key) != 32:
            raise ValueError("master key must be 32 bytes")
        self._aead = AESGCM(key)

    def wrap(self, data_key: bytes, context: bytes) -> bytes:
        nonce = os.urandom(12)
        return nonce + self._aead.encrypt(nonce, data_key, context)

    def unwrap(self, wrapped: bytes, context: bytes) -> bytes:
        return self._aead.decrypt(wrapped[:12], wrapped[12:], context)


@dataclasses.dataclass
class CustodyRecord:
    """What custody holds for one root grant."""

    refresh_token: str = ""
    #: obo_exchange: the subject token the exchange presents, and its expiry
    subject_token: str = ""
    subject_expires_ms: int = 0
    rotations: int = 0
    updated_ms: int = 0
    #: user_oauth: the last access token a refresh produced, for the call shape
    #: ``access_key`` names, so a second worker needs no second rotation
    access_token: str = ""
    access_type: str = ""
    access_key: str = ""
    access_expires_ms: int = 0
    #: the DPoP key (thumbprint) the tokens above are bound to ("" = bearer)
    bound_jkt: str = ""
    #: user_token mode: the per-user token itself (static; not OAuth)
    user_token: str = ""


@dataclasses.dataclass(frozen=True)
class CustodyEvent:
    action: str  # put | get | rotate | delete | miss | tamper | begin | commit | abort
    grant_id: str
    ts_ms: int


@dataclasses.dataclass(frozen=True)
class RefreshLease:
    grant_id: str
    attempt: str
    holder: str
    started_ms: int
    expires_ms: int
    #: True when this lease took over an expired one: the previous holder may
    #: have spent the token, so the old one is presented again (grace window)
    recovering: bool
    content_seq: int


@dataclasses.dataclass(frozen=True)
class Stored:
    blob: str
    rotations: int
    lease: Optional[RefreshLease]


# ---------------------------------------------------------------- backends


class CustodyBackend(ABC):
    """Synchronous, safe across the processes that share it."""

    @abstractmethod
    def get(self, grant_id: str) -> Optional[Stored]: ...

    @abstractmethod
    def put(
        self, grant_id: str, principal: OboPrincipal, blob: str, rotations: int
    ) -> None: ...

    @abstractmethod
    def begin(
        self,
        grant_id: str,
        principal: OboPrincipal,
        holder: str,
        now_ms: int,
        lease_ms: int,
    ) -> Optional[RefreshLease]:
        """The lease, or None while another worker holds an unexpired one.
        ``KeyError`` when custody holds nothing for the grant."""

    @abstractmethod
    def commit(
        self, lease: RefreshLease, principal: OboPrincipal, blob: str, rotations: int
    ) -> bool:
        """Store the rotated record. False when the record was replaced or
        deleted since the lease began (nothing is stored)."""

    @abstractmethod
    def abort(self, lease: RefreshLease, principal: OboPrincipal) -> None: ...

    @abstractmethod
    def delete(self, grant_id: str, principal: Optional[OboPrincipal]) -> bool: ...

    @abstractmethod
    def export(self) -> dict[str, str]: ...

    @abstractmethod
    def import_(self, blobs: dict[str, str]) -> None: ...


class DictCustody(CustodyBackend):
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._rows: dict[str, tuple[str, int, int]] = {}  # blob, rotations, content
        self._lease: dict[str, RefreshLease] = {}
        self._content = 0

    def get(self, grant_id: str) -> Optional[Stored]:
        with self._lock:
            row = self._rows.get(grant_id)
            if row is None:
                return None
            return Stored(row[0], row[1], self._lease.get(grant_id))

    def put(self, grant_id, principal, blob, rotations):  # type: ignore[no-untyped-def]
        with self._lock:
            self._content += 1
            self._rows[grant_id] = (blob, rotations, self._content)
            self._lease.pop(grant_id, None)

    def begin(self, grant_id, principal, holder, now_ms, lease_ms):  # type: ignore[no-untyped-def]
        with self._lock:
            row = self._rows.get(grant_id)
            if row is None:
                raise KeyError(grant_id)
            held = self._lease.get(grant_id)
            if held is not None and now_ms < held.expires_ms:
                return None
            lease = RefreshLease(
                grant_id,
                uuid.uuid4().hex,
                holder,
                now_ms,
                now_ms + lease_ms,
                held is not None,
                row[2],
            )
            self._lease[grant_id] = lease
            return lease

    def commit(self, lease, principal, blob, rotations):  # type: ignore[no-untyped-def]
        with self._lock:
            row = self._rows.get(lease.grant_id)
            if row is None or row[2] != lease.content_seq:
                return False
            self._content += 1
            self._rows[lease.grant_id] = (blob, rotations, self._content)
            held = self._lease.get(lease.grant_id)
            if held is not None and held.attempt == lease.attempt:
                del self._lease[lease.grant_id]
            return True

    def abort(self, lease, principal):  # type: ignore[no-untyped-def]
        with self._lock:
            held = self._lease.get(lease.grant_id)
            if held is not None and held.attempt == lease.attempt:
                del self._lease[lease.grant_id]

    def delete(self, grant_id, principal):  # type: ignore[no-untyped-def]
        with self._lock:
            self._lease.pop(grant_id, None)
            return self._rows.pop(grant_id, None) is not None

    def export(self) -> dict[str, str]:
        with self._lock:
            return {k: v[0] for k, v in self._rows.items()}

    def import_(self, blobs: dict[str, str]) -> None:
        for grant_id, blob in blobs.items():
            self.put(grant_id, OboPrincipal("", ""), blob, 0)


@dataclasses.dataclass
class _Fold:
    blob: str = ""
    rotations: int = 0
    content_seq: int = 0
    lease: Optional[RefreshLease] = None
    deleted: bool = True
    seq: int = 0


def _fold_custody(grant_id: str, entries: list[Entry]) -> _Fold:
    f = _Fold()
    for e in entries:
        body = e.body
        f.seq = e.seq
        if e.kind in ("put", "refresh_commit"):
            f.blob, f.rotations = body["blob"], int(body["rotations"])
            f.content_seq, f.deleted = e.seq, False
            if e.kind == "put" or (f.lease and f.lease.attempt == body.get("attempt")):
                f.lease = None
        elif e.kind == "refresh_begin":
            f.lease = RefreshLease(
                grant_id,
                body["attempt"],
                body["holder"],
                int(body["started_ms"]),
                int(body["expires_ms"]),
                bool(body["recovering"]),
                f.content_seq,
            )
        elif e.kind == "refresh_abort":
            if f.lease and f.lease.attempt == body["attempt"]:
                f.lease = None
        elif e.kind == "delete":
            f.blob, f.rotations, f.deleted, f.lease = "", 0, True, None
            f.content_seq = e.seq
    return f


class StreamCustody(CustodyBackend):
    """Custody in a ``StreamStore`` (one stream per root grant). Entries hold
    ciphertext only."""

    def __init__(self, streams: StreamStore) -> None:
        self.streams = streams

    @staticmethod
    def _owner(principal: Optional[OboPrincipal]) -> Owner:
        return Owner(
            principal.tenant if principal else "", principal.user if principal else ""
        )

    def _fold(self, grant_id: str) -> tuple[_Fold, int]:
        entries = self.streams.read(CUSTODY, grant_id)
        return _fold_custody(grant_id, entries), len(entries)

    def get(self, grant_id: str) -> Optional[Stored]:
        f, _ = self._fold(grant_id)
        return None if f.deleted else Stored(f.blob, f.rotations, f.lease)

    def _append(self, grant_id, principal, kind, body, expect):  # type: ignore[no-untyped-def]
        self.streams.append(
            CUSTODY,
            grant_id,
            kind,
            body,
            expect_seq=expect,
            owner=self._owner(principal),
        )

    def put(self, grant_id, principal, blob, rotations):  # type: ignore[no-untyped-def]
        for _ in range(8):
            _, n = self._fold(grant_id)
            try:
                self._append(
                    grant_id,
                    principal,
                    "put",
                    {"blob": blob, "rotations": rotations},
                    n,
                )
                return
            except StreamRace:
                continue
        raise StreamRace(grant_id)

    def begin(self, grant_id, principal, holder, now_ms, lease_ms):  # type: ignore[no-untyped-def]
        f, n = self._fold(grant_id)
        if f.deleted:
            raise KeyError(grant_id)
        if f.lease is not None and now_ms < f.lease.expires_ms:
            return None
        attempt = uuid.uuid4().hex
        body = {
            "attempt": attempt,
            "holder": holder,
            "started_ms": now_ms,
            "expires_ms": now_ms + lease_ms,
            "recovering": f.lease is not None,
        }
        try:
            self._append(grant_id, principal, "refresh_begin", body, n)
        except StreamRace:
            return None  # someone else began first
        return RefreshLease(
            grant_id,
            attempt,
            holder,
            now_ms,
            now_ms + lease_ms,
            f.lease is not None,
            f.content_seq,
        )

    def commit(self, lease, principal, blob, rotations):  # type: ignore[no-untyped-def]
        for _ in range(8):
            f, n = self._fold(lease.grant_id)
            if f.deleted or f.content_seq != lease.content_seq:
                return False
            try:
                self._append(
                    lease.grant_id,
                    principal,
                    "refresh_commit",
                    {"attempt": lease.attempt, "blob": blob, "rotations": rotations},
                    n,
                )
                return True
            except StreamRace:
                continue
        raise StreamRace(lease.grant_id)

    def abort(self, lease, principal):  # type: ignore[no-untyped-def]
        for _ in range(8):
            f, n = self._fold(lease.grant_id)
            if f.lease is None or f.lease.attempt != lease.attempt:
                return
            try:
                self._append(
                    lease.grant_id,
                    principal,
                    "refresh_abort",
                    {"attempt": lease.attempt},
                    n,
                )
                return
            except StreamRace:
                continue

    def delete(self, grant_id, principal):  # type: ignore[no-untyped-def]
        for _ in range(8):
            f, n = self._fold(grant_id)
            if f.deleted:
                return False
            try:
                self._append(grant_id, principal, "delete", {}, n)
                return True
            except StreamRace:
                continue
        raise StreamRace(grant_id)

    def export(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for key in self.streams.find(CUSTODY):
            f, _ = self._fold(key)
            if not f.deleted:
                out[key] = f.blob
        return out

    def import_(self, blobs: dict[str, str]) -> None:
        for grant_id, blob in blobs.items():
            self.put(grant_id, OboPrincipal("", ""), blob, 0)


# ---------------------------------------------------------------- custody


class TokenCustody:
    def __init__(
        self,
        kms: KmsPort,
        now_ms: Callable[[], int],
        audit: Optional[Callable[[CustodyEvent], None]] = None,
        backend: Optional[CustodyBackend] = None,
        *,
        lease_ms: int = 60_000,
    ) -> None:
        self.kms = kms
        self.now_ms = now_ms
        self._audit = audit
        self.backend = backend or DictCustody()
        self.lease_ms = lease_ms

    @staticmethod
    def _aad(grant_id: str, principal: OboPrincipal) -> bytes:
        return f"{grant_id}|{principal.tenant}|{principal.user}".encode()

    def _event(self, action: str, grant_id: str) -> None:
        if self._audit:
            self._audit(CustodyEvent(action, grant_id, self.now_ms()))

    def _seal(
        self, grant_id: str, principal: OboPrincipal, record: CustodyRecord
    ) -> str:
        aad = self._aad(grant_id, principal)
        data_key = AESGCM.generate_key(256)
        nonce = os.urandom(12)
        ciphertext = AESGCM(data_key).encrypt(
            nonce, json.dumps(dataclasses.asdict(record)).encode(), aad
        )
        wrapped = self.kms.wrap(data_key, aad)
        return base64.b64encode(
            len(wrapped).to_bytes(2, "big") + wrapped + nonce + ciphertext
        ).decode()

    def _open(
        self, grant_id: str, principal: OboPrincipal, blob: str
    ) -> Optional[CustodyRecord]:
        aad = self._aad(grant_id, principal)
        try:
            raw = base64.b64decode(blob)
            n = int.from_bytes(raw[:2], "big")
            wrapped, rest = raw[2 : 2 + n], raw[2 + n :]
            data_key = self.kms.unwrap(wrapped, aad)
            plain = AESGCM(data_key).decrypt(rest[:12], rest[12:], aad)
        except (InvalidTag, ValueError):
            return None
        known = {f.name for f in dataclasses.fields(CustodyRecord)}
        return CustodyRecord(
            **{k: v for k, v in json.loads(plain).items() if k in known}
        )

    def put(
        self, grant_id: str, principal: OboPrincipal, record: CustodyRecord
    ) -> None:
        record = dataclasses.replace(record, updated_ms=self.now_ms())
        self.backend.put(
            grant_id,
            principal,
            self._seal(grant_id, principal, record),
            record.rotations,
        )
        self._event("put", grant_id)

    def get(self, grant_id: str, principal: OboPrincipal) -> Optional[CustodyRecord]:
        stored = self.backend.get(grant_id)
        if stored is None:
            self._event("miss", grant_id)
            return None
        record = self._open(grant_id, principal, stored.blob)
        if record is None:
            self._event("tamper", grant_id)
            return None
        self._event("get", grant_id)
        return record

    def rotate(self, grant_id: str, principal: OboPrincipal, **changes: Any) -> None:
        """An unleased change of the record (consent, re-consent). A refresh
        token rotation goes through ``begin_refresh`` / ``commit_refresh``."""
        current = self.get(grant_id, principal)
        if current is None:
            return
        self.put(grant_id, principal, self._rotated(current, changes))
        self._event("rotate", grant_id)

    @staticmethod
    def _rotated(current: CustodyRecord, changes: dict[str, Any]) -> CustodyRecord:
        new_refresh = changes.get("refresh_token")
        rotated = bool(new_refresh) and new_refresh != current.refresh_token
        return dataclasses.replace(
            current,
            **changes,
            rotations=current.rotations + (1 if rotated else 0),
        )

    # ---------- crash-safe, exclusive rotation ----------

    def begin_refresh(
        self, grant_id: str, principal: OboPrincipal, holder: str
    ) -> Optional[RefreshLease]:
        lease = self.backend.begin(
            grant_id, principal, holder, self.now_ms(), self.lease_ms
        )
        if lease is not None:
            self._event("begin", grant_id)
        return lease

    def commit_refresh(
        self, lease: RefreshLease, principal: OboPrincipal, **changes: Any
    ) -> bool:
        """Store the rotated record (``changes`` as for ``rotate``). False when
        custody was replaced or deleted since ``begin_refresh`` (a revocation
        won the race): nothing is stored."""
        stored = self.backend.get(lease.grant_id)
        current = self._open(lease.grant_id, principal, stored.blob) if stored else None
        if current is None:
            return False
        record = dataclasses.replace(
            self._rotated(current, changes), updated_ms=self.now_ms()
        )
        done = self.backend.commit(
            lease,
            principal,
            self._seal(lease.grant_id, principal, record),
            record.rotations,
        )
        if done:
            self._event("commit", lease.grant_id)
        return done

    def abort_refresh(self, lease: RefreshLease, principal: OboPrincipal) -> None:
        self.backend.abort(lease, principal)
        self._event("abort", lease.grant_id)

    def delete(self, grant_id: str, principal: Optional[OboPrincipal] = None) -> None:
        if self.backend.delete(grant_id, principal):
            self._event("delete", grant_id)

    def has(self, grant_id: str) -> bool:
        return self.backend.get(grant_id) is not None

    def export_ciphertext(self) -> dict[str, str]:
        """Wrapped keys and ciphertext only: contains no plaintext token."""
        return self.backend.export()

    def import_ciphertext(self, blob: dict[str, str]) -> None:
        self.backend.import_(blob)


__all__ = [
    "CustodyBackend",
    "CustodyEvent",
    "CustodyRecord",
    "DictCustody",
    "KmsPort",
    "LocalKms",
    "RefreshLease",
    "StreamCustody",
    "TokenCustody",
]

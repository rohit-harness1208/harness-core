"""Factories of the ``tool_store`` kernel plugin: ``memory``, ``file``, ``db``.

The kernel calls the one the client's ``config.yaml`` names (``tool_store``)
with the process clock and keeps the result for the process. Nothing connects
at import time: ``db`` borrows its sessions from ``database.engine.transaction``
on first use, which reads the database settings then.

Every store is sealed with the integrity key ring of the settings (finding
F-10): see ``domain/integrity.py``.
"""

from __future__ import annotations

from typing import Optional

from libs.logging.logging import get_logger

from control_plane.agent.adaptive.domain.errors import IntegrityError
from control_plane.agent.adaptive.domain.integrity import KeyRing
from control_plane.agent.adaptive.keyring import keyring_from_json, kms_decryptor
from control_plane.agent.adaptive.ports import Clock, ToolStore
from control_plane.agent.adaptive.store.db import DbToolStore
from control_plane.agent.adaptive.store.file import FileToolStore
from control_plane.agent.adaptive.store.memory import MemoryToolStore
from control_plane.config import get_settings

logger = get_logger(__name__)


def integrity_keys(*, required: bool = False) -> Optional[KeyRing]:
    """The key ring the settings describe. None only when none is configured
    and ``required`` is off (dev stores: memory and file; unkeyed, the store is
    trusted, which is finding F-10). The database store always requires one."""
    cfg = get_settings().orchestration
    plain = cfg.adaptive_integrity_keys
    wrapped = cfg.adaptive_integrity_wrapped_keys
    keys = keyring_from_json(
        plain.get_secret_value() if plain else None,
        cfg.adaptive_integrity_current,
        wrapped_json=wrapped.get_secret_value() if wrapped else None,
        decrypt=kms_decryptor(cfg.aws_region_for_kms) if wrapped else None,
        revoked=tuple(
            k.strip() for k in cfg.adaptive_integrity_revoked.split(",") if k.strip()
        ),
    )
    if keys is None:
        if required:
            raise IntegrityError(
                "the database tool store needs an integrity key ring and none is "
                "configured",
                hint="set ADAPTIVE_INTEGRITY_WRAPPED_KEYS (or the dev "
                "ADAPTIVE_INTEGRITY_KEYS)",
            )
        logger.warning(
            "adaptive tool store runs without integrity keys: anyone who can "
            "write the store can forge approvals"
        )
    return keys


def memory_store(clock: Clock) -> ToolStore:
    """Tools live for the process only (the default; tests and trials)."""
    return MemoryToolStore(clock, integrity_keys())


def file_store(clock: Clock) -> ToolStore:
    """One JSONL log per scope under ``ADAPTIVE_TOOL_STORE_PATH`` (dev only,
    single process)."""
    return FileToolStore(
        get_settings().orchestration.adaptive_tool_store_path,
        clock,
        integrity_keys(),
    )


def db_store(clock: Clock) -> ToolStore:
    """Tools in the Harness database (production)."""
    return DbToolStore(clock, keys=integrity_keys(required=True))


__all__ = ["db_store", "file_store", "integrity_keys", "memory_store"]

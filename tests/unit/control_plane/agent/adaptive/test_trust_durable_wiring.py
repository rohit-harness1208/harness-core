"""Config selection (memory | db) and the startup reconciliation job as the
worker registers it (per-client list)."""

import pytest

from control_plane.agent.adaptive.testing import FakeClock
from control_plane.agent.adaptive.trust.approvals import InMemoryToolApprovalStore
from control_plane.agent.adaptive.trust.db import (
    DbOutcomeLedger,
    DbToolApprovalStore,
    DurableExpiryClock,
)
from control_plane.agent.adaptive.trust.wiring import build_state
from control_plane.agent.adaptive.trust.writes import InMemoryOutcomeLedger
from control_plane.agent.runtime import adaptive_reconcile
from control_plane.clients.clientb import worker as clientb_worker
from control_plane.config.settings import AdaptiveTrustSettings
from control_plane.events import Job, JobRegistry
from control_plane.events.registry import UnknownJob


class TestSelection:
    def test_db_is_the_default_and_memory_stays_available(self, monkeypatch):
        monkeypatch.delenv("ADAPTIVE_TRUST_STATE_STORE", raising=False)
        assert AdaptiveTrustSettings().state_store == "db"
        clock = FakeClock()
        approvals, ledger, expiry = build_state("memory", clock)
        assert isinstance(approvals, InMemoryToolApprovalStore)
        assert isinstance(ledger, InMemoryOutcomeLedger)
        assert expiry is clock  # raw monotonic expiry, as before

    def test_db_is_chosen_by_the_env_var(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_TRUST_STATE_STORE", "db")
        assert AdaptiveTrustSettings().state_store == "db"
        approvals, ledger, expiry = build_state("db", FakeClock())  # nothing connects
        assert isinstance(approvals, DbToolApprovalStore)
        assert isinstance(ledger, DbOutcomeLedger)
        assert isinstance(expiry, DurableExpiryClock)

    def test_an_unknown_choice_is_refused(self, monkeypatch):
        monkeypatch.setenv("ADAPTIVE_TRUST_STATE_STORE", "redis")
        with pytest.raises(ValueError):
            AdaptiveTrustSettings()
        with pytest.raises(ValueError):
            build_state("redis", FakeClock())


class TestStartupJob:
    def test_the_job_is_registered_and_listed_for_clientb_only(self):
        registry = JobRegistry()
        adaptive_reconcile.register_jobs(registry, None)
        assert adaptive_reconcile.JOB_NAME in registry.names()
        assert adaptive_reconcile.JOB_NAME in clientb_worker.JOBS
        from control_plane.clients.gene import worker as gene_worker

        assert adaptive_reconcile.JOB_NAME not in gene_worker.JOBS

    async def test_only_clients_that_list_it_run_it(self):
        registry = JobRegistry()
        ran = []

        async def hook():
            ran.append(1)

        registry.add(Job("adaptive_reconcile", "", startup=hook))
        assert registry.job_startups([]) == []
        (listed,) = registry.job_startups(["adaptive_reconcile"])
        await listed()
        assert ran == [1]
        with pytest.raises(UnknownJob):
            registry.job_startups(["nope"])

    def test_a_startup_only_job_makes_no_queue_reader(self):
        from control_plane.events import EventBus

        registry = JobRegistry()
        registry.add(Job("adaptive_reconcile", "", startup=lambda: None))
        consumers = registry.consumers(EventBus(), {}, ["adaptive_reconcile"])
        assert consumers == []

    async def test_it_does_nothing_unless_trust_and_the_db_state_are_on(
        self, monkeypatch
    ):
        from control_plane.config.settings import reset_settings

        reset_settings()
        monkeypatch.setenv("ADAPTIVE_TRUST_ENABLED", "false")
        assert await adaptive_reconcile.reconcile_startup() is None
        reset_settings()
        monkeypatch.setenv("ADAPTIVE_TRUST_ENABLED", "true")
        monkeypatch.setenv("ADAPTIVE_TRUST_STATE_STORE", "memory")
        assert await adaptive_reconcile.reconcile_startup() is None
        monkeypatch.undo()
        reset_settings()

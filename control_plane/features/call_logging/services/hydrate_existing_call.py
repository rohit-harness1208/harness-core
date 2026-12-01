"""HydrateExistingCall — read an already-saved call from the CRM → form values.

For editing/viewing a call that's already logged: query its Call2 graph live from
the CRM and hand it to the tenant's reverse mapper (CRM record → form field ids).
Orchestration only; the SOQL + reverse map are tenant-owned.

Copied from ``integrations/v2/application/hydrate_existing_call.py``. Changes:
imports point at this feature's copies (and connectors' recorded copies);
nothing else changed.
"""

from typing import Awaitable, Callable

from libs.logging.logging import get_logger

from control_plane.connectors.crm.crm import (
    soql as _soql,  # noqa: F401 (parity import)
)
from control_plane.features.call_logging.domain.models.connection import (
    ConnectionConfig,
)
from control_plane.features.call_logging.domain.ports.call_hydrator import OWNED_KEYS
from control_plane.features.call_logging.domain.ports.crm_client import CrmClientPort
from control_plane.features.call_logging.domain.ports.crm_config import CrmConfigPort

logger = get_logger(__name__)


class HydrateExistingCall:
    def __init__(
        self,
        config: CrmConfigPort,
        client_factory: Callable[[ConnectionConfig], CrmClientPort],
        soql_factory: Callable[[str, str | None], str],
        mapper_factory: Callable[[str], Callable[[list, str | None], dict]],
        options_mapper_factory: Callable[[str], Callable[[list, str | None], dict]]
        | None = None,
        enricher_factory: Callable[
            [str], Callable[[CrmClientPort, dict], Awaitable[dict]]
        ]
        | None = None,
        family_root_resolver_factory: Callable[
            [str], Callable[[CrmClientPort, str, str], Awaitable[str]]
        ]
        | None = None,
    ):
        self._config = config
        self._client_factory = client_factory
        self._soql = (
            soql_factory  # (session_id, external_call_id) -> SOQL (tenant reads)
        )
        self._mapper = mapper_factory  # tenant -> (records -> values)
        self._options_mapper = (
            options_mapper_factory  # tenant -> (records, persona -> display options)
        )
        # tenant -> async (client, values) -> values. An optional post-map step for
        # data the call graph doesn't carry (e.g. the BRC ship-to address).
        self._enricher = enricher_factory
        # tenant -> async (client, external_call_id) -> external_call_id. Resolves
        # UP to the real family root before the main graph read, in case the given
        # id is itself a non-primary attendee's own child call (our stored anchor
        # for a session isn't guaranteed to be the true parent — see
        # submit_post_call.py's anchor-resolution fix). Optional + best-effort: a
        # tenant with no such concept (or a failed lookup) just uses the id as-is.
        self._family_root_resolver = family_root_resolver_factory

    async def execute(
        self,
        tenant: str,
        session_id: str,
        external_call_id: str | None = None,
        persona: str | None = None,
    ) -> dict | None:
        """Read the saved call graph once → ``{"values": ..., "options": ...,
        "owned_keys": [...]}`` where ``options`` are display labels for the view-only
        render (empty when no options mapper) and ``owned_keys`` names the form fields
        the mapper considered, empty-or-not (see below). ``external_call_id`` lets the read find a call that never carries our
        Medforce stamp (e.g. a rep-confirmed scheduled call, not created by Harness).
        ``persona`` is the CALLING session's own persona (e.g. CallContext.persona) —
        passed through to the mapper for tenants whose reverse-map needs it (one client:
        deciding which duration field to read on a record whose RecordType alone
        no longer distinguishes personas — see hydrate.py). Returns None if nothing
        found / read failed."""
        try:
            connection = self._config.get_connection(tenant)
            client = self._client_factory(connection)
            if external_call_id and self._family_root_resolver is not None:
                resolve = self._family_root_resolver(tenant)
                if resolve is not None:
                    try:
                        external_call_id = await resolve(
                            client, external_call_id, session_id
                        )
                    except Exception as e:
                        logger.warning(
                            "[hydrate_existing_call] family-root resolve failed: %s", e
                        )
            records = await client.query(self._soql(session_id, external_call_id))
            if not records:
                return None
            values = self._mapper(tenant)(records, persona) or None
            if not values:
                return None
            if self._enricher is not None:
                enrich = self._enricher(tenant)  # None when the tenant defines none
                if enrich is not None:
                    try:
                        values = await enrich(client, values) or values
                    except Exception as e:  # never block the form
                        logger.warning("[hydrate_existing_call] enrich failed: %s", e)
            options = {}
            if self._options_mapper is not None:
                try:
                    options = self._options_mapper(tenant)(records, persona) or {}
                except Exception as e:
                    logger.warning("[hydrate_existing_call] options map failed: %s", e)
            # Which form fields the tenant mapper actually CONSIDERED — including
            # ones it found empty in CRM and compacted away. The caller needs this
            # to tell "CRM says empty" apart from "the mapper never looked", which
            # a plain dict merge over a prefilled baseline cannot do on its own
            # (see the owned-keys contract in the ClientA hydrate mapper). Private on
            # the values dict; stripped here so it never reaches the FE. Tenants
            # that don't report it simply get an empty set, i.e. today's behaviour.
            # Contract + key name: domain/ports/call_hydrator.py.
            owned = values.pop(OWNED_KEYS, None) or []
            return {"values": values, "options": options, "owned_keys": owned}
        except Exception as e:  # never block the form — fall back to session prefill
            logger.warning("[hydrate_existing_call] failed for %s: %s", session_id, e)
            return None

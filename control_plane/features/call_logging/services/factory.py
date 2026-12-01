"""Composition root — wire a use-case bundle with its adapters.

`resolve_crm(provider, tenant)` is the ONLY place the CRM vendor is named. It
maps ``provider="crm"`` to the crm_v2 adapters + SDK registry and returns the
fully-wired use-cases. Unknown provider → `UnknownProvider` (routes → 400).

Copied from ``integrations/v2/composition/factory.py``. Changes:
``SLACK_WEBHOOK_URL``, ``ENVIRONMENT`` and ``WEB_APPLICATION_URL`` come from
Settings (``notifications.slack_webhook_url``, ``deployment.environment``,
``crm.web_application_url``); imports point at this feature's copies.
The client's CRM v2 code comes from its pack (``crm_v2_pack``), and the
provider registry is built over the client packs (``build_default_registry``),
as the old ``libs.tenant_configs.<x>.crm_v2`` lookups and
``libs.integrations.crm_v2.activate`` did (client packs step 2).
"""

from dataclasses import dataclass, field

from control_plane.config import get_settings
from control_plane.features.call_logging.domain.ports.crm_call_log import CrmCallLogPort
from control_plane.features.call_logging.services.adapters.composite_writer import (
    CompositeWriter,
)
from control_plane.features.call_logging.services.adapters.crm_call_log_adapter import (
    CrmCallLogAdapter,
)
from control_plane.features.call_logging.services.adapters.db_identity_resolver import (
    DbIdentityResolver,
)
from control_plane.features.call_logging.services.adapters.tenant_form_provider import (
    TenantFormProvider,
)
from control_plane.features.call_logging.services.adapters.tenant_settings_config import (
    TenantSettingsConfig,
)
from control_plane.features.call_logging.services.adapters.crm_client import (
    CrmClientAdapter,
)
from control_plane.features.call_logging.services.adapters.crm_planned_calls import (
    CrmPlannedCallsAdapter,
)
from control_plane.features.call_logging.services.adapters.crm_provider import (
    CrmProviderAdapter,
)
from control_plane.features.call_logging.services.adapters.crm_reads import (
    CrmReadsAdapter,
)
from control_plane.features.call_logging.services.build_prefill import BuildPrefill
from control_plane.features.call_logging.services.build_record_link import (
    BuildRecordLink,
)
from control_plane.features.call_logging.services.crm_notifier import (
    CrmNotifier,
    NullNotifier,
    SlackNotifier,
    is_usable_webhook_url,
)
from control_plane.features.call_logging.services.crm_v2_pack import (
    build_default_registry,
    crm_v2_pack,
)
from control_plane.features.call_logging.services.get_calendar import GetCalendar
from control_plane.features.call_logging.services.get_call_prompt_context import (
    GetCallPromptContext,
)
from control_plane.features.call_logging.services.get_form_definition import (
    GetFormDefinition,
)
from control_plane.features.call_logging.services.hydrate_existing_call import (
    HydrateExistingCall,
)
from control_plane.features.call_logging.services.read_ops import (
    GetCrmOptions,
    GetEntityValue,
    HcoLookup,
    ValidateHcoTerritory,
    ValidateTerritory,
)
from control_plane.features.call_logging.services.reconcile_call_status import (
    ReconcileCallStatus,
)
from control_plane.features.call_logging.services.resolve_call_type import (
    ResolveCallType,
)
from control_plane.features.call_logging.services.save_draft import SaveDraft
from control_plane.features.call_logging.services.submit_post_call import SubmitPostCall

_SUPPORTED_PROVIDERS = {"crm"}
_registry = None  # built once (scans tenant_configs)


class UnknownProvider(Exception):
    """Raised for a CRM provider the product layer doesn't support."""


@dataclass
class CrmServices:
    get_form_definition: GetFormDefinition
    get_crm_options: GetCrmOptions
    submit_post_call: SubmitPostCall
    save_draft: SaveDraft
    validate_territory: ValidateTerritory
    validate_hco_territory: ValidateHcoTerritory
    hco_lookup: HcoLookup
    get_entity_value: GetEntityValue
    build_prefill: BuildPrefill
    hydrate_existing_call: HydrateExistingCall
    reconcile_call_status: ReconcileCallStatus
    build_record_link: BuildRecordLink
    resolve_call_type: ResolveCallType
    get_calendar: GetCalendar
    get_call_prompt_context: GetCallPromptContext
    # The CRM mapping (id -> display name) reverse lookup — used by the route layer
    # to backfill labels for locally-drafted account/hco/co-attendee ids that have
    # no other source of a display name (see crm.py's _embed_local_draft_labels)
    identity: DbIdentityResolver
    # Exposed so callers OUTSIDE the submit flow (e.g. the VAPI proxy, when a
    # session starts FOR a known CRM call via the calendar's "Start Call") can
    # also record a call-log row — same port submit_post_call already uses.
    call_log: CrmCallLogPort
    # The `provider` value crm_call_records rows are keyed by (e.g.
    # "crm-salesforce") — tenant-owned, resolved once here so callers never
    # need to name it themselves.
    call_log_provider: str
    # CRM submit outcome notifier (Slack when configured, else a no-op). Shared
    # with submit_post_call; exposed so the route layer can report an exception
    # that escapes the use-case (submit.unhandled_exception).
    notifier: CrmNotifier = field(default_factory=NullNotifier)


def build_notifier() -> CrmNotifier:
    """Slack when ``SLACK_WEBHOOK_URL`` holds a real webhook (the same env var the
    v1 post-call notifier reads), else a silent no-op. Gated on webhook presence
    only — no tenant setting or feature flag, matching v1."""
    settings = get_settings()
    secret = settings.notifications.slack_webhook_url
    webhook_url = secret.get_secret_value() if secret else None
    if not is_usable_webhook_url(webhook_url):
        return NullNotifier()
    return SlackNotifier(
        webhook_url,
        environment=settings.deployment.environment or "unknown",
        dashboard_url=crm_dashboard_url(),
    )


def crm_dashboard_url() -> str | None:
    """Admin CRM overview (logged payloads per call) for this deployment's web app,
    from ``WEB_APPLICATION_URL`` — None when unset, so no button is shown."""
    base = (get_settings().crm.web_application_url or "").strip().rstrip("/")
    return f"{base}/dashboard?view=crm-overview" if base else None


def _get_registry():
    global _registry
    if _registry is None:
        _registry = build_default_registry()
    return _registry


def resolve_crm(provider: str, tenant: str) -> CrmServices:
    """Wire the CRM use-cases for a (provider, tenant)."""
    if (provider or "").strip().lower() not in _SUPPORTED_PROVIDERS:
        raise UnknownProvider(provider)

    registry = _get_registry()
    crm_provider = CrmProviderAdapter(tenant, registry)
    config = TenantSettingsConfig()
    client_factory = lambda conn: CrmClientAdapter(conn)  # noqa: E731
    # WRITE transport: the composite envelope goes out over the read client's OAuth
    # composite endpoint by default; a config-declared api-key signal endpoint posts
    # elsewhere. Selected from tenant config inside the writer — no tenant branch here.
    writer_factory = lambda transport, client: CompositeWriter(  # noqa: E731
        transport, sf_submit=client.submit_composite
    )
    reads_factory = lambda t, client: CrmReadsAdapter(t, client)  # noqa: E731
    mapper_factory = lambda t, p: (  # noqa: E731
        crm_v2_pack(t.strip().lower()).prefill().resolve_mapper(p)
    )
    _t = tenant.strip().lower()
    existing_call_soql = lambda session_id, external_call_id=None: (  # noqa: E731
        crm_v2_pack(_t).reads().existing_call_graph_soql(session_id, external_call_id)
    )
    hydrate_factory = lambda t: (  # noqa: E731
        crm_v2_pack(t.strip().lower()).hydrate().hydrate_form_values
    )
    hydrate_options_factory = lambda t: (  # noqa: E731
        crm_v2_pack(t.strip().lower()).hydrate().hydrate_display_options
    )
    # Optional async post-map enrichment (e.g. resolve the BRC ship-to address the
    # call graph doesn't carry). Absent tenants just skip it.
    hydrate_enricher_factory = lambda t: (  # noqa: E731
        getattr(
            crm_v2_pack(t.strip().lower()).hydrate(),
            "enrich_form_values",
            None,
        )
    )

    # Optional: resolve a hydrate call's given external_call_id UP to the real
    # family root before the main graph read, in case it's itself a non-primary
    # attendee's own child call (our stored anchor for a session isn't
    # guaranteed to be the true parent). Absent tenants (no family_root_soql /
    # parse_family_root in reads.py) just get None — hydrate uses the id as-is.
    def hydrate_family_root_resolver_factory(t):
        reads_module = crm_v2_pack(t.strip().lower()).reads()
        soql_fn = getattr(reads_module, "family_root_soql", None)
        parse_fn = getattr(reads_module, "parse_family_root", None)
        if not (soql_fn and parse_fn):
            return None

        async def _resolve(client, external_call_id, session_id):
            records = await client.query(soql_fn(external_call_id))
            return parse_fn(records, external_call_id, session_id)

        return _resolve

    # Optional: a spoken combo/acronym brand mention -> its real marketed brand
    # name(s) (BuildPrefill._resolve_products), from the tenant's own terminology
    # module. Absent tenants (no terminology.py, or no expand_combo_brand in it)
    # just get None — BuildPrefill falls back to exact-name matching only.
    try:
        brand_alias_resolver = getattr(
            crm_v2_pack(_t).terminology(),
            "expand_combo_brand",
            None,
        )
    except ModuleNotFoundError:
        brand_alias_resolver = None
    call_status_soql = lambda session_id, external_call_id=None: (  # noqa: E731
        crm_v2_pack(_t).reads().call_status_soql(session_id, external_call_id)
    )
    parse_call_status = crm_v2_pack(_t).reads().parse_call_status
    identity = DbIdentityResolver()
    # Call log: persist every Save/Submit (S3 request/response bodies + a
    # latest-state row in crm_call_records). Best-effort — never blocks a submit.
    call_log = CrmCallLogAdapter()
    # "View in CRM" deep-link resolver (base/template from tenant_settings). Shared by
    # the form load and the submit response so the link is identical everywhere.
    build_record_link = BuildRecordLink(config)
    notifier = build_notifier()
    submit_post_call = SubmitPostCall(
        crm_provider,
        config,
        client_factory=client_factory,
        writer_factory=writer_factory,
        call_log=call_log,
        record_url_fn=build_record_link.execute,
        notifier=notifier,
    )
    return CrmServices(
        get_form_definition=GetFormDefinition(TenantFormProvider(tenant)),
        get_crm_options=GetCrmOptions(config, client_factory, reads_factory, identity),
        submit_post_call=submit_post_call,
        save_draft=SaveDraft(crm_provider, submit_post_call),
        validate_territory=ValidateTerritory(config, client_factory, reads_factory),
        validate_hco_territory=ValidateHcoTerritory(
            config, client_factory, reads_factory
        ),
        hco_lookup=HcoLookup(config, client_factory, reads_factory),
        get_entity_value=GetEntityValue(config, client_factory, reads_factory),
        build_prefill=BuildPrefill(
            config,
            client_factory,
            reads_factory,
            mapper_factory,
            identity,
            brand_alias_resolver=brand_alias_resolver,
        ),
        hydrate_existing_call=HydrateExistingCall(
            config,
            client_factory,
            existing_call_soql,
            hydrate_factory,
            options_mapper_factory=hydrate_options_factory,
            enricher_factory=hydrate_enricher_factory,
            family_root_resolver_factory=hydrate_family_root_resolver_factory,
        ),
        reconcile_call_status=ReconcileCallStatus(
            config, client_factory, call_status_soql, parse_call_status
        ),
        build_record_link=build_record_link,
        resolve_call_type=ResolveCallType(crm_provider),
        get_calendar=GetCalendar(
            config,
            client_factory,
            planned_calls_factory=lambda t, client: CrmPlannedCallsAdapter(t, client),
            record_url_fn=build_record_link.execute,
        ),
        get_call_prompt_context=GetCallPromptContext(
            config, client_factory, reads_factory
        ),
        identity=identity,
        call_log=call_log,
        call_log_provider=crm_provider.call_log_provider(),
        notifier=notifier,
    )

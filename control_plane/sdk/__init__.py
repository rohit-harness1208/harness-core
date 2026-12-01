"""The client-pack SDK: the one public menu a client pack imports.

A client pack (``control_plane/clients/<client>/``) holds everything specific
to one client. Core never names a client; it asks the deployed client's pack
through extension points. This module is the whole surface between the two.

The rule: a pack imports only ``control_plane.sdk`` (plus third-party
libraries and its own modules). Not the rest of ``control_plane``, not
``libs``, not the old app packages, and not another pack (the only exceptions
are the temporary legacy files of packs not yet moved, listed in the contracts'
``ignore_imports``). import-linter enforces it (``src/pyproject.toml``:
"client packs import only the sdk" and a no-libs contract per moved pack);
architecture tests also catch ``libs.`` module paths written as strings.

What it exports, in three groups:

- Extension points to implement and register: the abstract classes core asks a
  pack for, e.g. ``ToolProvider`` (the pack's agent tools: ``BaseTool``s,
  LangChain ones wrapped in ``LangChainTool``, each declaring the session
  values it ``Need``s; core's builtin tools are placed with ``BuiltinRef``
  and ``python_executor`` is scoped with ``CodeScope``), ``UserDirectory``, ``CrmV2Pack``,
  ``SessionWorkflow``, ``VoiceAgentConfig``, ``TenantConfigSource``, and the
  prompt bases (``AgentPrompt``, ``VoiceAgentPrompt``, ``PromptBuilder``,
  ``BasePromptProvider``, the ``Section`` parts) and ``SkillLibrary`` (a
  pack's ``SKILL.md`` files).
  How a pack shapes its own prompt kinds (per-channel pre-call, post-call,
  summaries) or composes its wording is its own code.
  A pack's ``extensions.py`` registers its classes on the
  ``ExtensionRegistry``.
- Core services and connectors to call: settings, database transactions, the
  LLM gateway, CRM / identity / voice connectors, the event bus, tenancy
  lookups (``client_extensions``, ``get_tenant_context``), auth dependencies
  for a pack's own routes, and the feature services packs reuse
  (``Conversations``, ``SmartRoutingService``, ...).
- Shared models and helpers: data classes and small functions both sides use
  (CRM form and request models, smart-routing models, prompt parts, redaction
  and parsing helpers).

Versioning: ``SDK_VERSION`` is the semver of this surface. A pack declares
the range it was written for in ``config.yaml`` (``sdk: ">=1.0,<2"``) and
startup refuses a core outside it (``check_sdk_compat``). Names are only
removed in a major version, after at least one minor release in which they are
marked with ``deprecated``. ``tests/unit/control_plane/sdk`` snapshots every
exported signature, so a breaking change cannot slip in by accident.

Test helpers for pack authors (``ScriptedModel``, ``FakeSandbox``, a one-call
scripted turn) live in ``control_plane.sdk.testing``; the conformance suite a
delivery repo runs against its pack in ``control_plane.sdk.conformance``.

Only names in ``__all__`` are public. Anything else reachable from here (a
module attribute, a name imported for internal use) is not part of the
contract and may change without notice; ask for it to be exported instead.
"""

from control_plane.agent.adaptive import Capability as ToolCapability
from control_plane.agent.adaptive import (
    DesignSystem,
    FileSeedCatalog,
    SeedCatalog,
    ToolStore,
)
from control_plane.agent.adaptive.catalog import (
    CatalogSource,
    CatalogSourceProvider,
)
from control_plane.agent.adaptive.catalog import (
    Entity as CatalogEntity,
)
from control_plane.agent.adaptive.catalog import (
    Field as CatalogField,
)
from control_plane.agent.adaptive.catalog import (
    Relation as CatalogRelation,
)
from control_plane.agent.adaptive.catalog.sources.sql import SqlSource
from control_plane.agent.adaptive.domain.events import (
    Actor,
    Envelope,
    EventBody,
    ToolCall,
    ToolResult,
    ToolVersionEvent,
)
from control_plane.agent.adaptive.domain.events import Event as ToolEvent
from control_plane.agent.adaptive.domain.scope import Scope as ToolScope
from control_plane.agent.adaptive.ports import (
    Approval,
    ApprovalRequest,
    Approver,
    Clock,
    IdGen,
    Snapshot,
    ToolExecutor,
)
from control_plane.agent.context.models import StructuredDataRefresh
from control_plane.agent.kernel import run_in_sandbox as run_python_with_sandbox
from control_plane.agent.runtime.base import AgentRuntime, RunFinished
from control_plane.agent.session.base import SessionStore
from control_plane.agent.tools.base import BaseTool, Need
from control_plane.agent.tools.builtin import BuiltinRef, builtin_tool_spec
from control_plane.agent.tools.builtin.python_executor import CodeScope, PreparedCode
from control_plane.agent.tools.code_execution import CodeExecution
from control_plane.agent.tools.code_summary import get_summary as python_code_summary
from control_plane.agent.tools.injector import ToolInjector
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.agent.tools.location import coerce_lat_lng
from control_plane.agent.tools.redaction import (
    redact_pii_regex,
    redact_transcript_with_phrases,
)
from control_plane.agent.tools.registry import ToolProvider
from control_plane.agent.tools.spec import ToolSpec
from control_plane.auth.dependencies import (
    OptionalUser,
    get_access_service,
    get_authenticated_user,
    require_scope,
)
from control_plane.auth.domain.errors import AuthError
from control_plane.auth.domain.roles import BASE_APPLICATION_ROLES
from control_plane.auth.services.access import (
    PRECALL_USAGE_FLAG_KEY,
    AccessService,
    require_tenant,
)
from control_plane.auth.services.users import UserLookupService
from control_plane.config import get_settings
from control_plane.connectors.alerts import AlertSource, PollPageResult
from control_plane.connectors.crm import (
    CompositeResult,
    CrmConnector,
    Picklist,
    PicklistValue,
)
from control_plane.connectors.crm.crm import (
    CrmCredentials,
    CrmCrmConnector,
    reconcile,
    soql,
)
from control_plane.connectors.crm.crm.base_provider import (
    CrmProviderV2,
)
from control_plane.connectors.crm.crm.request import (
    DiscussedProduct,
    PostCallRequestV2,
    RequestHcp,
)
from control_plane.connectors.identity import IdentityConnector, IdentityUser, Tokens
from control_plane.connectors.llm import (
    LlmConfig,
    LlmConnector,
    LlmGateway,
    LlmNotConfigured,
    PromptedModel,
)
from control_plane.connectors.llm.tracing import flush_langfuse
from control_plane.connectors.sandbox import Sandbox
from control_plane.connectors.search import get_opensearch_client
from control_plane.connectors.search.indexer import index_session_for_search
from control_plane.connectors.storage.s3_browse import browse_storage
from control_plane.connectors.voice import (
    VoiceCall,
    VoiceConnector,
    VoiceConnectorError,
)
from control_plane.database.engine import async_transaction, transaction
from control_plane.database.fuzzy_search import fuzzy_params, fuzzy_score, fuzzy_where
from control_plane.database.tables import mapped_table_names
from control_plane.events import EventBus, SqsTransport
from control_plane.events.sentry import (
    capture_message,
    inject_sentry_trace_into_sqs_attributes,
)
from control_plane.features.analytics.extension_points import FeatureExtractionFiles
from control_plane.features.analytics.repositories.feature_extractions import (
    FeatureExtractionRepository,
)
from control_plane.features.call_logging.domain.events import PostCallSubmitted
from control_plane.features.call_logging.domain.forms import Action as FormAction
from control_plane.features.call_logging.domain.forms import Field as FormField
from control_plane.features.call_logging.domain.forms import FormDefinition
from control_plane.features.call_logging.domain.forms import Section as FormSection
from control_plane.features.call_logging.domain.models.call_log import CallLogEntry
from control_plane.features.call_logging.domain.ports.call_hydrator import (
    OWNED_KEYS as HYDRATOR_OWNED_KEYS,
)
from control_plane.features.call_logging.extension_points import CrmV2Pack
from control_plane.features.call_logging.services.adapters.tenant_settings_config import (  # noqa: E501
    TenantSettingsConfig,
)
from control_plane.features.call_logging.services.adapters.crm_client import (
    CrmClientAdapter,
)
from control_plane.features.call_logging.services.adapters.crm_planned_calls import (  # noqa: E501
    CrmPlannedCallsAdapter,
)
from control_plane.features.call_logging.services.stores import (
    crm_call_records,
    external_crm_mappings,
)
from control_plane.features.conversations import Conversations
from control_plane.features.conversations.domain.session_search import (
    SearchUnavailableError,
    SessionSearchProvider,
)
from control_plane.features.conversations.extension_points import SessionWorkflow
from control_plane.features.conversations.repositories.sessions import (
    _row_to_search_hit as session_search_hit,
)
from control_plane.features.conversations.services.session_title import (
    generate_and_save_session_title,
)
from control_plane.features.field_insights.domain.card_scope import filter_for_scope
from control_plane.features.field_insights.domain.smart_routing import (
    Flags,
    GeoPoint,
    HcpDetail,
    Itinerary,
    Label,
    MapCard,
    MapDirective,
    Pin,
    SiteDetail,
    TerritoryEntity,
    TerritoryMap,
    UnmappedItem,
    make_pin_id,
    parse_pin_id,
)
from control_plane.features.field_insights.extension_points import (
    HcpDirectorySource,
    LiveAlertSource,
    NormalizedAlert,
    SmartRoutingSource,
)
from control_plane.features.field_insights.extension_points import (
    PollPageResult as LiveAlertPage,
)
from control_plane.features.field_insights.services.smart_routing.google_routing_service import (  # noqa: E501
    GoogleRoutingService,
)
from control_plane.features.field_insights.services.smart_routing.routing_types import (  # noqa: E501
    RoutingUnavailable,
)
from control_plane.features.field_insights.services.smart_routing.smart_routing_service import (  # noqa: E501
    SmartRoutingService,
    to_map_card,
)
from control_plane.features.notifications.domain.data_models import MessageMap
from control_plane.features.notifications.extension_points import (
    NotificationChannels,
)
from control_plane.features.notifications.services.enqueue import NotificationEnqueue
from control_plane.features.voice.domain.eager_tool_resolution import (
    build_eager_tool_resolution_messages,
)
from control_plane.features.voice.extension_points import (
    PostCallVoiceHooks,
    S2SCallConfig,
    SessionExtractForms,
    VoiceAgentConfig,
    VoiceTools,
)
from control_plane.features.voice.services.pre_selected_context import (
    normalize_pre_selected_hcps,
)
from control_plane.prompts.agent import AgentPrompt, AppendOnlyError, VoiceAgentPrompt
from control_plane.prompts.base import PromptBuilder, RenderedPrompt
from control_plane.prompts.context import Channel, PromptContext, VisitInputs
from control_plane.prompts.layout import Layout, PromptTemplateError
from control_plane.prompts.provider import BasePromptProvider
from control_plane.prompts.section import Fill, FirstOf, Live, Part, Section, Wrap
from control_plane.prompts.session_input import session_extract_input
from control_plane.prompts.shared_prompts import (
    ConversationLogRating,
    log_rating_prompt,
)
from control_plane.prompts.skills import Skill, SkillError, SkillLibrary
from control_plane.sdk.markdown_provider import MarkdownPromptProvider
from control_plane.sdk.pack_defaults import ConfigUserDirectory
from control_plane.tenancy.domain.client_config import (
    AdaptiveConfig,
    ClientConfig,
    DesignSystemConfig,
    UsersConfig,
)
from control_plane.tenancy.domain.extensions import ExtensionRegistry, MissingExtension
from control_plane.tenancy.domain.personas import Persona, PersonaAssignment
from control_plane.tenancy.domain.sdk_version import (
    SDK_VERSION,
    SdkDeprecationWarning,
    SdkIncompatible,
    check_sdk_compat,
    deprecated,
    sdk_supports,
)
from control_plane.tenancy.domain.tenant_config_source import TenantConfigSource
from control_plane.tenancy.domain.tenant_context import TenantContext
from control_plane.tenancy.domain.text_normalizer import TextNormalizer
from control_plane.tenancy.domain.user_attributes import UserAttributeSource
from control_plane.tenancy.domain.user_directory import UserDirectory
from control_plane.tenancy.services.extensions import client_extensions
from control_plane.tenancy.services.tenant_context import get_tenant_context
from control_plane.tenancy.services.tenant_ids import get_tenant_id_by_name

__all__ = [
    # versioning (see the module docstring)
    "SDK_VERSION",
    "SdkDeprecationWarning",
    "SdkIncompatible",
    "check_sdk_compat",
    "deprecated",
    "sdk_supports",
    # config-first packs: the defaults core registers from a config alone
    "AdaptiveConfig",
    "ConfigUserDirectory",
    "DesignSystemConfig",
    "UsersConfig",
    "MarkdownPromptProvider",
    # ports a custom adapter implements, and the adaptive agent's event types
    "Actor",
    "Approval",
    "ApprovalRequest",
    "Approver",
    "Clock",
    "Envelope",
    "EventBody",
    "IdGen",
    "Snapshot",
    "ToolCall",
    "ToolEvent",
    "ToolExecutor",
    "ToolResult",
    "ToolScope",
    "ToolVersionEvent",
    "BASE_APPLICATION_ROLES",
    "UserLookupService",
    "get_opensearch_client",
    "async_transaction",
    "transaction",
    "fuzzy_params",
    "fuzzy_score",
    "fuzzy_where",
    "mapped_table_names",
    "TenantSettingsConfig",
    "CrmClientAdapter",
    "CrmPlannedCallsAdapter",
    "crm_call_records",
    "session_search_hit",
    "filter_for_scope",
    "Flags",
    "GeoPoint",
    "HcpDetail",
    "Itinerary",
    "Label",
    "MapCard",
    "MapDirective",
    "Pin",
    "SiteDetail",
    "TerritoryEntity",
    "TerritoryMap",
    "UnmappedItem",
    "make_pin_id",
    "parse_pin_id",
    "GoogleRoutingService",
    "RoutingUnavailable",
    "SmartRoutingService",
    "to_map_card",
    "CodeExecution",
    "coerce_lat_lng",
    "python_code_summary",
    "run_python_with_sandbox",
    "client_extensions",
    "get_tenant_id_by_name",
    "get_tenant_context",
    "CallLogEntry",
    "Conversations",
    "CrmV2Pack",
    "DiscussedProduct",
    "EventBus",
    "FormAction",
    "FormDefinition",
    "FormField",
    "FormSection",
    "HYDRATOR_OWNED_KEYS",
    "PostCallRequestV2",
    "PostCallSubmitted",
    "RequestHcp",
    "SqsTransport",
    "CrmProviderV2",
    "external_crm_mappings",
    "get_settings",
    "reconcile",
    "soql",
    "VoiceTools",
    "VoiceAgentConfig",
    "S2SCallConfig",
    "normalize_pre_selected_hcps",
    "UserDirectory",
    "TextNormalizer",
    "TenantConfigSource",
    "SmartRoutingSource",
    "SessionWorkflow",
    "SessionSearchProvider",
    "SearchUnavailableError",
    "NotificationChannels",
    "LiveAlertSource",
    "HcpDirectorySource",
    "ToolProvider",
    "DesignSystem",
    "FileSeedCatalog",
    "SeedCatalog",
    "StructuredDataRefresh",
    "AlertSource",
    "AgentPrompt",
    "VoiceAgentPrompt",
    "AppendOnlyError",
    "BasePromptProvider",
    "Channel",
    "ClientConfig",
    "CompositeResult",
    "CrmConnector",
    "ExtensionRegistry",
    "Fill",
    "FirstOf",
    "IdentityConnector",
    "IdentityUser",
    "Layout",
    "Live",
    "LlmConfig",
    "LlmConnector",
    "LlmGateway",
    "LlmNotConfigured",
    "MissingExtension",
    "Part",
    "Persona",
    "PersonaAssignment",
    "Picklist",
    "PicklistValue",
    "PollPageResult",
    "PromptedModel",
    "PostCallVoiceHooks",
    "PromptBuilder",
    "PromptContext",
    "PromptTemplateError",
    "RenderedPrompt",
    "Section",
    "Skill",
    "SkillError",
    "SkillLibrary",
    "TenantContext",
    "UserAttributeSource",
    "Tokens",
    "CrmCredentials",
    "CrmCrmConnector",
    "VisitInputs",
    "VoiceCall",
    "VoiceConnector",
    "VoiceConnectorError",
    "Wrap",
    "session_extract_input",
    # client packs step 5a
    "ConversationLogRating",
    "FeatureExtractionFiles",
    "FeatureExtractionRepository",
    "LiveAlertPage",
    "MessageMap",
    "NormalizedAlert",
    "NotificationEnqueue",
    "SessionExtractForms",
    "browse_storage",
    "build_eager_tool_resolution_messages",
    "capture_message",
    "flush_langfuse",
    "generate_and_save_session_title",
    "index_session_for_search",
    "inject_sentry_trace_into_sqs_attributes",
    "log_rating_prompt",
    "redact_pii_regex",
    "redact_transcript_with_phrases",
    # the agent harness's sockets (control_plane.agent): a pack's tools, and
    # the plugin base classes a pack may implement
    "AgentRuntime",
    "BaseTool",
    "LangChainTool",
    "Need",
    "RunFinished",
    "Sandbox",
    "SessionStore",
    "ToolInjector",
    "ToolCapability",
    "ToolSpec",
    "ToolStore",
    "CatalogSource",
    "CatalogSourceProvider",
    "CatalogEntity",
    "CatalogField",
    "CatalogRelation",
    "SqlSource",
    # core's builtin tools: a pack places them in its lists (BuiltinRef),
    # reads their spec for its voice declarations, and scopes
    # python_executor to its data layer (CodeScope)
    "BuiltinRef",
    "CodeScope",
    "PreparedCode",
    "builtin_tool_spec",
    # client packs step 5b: auth for the pack's own routes (clients/<x>/api/)
    "AccessService",
    "AuthError",
    "OptionalUser",
    "PRECALL_USAGE_FLAG_KEY",
    "get_access_service",
    "get_authenticated_user",
    "require_scope",
    "require_tenant",
]

"""Typed settings for control_plane, read from environment variables.

This is the only module in control_plane/ that reads the environment, and it
reads nothing at import time. The entry points are ``load_settings()`` (a
fresh object) and ``get_settings()`` (the cached one); their errors are a
redacted ``SettingsError`` keyed by variable name. Constructing ``Settings()``
directly gives pydantic's unredacted error instead. ``.env`` files are never
read; loading them is the entrypoints' job.

Each leaf field names its environment variable with ``_env("NAME", ...)``
(its ``validation_alias``); the names are the ones the old code reads.

- A blank variable, or one set to ``not-provided`` (the CDK placeholder for
  optional values), counts as unset. Other values are stripped.
- Booleans use pydantic's parsing: ``1/0``, ``true/false``, ``yes/no``,
  ``on/off`` and ``t/f``, ``y/n``, in any case.
- Lists are comma-separated; entries are stripped and empty entries dropped.
- Only a field's own variable is read, never JSON-decoded. A stray variable
  named after a group (such as ``aad``) is an error.

Groups are built one after another, so an error reports only the first failing
group's problems. Defaults and the old call sites that disagree with them are
recorded on the config/ page of the "Harness Modular Refactor" Notion page.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    Json,
    SecretStr,
    ValidationError,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

UNSET_SENTINEL = "not-provided"


def _parse_list(value: Any) -> Any:
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    return value


EnvList = Annotated[tuple[str, ...], BeforeValidator(_parse_list)]


_RAW = "raw_env"


def _env(name: str, default: Any = ..., *, raw: bool = False, **kwargs: Any) -> Any:
    """A field read from environment variable ``name``.

    Without a default the variable is required. ``raw=True`` keeps the value
    exactly as set, like the old ``os.getenv`` readers: a blank value or the
    infra ``not-provided`` sentinel is a value (not "unset"), and it is not
    stripped. Only an unset variable gets the default.
    """
    if raw:
        kwargs["json_schema_extra"] = {
            **kwargs.get("json_schema_extra", {}),
            _RAW: True,
        }
    return Field(default, validation_alias=name, **kwargs)


def _raw_names(model: type[BaseModel]) -> set[str]:
    return {
        str(info.validation_alias)
        for info in model.model_fields.values()
        if isinstance(info.json_schema_extra, dict) and info.json_schema_extra.get(_RAW)
    }


class _Group(BaseSettings):
    model_config = SettingsConfigDict(
        frozen=True, extra="forbid", case_sensitive=True, enable_decoding=False
    )

    @model_validator(mode="before")
    @classmethod
    def _drop_unset(cls, data: Any) -> Any:
        """Drop unset strings and strip the rest; ``raw`` fields are untouched."""
        if not isinstance(data, dict):
            return data
        raw = _raw_names(cls)
        return {
            key: value.strip() if isinstance(value, str) and key not in raw else value
            for key, value in data.items()
            if key in raw
            or not isinstance(value, str)
            or value.strip() not in ("", UNSET_SENTINEL)
        }


def _is_group(model: type[BaseModel], field_name: str) -> bool:
    info = model.model_fields.get(field_name)
    group = info and info.annotation
    return isinstance(group, type) and issubclass(group, _Group)


class DeploymentSettings(_Group):
    """Which deployment this process belongs to."""

    environment: str = _env("ENVIRONMENT", description="dev, qa, prod, local, ...")
    tenant_name: str = _env("TENANT_NAME")
    product_code: str = _env("PRODUCT_CODE", "harness")
    api_domain_name: str | None = _env("API_DOMAIN_NAME", None)
    app_domain_name: str | None = _env("APP_DOMAIN_NAME", None)
    root_domain: str | None = _env("ROOT_DOMAIN", None)


def _is_one(value: Any) -> Any:
    """``PYTHONASYNCIODEBUG`` is on only when it is exactly ``1``, as before."""
    if isinstance(value, str):
        return value == "1"
    return value


class ApiSettings(_Group):
    """The HTTP API process."""

    trusted_proxy_hosts: EnvList = _env(
        "TRUSTED_PROXY_HOSTS",
        ("10.0.0.0/16",),
        description="hosts whose X-Forwarded-* headers are trusted",
    )
    asyncio_debug: Annotated[bool, BeforeValidator(_is_one)] = _env(
        "PYTHONASYNCIODEBUG",
        False,
        description="1 = log event-loop callbacks slower than 0.5s",
    )
    # The proxy route's outbound timeout, as set (the route parses it as the
    # old os.getenv reader did: float, else a warning and 30s).
    proxy_timeout_seconds: str | None = _env("PROXY_TIMEOUT_SECONDS", None, raw=True)


class AwsSettings(_Group):
    region: str = _env("AWS_REGION", "us-west-2")


class RedisSettings(_Group):
    """The Redis server (sessions, role scopes, caches)."""

    url: str = _env("REDIS_URL", "redis://localhost:6379/0")


class DatabaseSettings(_Group):
    """The Harness Postgres database.

    Connection values are optional because the old engine module tolerates
    their absence at import (it leaves the engine unset); whoever builds the
    engine decides that they are required.
    """

    host: str | None = _env("DATABASE_HOST", None)
    port: int = _env("DATABASE_PORT", 5432, ge=1, le=65535)
    name: str | None = _env("DATABASE_NAME", None)
    username: str | None = _env("DATABASE_USERNAME", None)
    password: SecretStr | None = _env("DATABASE_PASSWORD", None)
    schema_name: str | None = _env(
        "DATABASE_SCHEMA", None, description="search_path schema; None = public"
    )
    pool_size: int = _env("DB_POOL_SIZE", 5, ge=0)
    max_overflow: int = _env("DB_MAX_OVERFLOW", 10, ge=0)
    pool_timeout_seconds: int = _env("DB_POOL_TIMEOUT", 10, ge=0)
    echo: bool = _env("SQL_ECHO", False)
    # Which precomputed rollup relations a client's reads may use: comma-
    # separated rollup names, or 1/true/yes/on/all for every one. Raw, like the
    # old per-call ``os.environ.get(NAME, "")``.
    rollup_reads: str = _env("CLIENTA_ROLLUP_READS", "", raw=True)


class CognitoSettings(_Group):
    user_pool_id: str | None = _env("COGNITO_USER_POOL_ID", None, raw=True)
    client_id: str | None = _env("COGNITO_CLIENT_ID", None)
    client_secret: SecretStr | None = _env("COGNITO_CLIENT_SECRET", None)
    domain: str | None = _env("COGNITO_DOMAIN", None)


class AadSettings(_Group):
    """Microsoft Entra ID (Azure AD) sign-in."""

    tenant_id: str | None = _env("AAD_TENANT_ID", None)
    client_id: str | None = _env("AAD_CLIENT_ID", None)
    client_secret: SecretStr | None = _env("AAD_CLIENT_SECRET", None)
    group_role_map: Json[dict[str, str]] | None = _env(
        "AAD_GROUP_ROLE_MAP", None, description="JSON object: group id -> role"
    )
    role_priority: EnvList = _env("AAD_ROLE_PRIORITY", ())


class AuthSettings(_Group):
    cognito: CognitoSettings = Field(default_factory=CognitoSettings)
    aad: AadSettings = Field(default_factory=AadSettings)
    oidc_provider_name: str | None = _env("OIDC_PROVIDER_NAME", None)
    callback_url: str = _env(
        "AUTH_CALLBACK_URL", "http://localhost:8000/api/auth/callback"
    )
    callback_urls_mapping: str | None = _env(
        "AUTH_CALLBACK_URLS_MAPPING",
        None,
        description='raw "domain|url,domain|url" mapping',
    )
    allowed_origins: EnvList | None = _env(
        "ALLOWED_ORIGINS", None, description="None = not configured"
    )
    # Raw, as the old proxy route's os.getenv: a padded or "not-provided"
    # value is the key it compares with.
    proxy_api_key: SecretStr | None = _env(
        "PROXY_API_KEY", None, description="machine key for the proxy route", raw=True
    )
    # Raw, like the old validator's os.getenv: a padded value or the infra
    # "not-provided" placeholder is the secret it compares with.
    vapi_webhook_secret: SecretStr | None = _env(
        "VAPI_WEBHOOK_SECRET",
        None,
        description="shared secret on voice webhooks",
        raw=True,
    )
    system_super_admin_list: EnvList = _env(
        "SYSTEM_SUPER_ADMIN_LIST",
        (),
        description="emails that may update any session's integration status",
        raw=True,
    )


class LlmSettings(_Group):
    """LLM provider keys and endpoints."""

    openai_api_key: SecretStr | None = _env("OPENAI_API_KEY", None)
    # Azure OpenAI chat deployment used by the agent and post-call tools.
    # Raw: every old reader did ``os.getenv(NAME, "")`` then ``if endpoint and
    # key`` (a placeholder counts as set, a blank as unset).
    azure_chat_api_key: SecretStr | None = _env("OPENAI_KEY_GPT", None, raw=True)
    azure_chat_endpoint: str | None = _env("OPENAI_ENDPOINT_GPT_5_2", None, raw=True)
    # Embeddings (Azure) deployment. Raw: the old reader did
    # ``os.environ.get(NAME, "")`` then ``if url and key`` (a placeholder
    # counts as set, a blank as unset).
    embeddings_api_key: SecretStr | None = _env("OPENAI_EMBEDDINGS_KEY", None, raw=True)
    embeddings_url: str | None = _env("OPENAI_EMBEDDINGS_URL", None, raw=True)
    # Azure OpenAI resource used for transcription (dictation). Raw: dictation
    # read each with os.getenv and chained them with ``or`` (a placeholder
    # counts as set, a blank as unset).
    azure_openai_api_key: SecretStr | None = _env(
        "AZURE_OPENAI_API_KEY", None, raw=True
    )
    azure_openai_endpoint: str | None = _env("AZURE_OPENAI_ENDPOINT", None, raw=True)
    azure_openai_api_version: str | None = _env(
        "AZURE_OPENAI_API_VERSION", None, raw=True
    )
    azure_transcribe_deployment: str | None = _env(
        "AZURE_OPENAI_TRANSCRIBE_DEPLOYMENT", None, raw=True
    )
    transcribe_endpoint: str | None = _env("OPENAI_ENDPOINT_TRANSCRIBE", None, raw=True)
    # Separate audio gateway with its own key.
    voice_model_api_key: SecretStr | None = _env(
        "OPENAI_VOICE_MODEL_KEY", None, raw=True
    )
    voice_model_endpoint: str | None = _env(
        "OPENAI_VOICE_MODEL_ENDPOINT", None, raw=True
    )
    # Dictation's public-OpenAI fallback read OPENAI_API_KEY raw.
    transcribe_openai_api_key: SecretStr | None = _env("OPENAI_API_KEY", None, raw=True)
    # J&J's post-call summary retry on public OpenAI when Azure's content
    # filter blocked it (compliance-gated). Raw, like the old per-call
    # ``os.getenv(NAME, "")``: on only for 1/true/yes/on (any case, stripped).
    summary_openai_direct_retry: str = _env(
        "CLIENTA_SUMMARY_OPENAI_DIRECT_RETRY", "", raw=True
    )


class LangfuseSettings(_Group):
    """Langfuse LLM tracing; off unless both keys are set."""

    public_key: str | None = _env("LANGFUSE_PUBLIC_KEY", None)
    secret_key: SecretStr | None = _env("LANGFUSE_SECRET_KEY", None)
    host: str | None = _env("LANGFUSE_HOST", None)
    base_url: str | None = _env(
        "LANGFUSE_BASE_URL", None, description="used when LANGFUSE_HOST is unset"
    )

    @property
    def enabled(self) -> bool:
        return bool(self.public_key and self.secret_key)

    @property
    def url(self) -> str | None:
        return self.host or self.base_url


class VoiceSettings(_Group):
    """Voice providers (VAPI and voice-vendor)."""

    # Raw: the old providers and the webhook check read these with os.getenv.
    vapi_public_key: SecretStr | None = _env("VAPI_PUBLIC_KEY", None, raw=True)
    acme_vox_api_url: str | None = _env("acme_VOX_API_URL", None, raw=True)
    acme_vox_api_key: SecretStr | None = _env("acme_VOX_API_KEY", None, raw=True)
    # The voice feature's old env reads, raw with their old defaults.
    webhook_bucket: str | None = _env("AWS_S3_VAPI_WEBHOOK_BUCKET", None, raw=True)
    webhook_queue_url: str | None = _env(
        "AWS_SQS_VAPI_WEBHOOK_QUEUE_URL", None, raw=True
    )
    # The webhook producer's raw read (events.end_of_call_queue_url is the
    # queue reader's, accepted non-raw at Checkpoint B).
    end_of_call_queue_url: str | None = _env(
        "AWS_SQS_VAPI_END_OF_WEBHOOK_QUEUE_URL", None, raw=True
    )
    aws_region: str = _env("AWS_REGION", "us-west-2", raw=True)
    api_domain_name: str | None = _env("API_DOMAIN_NAME", None, raw=True)
    webhook_credential_id: str | None = _env(
        "VAPI_WEBHOOK_CREDENTIAL_ID", None, raw=True
    )
    # ``/call/web`` compares ENVIRONMENT == "prod" exactly, as the old route.
    environment: str | None = _env("ENVIRONMENT", None, raw=True)
    # The client voice tools' server URL host (old module-level
    # os.getenv("VOICE_TOOL_CALL_BASE_URL", "")).
    tool_call_base_url: str = _env("VOICE_TOOL_CALL_BASE_URL", "", raw=True)
    # The rep's timezone in J&J's post-call prompt (the old per-call
    # os.getenv("DEFAULT_TIMEZONE", "America/New_York")).
    default_rep_timezone: str = _env("DEFAULT_TIMEZONE", "America/New_York", raw=True)
    # OpenAI GPT-Live, connected directly (connectors/voice/gpt_live.py). The
    # key is ``llm.openai_api_key`` (OPENAI_API_KEY). Protocol:
    # https://developers.openai.com/api/reference/resources/live/index.md
    gpt_live_api_url: str = _env("GPT_LIVE_API_URL", "https://api.openai.com/v1")
    # The Live model ("gpt-live-1" is the one the API reference lists) and its
    # voice (the API's default, "marin"; fixed once the session starts).
    gpt_live_model: str = _env("GPT_LIVE_MODEL", "gpt-live-1")
    gpt_live_voice: str = _env("GPT_LIVE_VOICE", "marin")
    # Wait before GPT-Live speaks its automatic acknowledgement of a delegation
    # (0-800 ms; the longest wait, 800, by default, so a fast answer is spoken
    # straight away instead of after "one moment"; unset = the API's own default, 400).
    gpt_live_acknowledgement_delay_ms: int | None = _env(
        "GPT_LIVE_ACKNOWLEDGEMENT_DELAY_MS", 800, ge=0, le=800
    )
    # How long the caller is quiet before the call's voice plugins are told what they have said
    # so far (``on_utterance``; the ``speculate`` plugin starts its turn then).
    gpt_live_utterance_quiet_ms: int = _env("GPT_LIVE_UTTERANCE_QUIET_MS", 450, ge=0)
    # One delegated agent turn; past it the caller hears the timeout text.
    gpt_live_delegation_timeout_s: float = _env(
        "GPT_LIVE_DELEGATION_TIMEOUT_S", 120.0, gt=0
    )
    # A delegation can arrive before the user's sentence is transcribed: wait
    # for this much quiet in the user transcript (at most 3x) before reading it.
    gpt_live_delegation_settle_ms: int = _env(
        "GPT_LIVE_DELEGATION_SETTLE_MS", 150, ge=0
    )
    # The server-side controller's hard lifetime (the API caps a connected
    # call at 2 hours), then it closes the session and stops.
    gpt_live_max_call_s: float = _env("GPT_LIVE_MAX_CALL_S", 7260.0, gt=0)
    gpt_live_http_timeout_s: float = _env("GPT_LIVE_HTTP_TIMEOUT_S", 15.0, gt=0)
    gpt_live_close_timeout_s: float = _env("GPT_LIVE_CLOSE_TIMEOUT_S", 15.0, gt=0)
    # A result appended to the session is limited to 500 tokens.
    gpt_live_max_result_chars: int = _env("GPT_LIVE_MAX_RESULT_CHARS", 1800, ge=100)
    # How much of the call's transcript (latest part) a delegation hands the
    # agent as context.
    gpt_live_transcript_chars: int = _env("GPT_LIVE_TRANSCRIPT_CHARS", 6000, ge=200)
    # How much of the chat session's earlier conversation (latest part) a call
    # started from that session gets: in the speaker's instructions and as the
    # delegated agent's history. 0 turns it off.
    gpt_live_history_chars: int = _env("GPT_LIVE_HISTORY_CHARS", 6000, ge=0)


class NotificationSettings(_Group):
    """Push (SNS), email (SES) and Slack delivery."""

    sns_platform_application_arn: str | None = _env(
        "SNS_PLATFORM_APPLICATION_ARN",
        None,
        description="None = pushes simulated",
    )
    # Explicit SES keys; without both, boto3's default credential chain is used.
    ses_access_key_id: str | None = _env("SES_AWS_ACCESS_KEY_ID", None)
    ses_secret_access_key: SecretStr | None = _env("SES_AWS_SECRET_ACCESS_KEY", None)
    ses_region: str | None = _env(
        "SES_AWS_REGION", None, description="None = AWS_REGION"
    )
    slack_webhook_url: SecretStr | None = _env("SLACK_WEBHOOK_URL", None, raw=True)
    trigger_schedules_file: str | None = _env(
        "NOTIFICATION_TRIGGER_SCHEDULES_FILE",
        None,
        description="scheduler's schedule JSON; None = the bundled default",
        raw=True,
    )
    # The client's external notification table (read daily by the ingestion
    # job); both unset = ingestion reads nothing.
    alerts_database_schema: str | None = _env(
        "NOTIFICATION_ALERTS_DATABASE_SCHEMA", None, raw=True
    )
    alerts_table_name: str | None = _env(
        "NOTIFICATION_ALERTS_TABLE_NAME", None, raw=True
    )


class AlertSettings(_Group):
    """Alert source; the relay is for local dev without network access to it."""

    proxy_url: str | None = _env("ALERT_SOURCE_PROXY_URL", None)
    proxy_api_key: SecretStr | None = _env("ALERT_SOURCE_PROXY_API_KEY", None)


class AnalyticsSettings(_Group):
    """Analytics: the S3 bucket for extracts and categorisations, the Metabase
    embed, and the table names the old extractors were configured with.

    All read raw, like the old ``os.getenv`` calls; ``None`` = unset. The
    readers apply the old per-site defaults (e.g. ``"runs"``) when unset.
    """

    s3_bucket: str | None = _env("AWS_S3_ANALYTICS_BUCKET", None, raw=True)
    metabase_site_url: str | None = _env("METABASE_SITE_URL", None, raw=True)
    metabase_secret_key: SecretStr | None = _env("METABASE_SECRET_KEY", None, raw=True)
    # os.getenv("METABASE_DASHBOARD_ID", 2): the string when set, else int 2.
    metabase_dashboard_id: str | int = _env("METABASE_DASHBOARD_ID", 2, raw=True)
    runs_table_name: str | None = _env("RUNS_TABLE_NAME", None, raw=True)
    session_table_name: str | None = _env("SESSION_TABLE_NAME", None, raw=True)
    feedback_table_name: str | None = _env("FEEDBACK_TABLE_NAME", None, raw=True)
    notification_table_name: str | None = _env(
        "NOTIFICATION_TABLE_NAME", None, raw=True
    )
    # Post-call feature extraction (the client's extractor). The feature-spec
    # bucket may carry a prefix (``bucket/prefix``); the spec cache TTL is
    # parsed by the reader (blank or bad = its default). The two call-feature
    # tables are written over their own psycopg2 connections: the raw table
    # on the main database, the restricted one on its own (``RESTRICTED_*``).
    # All read raw, like the old ``os.getenv`` calls (the variable names keep
    # their old ``SCEHMA`` spelling).
    feature_extraction_bucket: str | None = _env(
        "AWS_S3_FEATURE_EXTRACTION_BUCKET", None, raw=True
    )
    feature_schema_cache_ttl_seconds: str | None = _env(
        "FEATURE_SCHEMA_CACHE_TTL_SECONDS", None, raw=True
    )
    call_features_schema: str | None = _env(
        "FEATURE_EXTRACTION_DATABASE_SCEHMA", None, raw=True
    )
    call_features_table: str | None = _env(
        "FEATURE_EXTRACTION_TABLE_NAME", None, raw=True
    )
    restricted_call_features_schema: str | None = _env(
        "RESTRICTED_DB_FEATURE_EXTRACTION_DATABASE_SCEHMA", None, raw=True
    )
    restricted_call_features_table: str | None = _env(
        "RESTRICTED_DB_FEATURE_EXTRACTION_TABLE_NAME", None, raw=True
    )
    restricted_database_host: str | None = _env(
        "RESTRICTED_DATABASE_HOST", None, raw=True
    )
    restricted_database_port: str = _env("RESTRICTED_DATABASE_PORT", "5432", raw=True)
    restricted_database_name: str | None = _env(
        "RESTRICTED_DATABASE_NAME", None, raw=True
    )
    restricted_database_username: str | None = _env(
        "RESTRICTED_DATABASE_USERNAME", None, raw=True
    )
    restricted_database_password: SecretStr | None = _env(
        "RESTRICTED_DATABASE_PASSWORD", None, raw=True
    )
    # The main database as the raw call-features writer read it (raw strings;
    # ``database.*`` strips them and parses the port).
    call_features_database_host: str | None = _env("DATABASE_HOST", None, raw=True)
    call_features_database_port: str = _env("DATABASE_PORT", "5432", raw=True)
    call_features_database_name: str | None = _env("DATABASE_NAME", None, raw=True)
    call_features_database_username: str | None = _env(
        "DATABASE_USERNAME", None, raw=True
    )
    call_features_database_password: SecretStr | None = _env(
        "DATABASE_PASSWORD", None, raw=True
    )


class MapsSettings(_Group):
    """Google Maps Platform (smart routing: geocoding, distance matrix, routes)."""

    # Read raw, like the old os.environ.get: the routing service treats a
    # blank/whitespace key as missing itself (only the network calls need it).
    google_backend_api_key: SecretStr | None = _env(
        "GOOGLE_MAPS_BACKEND_API_KEY", None, raw=True
    )


class StorageSettings(_Group):
    """S3 data bucket and the document management API."""

    data_bucket: str | None = _env("AWS_S3_DATA_INGESTION_BUCKET", None, raw=True)
    # AWS_REGION as the old admin S3 readers saw it (``os.getenv("AWS_REGION")
    # or "us-west-2"``): unstripped, ``not-provided`` kept. ``aws.region`` strips
    # it and treats the sentinel as unset. Its own group, so ``aws.region``
    # keeps its own reading of the same variable.
    raw_aws_region: str | None = _env("AWS_REGION", None, raw=True)
    doc_mgmt_url: str = _env("DOC_MGMT_URL", "http://localhost:8005")
    doc_mgmt_product_key: SecretStr | None = _env("DOC_MGMT_PRODUCT_KEY", None)


class CrmSettings(_Group):
    """CRM call logging: the S3 log bucket, the write broker, the web app link."""

    integrations_bucket: str | None = _env("AWS_S3_INTEGRATIONS_BUCKET", None, raw=True)
    # The raw text: the old module parsed it with float() at its import, so a
    # bad value broke only the processes that loaded the CRM writer (the API at
    # startup), not every Settings load. Parsed by call_logging's writer.
    write_timeout_s: str = _env("CRM_WRITE_TIMEOUT_S", "90", raw=True)
    # LOCAL DEV ONLY: relay for a write broker that needs VPN (both must be set).
    write_proxy_url: str | None = _env("CRM_WRITE_PROXY_URL", None, raw=True)
    write_proxy_api_key: SecretStr | None = _env(
        "CRM_WRITE_PROXY_API_KEY", None, raw=True
    )
    web_application_url: str | None = _env(
        "WEB_APPLICATION_URL", None, description="links in CRM Slack notices", raw=True
    )
    # v1 (removed when v1 goes): relay to Crm for hosts it does not allow
    # (both must be set), and the unused post-call submission queue.
    crm_proxy_url: str | None = _env("CRM_PROXY_URL", None, raw=True)
    crm_proxy_api_key: SecretStr | None = _env("CRM_PROXY_API_KEY", None, raw=True)
    post_call_submission_queue_url: str | None = _env(
        "AWS_SQS_POST_CALL_SUBMISSION_QUEUE_URL", None, raw=True
    )
    # The admin-in-prod write block compares ENVIRONMENT == "prod" exactly, as
    # the old CRM v1/v2 routes did with os.getenv.
    environment: str | None = _env("ENVIRONMENT", None, raw=True)
    # The deployment's Crm franchise (which franchise's call sub-types the
    # client's CRM v2 form shows); the old client module read it raw with
    # os.getenv at import, default "ONC".
    crm_franchise: str = _env("CRM_FRANCHISE", "ONC", raw=True)


class SearchSettings(_Group):
    """OpenSearch (session, document and publication search).

    Unset endpoint = this deployment has no OpenSearch: search is off.
    """

    endpoint: str | None = _env("OPENSEARCH_ENDPOINT", None, raw=True)
    # The raw PRODUCT_CODE for index names. deployment.product_code defaults to
    # "harness"; the old index names used os.getenv("PRODUCT_CODE"), so an
    # unset value gave "...-None-...". Kept as-is (copy rule).
    index_product_code: str | None = _env("PRODUCT_CODE", None, raw=True)


class EventSettings(_Group):
    """SQS queues that events travel on, keyed by the event's logical queue."""

    conversation_summary_queue_url: str | None = _env(
        "AWS_SQS_ALL_CONVERSATION_SUMMARY_QUEUE_URL",
        None,
        description="None = sends skipped with a warning",
    )
    end_of_call_queue_url: str | None = _env(
        "AWS_SQS_VAPI_END_OF_WEBHOOK_QUEUE_URL",
        None,
        description="None = sends skipped with a warning",
    )
    vapi_webhook_queue_url: str | None = _env(
        "AWS_SQS_VAPI_WEBHOOK_QUEUE_URL",
        None,
        description="every VAPI webhook, archived in S3; None = not consumed",
        raw=True,
    )
    notification_queue_url: str | None = _env(
        "AWS_SQS_NOTIFICATION_QUEUE_URL",
        None,
        description="notifications to deliver; None = not consumed",
        raw=True,
    )
    notification_ingestion_queue_url: str | None = _env(
        "AWS_SQS_NOTIFICATION_INGESTION_TRIGGER_QUEUE_URL",
        None,
        description="daily external-notification ingestion trigger",
        raw=True,
    )
    notification_trigger_queue_url: str | None = _env(
        "AWS_SQS_NOTIFICATION_TRIGGER_JOB_QUEUE_URL",
        None,
        description="scheduler-dispatched notification trigger jobs",
        raw=True,
    )
    workflow_execution_queue_url: str | None = _env(
        "AWS_SQS_WORKFLOW_EXECUTION_QUEUE_URL",
        None,
        description="chat runs to execute; None = not consumed",
        raw=True,
    )
    analytics_job_queue_url: str | None = _env(
        "AWS_SQS_ANALYTICS_JOB_QUEUE_URL",
        None,
        description="analytics extraction jobs; None = not consumed",
        raw=True,
    )
    run_categorizer_queue_url: str | None = _env(
        "AWS_SQS_RUN_CATEGORIZER_QUEUE_URL",
        None,
        description="daily run categorisation jobs; None = not consumed",
        raw=True,
    )
    adaptive_learning_queue_url: str | None = _env(
        "AWS_SQS_ADAPTIVE_LEARNING_QUEUE_URL",
        None,
        description="finished adaptive-agent runs for the learner; None = not consumed",
        raw=True,
    )
    watchdog_timeout_seconds: int = _env(
        "PROCESSOR_WATCHDOG_TIMEOUT_SECONDS",
        300,
        description="a stuck queue reader restarts the worker after this long",
    )

    def queue_urls(self) -> dict[str, str | None]:
        return {
            "conversation_summary": self.conversation_summary_queue_url,
            "end_of_call": self.end_of_call_queue_url,
            "vapi_webhook": self.vapi_webhook_queue_url,
            "notification": self.notification_queue_url,
            "notification_ingestion": self.notification_ingestion_queue_url,
            "notification_trigger": self.notification_trigger_queue_url,
            "workflow_execution": self.workflow_execution_queue_url,
            "analytics_job": self.analytics_job_queue_url,
            "run_categorizer": self.run_categorizer_queue_url,
            "adaptive_learning": self.adaptive_learning_queue_url,
        }


class OrchestrationSettings(_Group):
    """The chat agent and its streaming. Raw reads keep the old ``os.getenv``
    defaults where they differ from the shared groups'."""

    redis_url: str = _env(
        "REDIS_URL",
        "redis://localhost:6379",
        description="the streaming bus (old default, without /0)",
        raw=True,
    )
    api_domain_name: str = _env(
        "API_DOMAIN_NAME", "", description="stream URLs (old raw read)", raw=True
    )
    turn_timing: str = _env(
        "HARNESS_TURN_TIMING_ENABLED",
        "false",
        description="1/true/yes (any case) = log [turn_timing] lines",
        raw=True,
    )
    openai_api_key: SecretStr | None = _env(
        "OPENAI_API_KEY",
        None,
        description="checked raw: no key = no chat title, as before",
        raw=True,
    )
    sandbox_executor_url: str = _env(
        "SANDBOX_EXECUTOR_URL", "http://localhost:8001", raw=True
    )
    sandbox_shared_secret: SecretStr | None = _env(
        "SANDBOX_SHARED_SECRET",
        None,
        description="shared secret the backend sends (X-Sandbox-Token) and the "
        "python_sandbox service checks; set the same value on both",
        raw=True,
    )
    adaptive_pure_runner: str = _env(
        "ADAPTIVE_PURE_RUNNER",
        "isolated_service",
        description="where adaptive pure tools run: isolated_service (own "
        "container via the sandbox service /execute_isolated, default), "
        "isolated_docker (docker on this host) or executor (LEGACY: the shared "
        "executor, whose containers see DATABASE_* and have network)",
        raw=True,
    )
    adaptive_pure_image: str = _env(
        "ADAPTIVE_PURE_IMAGE",
        "python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535",
        description="image of isolated_docker pure runs (pin by digest)",
        raw=True,
    )
    adaptive_tool_store_path: str = _env(
        "ADAPTIVE_TOOL_STORE_PATH",
        ".adaptive_tools",
        description="directory of the adaptive agent's file tool store (dev only)",
        raw=True,
    )

    adaptive_integrity_keys: SecretStr | None = _env(
        "ADAPTIVE_INTEGRITY_KEYS",
        None,
        description='dev key ring JSON {"key_id": "base64 secret (16+ bytes)"}; '
        "keys the tool-log seal. Never in the store",
        raw=True,
    )
    adaptive_integrity_wrapped_keys: SecretStr | None = _env(
        "ADAPTIVE_INTEGRITY_WRAPPED_KEYS",
        None,
        description='production: JSON {"key_id": "base64 KMS ciphertext of the '
        'data key"}, unwrapped once at start (wins over the dev ring)',
        raw=True,
    )
    adaptive_integrity_current: str = _env(
        "ADAPTIVE_INTEGRITY_CURRENT",
        "",
        description="key id new events are sealed with (default: highest id)",
        raw=True,
    )
    adaptive_integrity_revoked: str = _env(
        "ADAPTIVE_INTEGRITY_REVOKED",
        "",
        description="comma-separated key ids that no longer verify",
        raw=True,
    )
    aws_region_for_kms: str = _env("AWS_REGION", "us-west-2", raw=True)

    @property
    def turn_timing_enabled(self) -> bool:
        return self.turn_timing.lower() in ("1", "true", "yes")


class AdaptiveTrustSettings(_Group):
    """The trust layer of the adaptive agent (external tools, credentials,
    approvals). On by default and inert until used: an unset allowlist means no
    host may be reached, and acting as the rep (OBO) starts when its config is set."""

    enabled: bool = _env("ADAPTIVE_TRUST_ENABLED", True)
    allowed_hosts: EnvList = _env(
        "ADAPTIVE_TRUST_ALLOWED_HOSTS",
        (),
        description="hosts external tools may reach (name or name:port)",
    )
    credentials: SecretStr | None = _env(
        "ADAPTIVE_TRUST_CREDENTIALS",
        None,
        description='JSON {"name": {"value", "hosts": [..], "header"?, "scheme"?}}; '
        "values stay in the broker",
    )
    allow_private_hosts: bool = _env(
        "ADAPTIVE_TRUST_ALLOW_PRIVATE_HOSTS",
        False,
        description="local development only: let the broker reach private addresses",
    )
    sandbox_image: str = _env(
        "ADAPTIVE_TRUST_SANDBOX_IMAGE",
        "python:3.11-slim@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535",
        description="draft sandbox image (pinned by digest)",
    )
    approval_ttl_seconds: int = _env("ADAPTIVE_TRUST_APPROVAL_TTL_SECONDS", 86_400)
    rate_per_minute: int = _env("ADAPTIVE_TRUST_RATE_PER_MINUTE", 60)
    max_requests_per_call: int = _env("ADAPTIVE_TRUST_MAX_REQUESTS_PER_CALL", 12)
    state_store: Literal["memory", "db"] = _env(
        "ADAPTIVE_TRUST_STATE_STORE",
        "db",
        description="where approvals and write outcomes live: memory (lost on "
        "restart) or db (durable; needs the adaptive_trust_state_001 migration)",
    )
    reconcile_min_age_seconds: int = _env(
        "ADAPTIVE_TRUST_RECONCILE_MIN_AGE_SECONDS",
        120,
        description="startup reconciliation settles an unsettled write only when "
        "it is at least this old (a live process may still be sending it)",
    )
    obo_config: SecretStr | None = _env(
        "ADAPTIVE_TRUST_OBO_CONFIG",
        None,
        description="JSON: IdP apps per host and tenant-admin registrations "
        "(see agent/adaptive/trust/obo/wiring.py); holds client secrets",
    )

    @property
    def obo_enabled(self) -> bool:
        return self.obo_config is not None

    obo_kms_key: SecretStr | None = _env(
        "ADAPTIVE_TRUST_OBO_KMS_KEY",
        None,
        description="base64 32-byte master key wrapping refresh-token custody keys",
    )
    obo_xaa_enabled: bool = _env(
        "ADAPTIVE_TRUST_OBO_XAA_ENABLED",
        False,
        description="allow the xaa auth mode (ID-JAG / Cross App Access): an IETF "
        "draft, so off unless asked for",
    )


FEATURE_FLAG_OVERRIDE_PREFIX = "FF_"


def _parse_override(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


class AdaptiveHygieneSettings(_Group):
    """Gateway hygiene for the adaptive agent: a small guard model that screens
    what goes into the model, and a PII scrubber for logs and tool outputs.
    The scrubber is on by default; the guard model screens only when its switch
    is on and a guard model is in the client's llm_models.json."""

    enabled: bool = _env("ADAPTIVE_HYGIENE_ENABLED", True)
    screen_tool_outputs: bool = _env(
        "ADAPTIVE_HYGIENE_SCREEN_TOOL_OUTPUTS",
        False,
        description="guard-screen tool results before the model acts on them",
    )
    screen_user_input: bool = _env("ADAPTIVE_HYGIENE_SCREEN_USER_INPUT", False)
    guard_use_case: str = _env(
        "ADAPTIVE_HYGIENE_GUARD_USE_CASE",
        "adaptive_guard",
        description="the llm_models.json use case of the guard model",
    )
    guard_budget_ms: int = _env(
        "ADAPTIVE_HYGIENE_GUARD_BUDGET_MS",
        100,
        description="parallel mode: the most a turn waits AFTER its model call "
        "for the guard; inline mode: the most it waits BEFORE it",
    )
    guard_mode: Literal["inline", "parallel"] = _env(
        "ADAPTIVE_HYGIENE_GUARD_MODE", "parallel"
    )
    guard_fail_open: bool = _env(
        "ADAPTIVE_HYGIENE_GUARD_FAIL_OPEN",
        True,
        description="a slow or broken guard lets the text through (counted); "
        "false blocks it",
    )
    scrub_logs: bool = _env(
        "ADAPTIVE_HYGIENE_SCRUB_LOGS",
        True,
        description="PII-scrub what the event log and traces record (a "
        "scrubber failure replaces the text: fail closed)",
    )
    scrub_tool_outputs: bool = _env(
        "ADAPTIVE_HYGIENE_SCRUB_TOOL_OUTPUTS",
        True,
        description="PII-scrub tool results before the model sees them",
    )


class FeatureFlagSettings(_Group):
    """PostHog feature flags, and local ``FF_<KEY>`` overrides that win over it."""

    posthog_api_key: SecretStr | None = _env("POSTHOG_API_KEY", None)
    posthog_host: str = _env("POSTHOG_HOST", "https://us.posthog.com")
    overrides: dict[str, bool] = Field(
        default_factory=dict,
        validation_alias="FF_*",
        description="FF_<KEY> variables by <KEY>; 1/true/yes/on is on, else off",
    )

    @model_validator(mode="before")
    @classmethod
    def _read_overrides(cls, data: Any) -> Any:
        """Collect every ``FF_<KEY>`` variable, parsed the way the old code did.

        Unlike other variables, a blank or placeholder value still counts: it
        is an override to off, as before.
        """
        if not isinstance(data, dict) or "FF_*" in data:
            return data
        prefix = FEATURE_FLAG_OVERRIDE_PREFIX
        overrides = {
            name[len(prefix) :]: _parse_override(value)
            for name, value in os.environ.items()
            if name.startswith(prefix) and len(name) > len(prefix)
        }
        return {**data, "FF_*": overrides}


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    deployment: DeploymentSettings = Field(default_factory=DeploymentSettings)
    api: ApiSettings = Field(default_factory=ApiSettings)
    aws: AwsSettings = Field(default_factory=AwsSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    auth: AuthSettings = Field(default_factory=AuthSettings)
    llm: LlmSettings = Field(default_factory=LlmSettings)
    langfuse: LangfuseSettings = Field(default_factory=LangfuseSettings)
    voice: VoiceSettings = Field(default_factory=VoiceSettings)
    notifications: NotificationSettings = Field(default_factory=NotificationSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    crm: CrmSettings = Field(default_factory=CrmSettings)
    search: SearchSettings = Field(default_factory=SearchSettings)
    maps: MapsSettings = Field(default_factory=MapsSettings)
    analytics: AnalyticsSettings = Field(default_factory=AnalyticsSettings)
    events: EventSettings = Field(default_factory=EventSettings)
    orchestration: OrchestrationSettings = Field(default_factory=OrchestrationSettings)
    adaptive_trust: AdaptiveTrustSettings = Field(default_factory=AdaptiveTrustSettings)
    adaptive_hygiene: AdaptiveHygieneSettings = Field(
        default_factory=AdaptiveHygieneSettings
    )
    feature_flags: FeatureFlagSettings = Field(default_factory=FeatureFlagSettings)


class SettingsError(ValueError):
    """Some environment variables are missing or have the wrong type."""

    def __init__(self, problems: Mapping[str, str]) -> None:
        self.problems = dict(sorted(problems.items()))
        lines = [f"  {name}: {reason}" for name, reason in self.problems.items()]
        super().__init__(
            "Invalid settings from environment variables:\n" + "\n".join(lines)
        )


def env_var_names() -> dict[str, str]:
    """Env var name -> dotted Settings field, for docs and tests.

    A variable read by more than one field (a raw duplicate of a foundation
    field, e.g. ``storage.raw_aws_region`` beside ``aws.region``) keeps the
    foundation name: the first field in Settings order wins.
    """

    def walk(model: type[BaseModel], path: str) -> Iterator[tuple[str, str]]:
        for field_name, info in model.model_fields.items():
            if _is_group(model, field_name):
                yield from walk(info.annotation, f"{path}{field_name}.")
            else:
                yield str(info.validation_alias), path + field_name

    names: dict[str, str] = {}
    for env_name, field_path in walk(Settings, ""):
        names.setdefault(env_name, field_path)
    return names


def load_settings() -> Settings:
    """Build Settings from the environment, with redacted errors."""
    try:
        return Settings()
    except ValidationError as exc:
        # A group's ValidationError escapes its default_factory unchanged, so
        # loc[0] is the env name.
        problems = {}
        for error in exc.errors(include_input=False, include_url=False):
            reason = (
                "required but not set" if error["type"] == "missing" else error["msg"]
            )
            problems.setdefault(str(error["loc"][0]), reason)
    # Raised outside the except block, so the ValidationError (which carries
    # the input values) is not chained to it.
    raise SettingsError(problems)


_cached: Settings | None = None


def get_settings() -> Settings:
    """The process-wide Settings, loaded from ``os.environ`` on first use."""
    global _cached
    if _cached is None:
        _cached = load_settings()
    return _cached


def reset_settings() -> None:
    """Forget the cached Settings; the next ``get_settings()`` reloads."""
    global _cached
    _cached = None


@contextmanager
def override_settings(settings: Settings) -> Iterator[Settings]:
    """Make ``get_settings()`` return ``settings`` inside the block (for tests)."""
    global _cached
    previous = _cached
    _cached = settings
    try:
        yield settings
    finally:
        _cached = previous

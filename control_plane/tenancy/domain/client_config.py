"""What one client's ``clients/<name>/config.yaml`` says: the values code branches on.

Only data lives in the YAML; this module says what shape it must have. Each
model is frozen and rejects unknown keys, so a typo fails at load time instead
of being silently ignored. Connector names must be ones the connector registry
knows.

Login domains keep today's sign-in screen values. Two of them may be left
empty (``null``) to mean "fill in from settings", exactly as the old table
filled them from environment variables: ``SsoProvider.idp`` (the OIDC provider
name) and ``SsoProvider.redirect_url`` (``https://<api domain>``). See
``SsoProvider.resolved``.

Every key except ``name`` has a quiet default, so a new client's config.yaml
can start from its name alone (``clients/_template``); the shipped configs set
every key that used to be required, so the defaults change nothing for them.
Defaults ported from PR #2070 by @author.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from control_plane.connectors import registry
from control_plane.connectors.llm.models import LlmConfig, parse_models, shared_models
from control_plane.connectors.registry import UnknownConnector
from control_plane.tenancy.domain.sdk_version import SdkIncompatible, validate_specifier


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Connectors(_Frozen):
    """Which vendor plug the client uses for each kind with a choice of vendor.

    ``llm`` is the client's default LLM vendor. ``llm_use_cases`` names the use
    cases that go to another vendor, because the old call sites chose the
    vendor per call, not per client (e.g. a client on public OpenAI whose chat
    agent uses Azure). Every vendor must be known; every use case must exist
    (checked by ``ClientConfig``, which knows the client's own models).
    """

    identity: str = Field(
        "cognito", description="Sign-in vendor plug (connector registry name)."
    )
    crm: str = Field("crm", description="CRM vendor plug.")
    voice: str = Field("vapi", description="Voice vendor plug.")
    llm: str = Field("openai", description="Default LLM vendor plug.")
    llm_use_cases: dict[str, str] = Field(
        {}, description="Use case -> vendor, where a use case goes elsewhere."
    )

    @model_validator(mode="after")
    def _known(self) -> Connectors:
        try:
            registry.identity(self.identity)
            registry.crm(self.crm)
            registry.voice(self.voice)
            registry.llm(self.llm)
            for vendor in self.llm_use_cases.values():
                registry.llm(vendor)
        except UnknownConnector as exc:
            raise ValueError(str(exc)) from None
        return self


class SsoProvider(_Frozen):
    """One single-sign-on button on the login screen."""

    idp: str | None
    name: str
    type: str
    redirect_url: str | None
    display_name: str
    enabled: bool = True

    def resolved(
        self, oidc_provider_name: str | None, api_domain_name: str | None
    ) -> SsoProvider:
        """This provider with ``null`` values filled in from settings.

        Written the way the old table built them (an f-string of the value), so
        an unset setting gives ``"None"`` and ``"https://None"`` as before.
        """
        return self.model_copy(
            update={
                "idp": f"{oidc_provider_name}" if self.idp is None else self.idp,
                "redirect_url": f"https://{api_domain_name}"
                if self.redirect_url is None
                else self.redirect_url,
            }
        )


class EmailPasswordConfig(_Frozen):
    """Email and password sign-in options."""

    enabled: bool = True
    allow_signup: bool = False
    require_email_verification: bool = True
    min_password_length: int = 8
    require_uppercase: bool = True
    require_lowercase: bool = True
    require_digits: bool = True
    require_symbols: bool = True


class LoginDomain(_Frozen):
    """Sign-in settings for users whose email ends in ``@domain``."""

    domain: str
    login_tenant_id: str
    name: str
    sso_providers: tuple[SsoProvider, ...]
    email_password: EmailPasswordConfig
    enabled: bool = True

    @field_validator("domain")
    @classmethod
    def _lowercase(cls, value: str) -> str:
        if value != value.strip().lower():
            raise ValueError(f"domain {value!r} must be lowercase without spaces")
        return value


class Login(_Frozen):
    domains: tuple[LoginDomain, ...] = Field(
        (),
        description="Sign-in domains. Empty means nobody can sign in "
        "(the quiet default; `check` warns).",
    )

    @field_validator("domains")
    @classmethod
    def _unique(cls, domains: tuple[LoginDomain, ...]) -> tuple[LoginDomain, ...]:
        names = [d.domain for d in domains]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate login domains: {', '.join(duplicates)}")
        return domains


SDK_RANGE_EXAMPLE = ">=1.0,<2"
UI_MODES = ("html", "react")


class DesignSystemConfig(_Frozen):
    """The default design system for the adaptive agent's UI tools.

    Used when the frontend's session sends none. Same shape the frontend sends
    (``DesignSystem.from_metadata``): tokens (name -> value) and components.
    """

    name: str = ""
    tokens: dict[str, str] = {}
    components: tuple[str, ...] = ()
    rules: tuple[str, ...] = ()


class ApprovalsConfig(_Frozen):
    """Who decides what the agent's tools may do.

    ``policy`` is for the risky capabilities (``io.mediated``, ``secrets.read``,
    ``write.external``): ``ask`` sends them to a person through the approval desk (an
    approval bound to the exact version; the agent and the tool's author cannot
    approve), ``deny`` refuses them. ``new_tools`` is for every tool: ``person`` (the
    default) makes a person approve each new or edited tool before it is live, bound to
    the code's hash; ``auto`` lets one that passes the safety gate and its own tests go
    live. Both ``ask`` and ``person`` need the deployment's trust layer
    (``ADAPTIVE_TRUST_ENABLED``, on by default), which holds the approval desk.
    """

    policy: Literal["ask", "deny"] = Field(
        "ask", description="Risky capabilities: a person decides (ask) or refused."
    )
    new_tools: Literal["auto", "person"] = Field(
        "person",
        description="Every new or edited tool: only after a person approves it, bound "
        "to its code hash (person), or live once it passes the gate and its tests (auto).",
    )


class SkillsConfig(_Frozen):
    """The skill registry of the adaptive agent: playbooks it can find per request.

    A skill is a short, retrievable note (when to use it, what to do). The pack's
    ``<pack>/skills/<name>/SKILL.md`` files are indexed; each turn the ones that match
    the request are put in front of the agent before its first model call.
    """

    enabled: bool = Field(False, description="Turn the skill registry on.")
    dir: str = Field(
        "skills", description="Folder of SKILL.md files, relative to the pack folder."
    )
    prefetch: Literal["off", "hint", "load", "route"] = Field(
        "load",
        description="Per request: off; hint (descriptions of the best matches); load "
        "(bodies of clear matches, no extra round); route (a small model picks).",
    )
    retrieval: Literal["lexical", "hybrid"] = Field(
        "hybrid",
        description="hybrid (BM25 + embeddings; falls back to BM25 if embeddings are "
        "unavailable) or lexical (BM25 only). Word matching alone rarely clears the "
        "loading threshold for a natural request, so the agent would receive no skills.",
    )
    prefetch_k: int = Field(
        4, ge=1, le=12, description="Most skills put in front of the agent per request."
    )


class CatalogConfig(_Frozen):
    """The data catalog of the adaptive agent: what exists, found per request.

    The pack registers its sources (``CatalogSourceProvider``). Each turn the best-matching entities
    (tables, objects, endpoints) are put in front of the agent before its first model call, so it
    starts knowing what exists instead of spending a round discovering it.
    """

    enabled: bool = Field(False, description="Turn the data catalog on.")
    k: int = Field(
        25, ge=3, le=60, description="Entities put in front of the agent per request."
    )
    describe: bool = Field(
        True,
        description="Have a model write a purpose and example questions for entities the source "
        "documents poorly (cached by content; one cheap call per 12 entities).",
    )
    use_case: str = Field(
        "adaptive_learner",
        description="The model use case that writes the descriptions (a small model).",
    )
    refresh_seconds: int = Field(
        900,
        ge=30,
        description="How long the indexed catalog is reused before re-reading.",
    )


class AdaptiveConfig(_Frozen):
    """The adaptive add-on of the ``deep_agent`` runtime: the agent writes its own tools.

    Off unless ``enabled`` (``agent_runtime: deep_agent`` plus ``adaptive: true``). When
    on, the agent has one tool, ``tool``, to create, test, update and delete tools; each
    new tool is checked by the safety gate, tested in the sandbox and kept in the tool
    store for later turns and sessions. The gate is not optional. A value outside the
    schema fails at load (startup).
    """

    enabled: bool = Field(
        False,
        description="Give the deep_agent runtime the self-extending tool add-on. "
        "In YAML, `adaptive: true` is shorthand for `adaptive: {enabled: true}`.",
    )
    tool_store: Literal["memory", "file", "db"] = Field(
        "memory",
        description="Where the tools the agent writes are kept: memory (the process), "
        "file (dev) or db (production; the database tables of the tool store).",
    )
    tool_store_path: str | None = Field(
        None,
        description="Folder of the file store (omitted: ADAPTIVE_TOOL_STORE_PATH).",
    )
    seed_catalog: str | None = Field(
        None,
        description="Starter tools file (JSON), relative to the pack folder. "
        "Omitted: seeds.json when the pack has one, else no starter tools.",
    )
    design_system: DesignSystemConfig = Field(
        DesignSystemConfig(),
        description="Design system used when the session sends none.",
    )
    ui_modes: tuple[Literal["html", "react"], ...] = Field(
        ("html",),
        description="Which UI forms the agent's tools may return "
        "(capabilities ui.html, ui.react).",
    )
    approvals: ApprovalsConfig = ApprovalsConfig()
    skills: SkillsConfig = Field(
        SkillsConfig(),
        description="The skill registry. In YAML, `skills: true` turns it on with defaults.",
    )
    learner: bool = Field(
        False,
        description="Run the async learner (proposes tool improvements from the "
        "event log). Off unless a client opts in.",
    )
    data_refs: bool = Field(
        False,
        description="Data by reference: a react card binds the results of the data tools "
        "(`data: {name: handle}`, read as DATA.name) instead of the model copying the values "
        "into its source. Shorter cards, so faster; off unless a client opts in.",
    )
    presenter: Literal["inline", "sidecar"] = Field(
        "inline",
        description="Who builds a card: the agent itself, one step after another (inline), or "
        "a presenter model working beside it while it writes its answer (sidecar; needs "
        "data_refs). With sidecar the agent decides when a card is worth showing.",
    )
    status: Literal["off", "llm"] = Field(
        "off",
        description="The status line the person sees while the agent works: off (a stock 'Thinking…'), or "
        "llm (a small fast model writes one short line from their request and what has just happened, "
        "in their own words, and moves it forward as the work does).",
    )

    @field_validator("status", mode="before")
    @classmethod
    def _status_yaml_booleans(cls, value: Any) -> Any:
        """YAML reads an unquoted ``off`` / ``on`` as false / true: mean what was written."""
        if value is False:
            return "off"
        if value is True:
            return "llm"
        return value

    status_use_case: str = Field(
        "adaptive_status",
        description="The model use case that writes the status lines (a small, fast model, no reasoning).",
    )
    presenter_start: Literal["agent", "auto"] = Field(
        "agent",
        description="Who asks for a card when the presenter is the sidecar: the agent (it calls "
        "`present`, one extra model round) or auto (the harness starts the presenter itself on each new "
        "data result and the presenter decides whether the data deserves a card; the agent goes "
        "straight to its answer).",
    )
    presenter_use_case: str = Field(
        "pre_call_agent",
        description="The model use case the sidecar presenter writes cards with "
        "(default: the agent's own model).",
    )
    presenter_reasoning: Literal["none", "minimal", "low", "medium", "high"] = Field(
        "low",
        description="How hard the sidecar presenter thinks before writing a card: lower is "
        "faster, higher is more careful.",
    )
    catalog: CatalogConfig = Field(
        CatalogConfig(),
        description="The data catalog. In YAML, `catalog: true` turns it on with defaults.",
    )

    @field_validator("catalog", mode="before")
    @classmethod
    def _catalog_shorthand(cls, value: Any) -> Any:
        return {"enabled": value} if isinstance(value, bool) else value

    @field_validator("skills", mode="before")
    @classmethod
    def _skills_shorthand(cls, value: Any) -> Any:
        return {"enabled": value} if isinstance(value, bool) else value

    @field_validator("ui_modes")
    @classmethod
    def _unique_modes(cls, modes: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(modes)) != len(modes):
            raise ValueError(f"duplicate ui_modes: {', '.join(modes)}")
        return modes


class PromptsConfig(_Frozen):
    """The chat prompt as a markdown file, for a pack with no prompt provider."""

    base: str | None = Field(
        None,
        description="Markdown system prompt, relative to the pack folder. "
        "`{today}` is replaced by the date. Omitted: prompts/base.md when the "
        "pack has one, else a neutral built-in prompt.",
    )


class AllowedUser(_Frozen):
    """One person the pack's built-in user directory lets in."""

    id: str = Field(description="The identity provider's user id (or email).")
    persona: str | None = None


class UsersConfig(_Frozen):
    """The built-in user directory (replaced by a pack's own ``UserDirectory``)."""

    allow: tuple[AllowedUser, ...] = Field(
        (), description="Users recognised. Empty means nobody (quiet default)."
    )


class ClientConfig(_Frozen):
    """One client's config.yaml."""

    name: str = Field(description="Lowercase client name; must match the folder.")
    # The SDK range the pack was written for; startup refuses a core outside it.
    sdk: str | None = Field(
        None,
        description='SDK versions the pack works with, e.g. ">=1.0,<2". '
        "Omitted passes, but `check` warns.",
    )
    # Whose data rows this deployment reads and writes (tenant-scoped tables,
    # Redis keys, CRM mappings). Omitted means the client's own ``name``; set
    # it when a client runs its own config but reads another tenant's data.
    data_tenant: str = Field(
        None,  # type: ignore[assignment]  # filled from name by the validator
        description="Whose data rows to read; defaults to name.",
    )
    aliases: tuple[str, ...] = Field(
        (), description="Other names (lowercase) that resolve to this client."
    )
    connectors: Connectors = Connectors()
    # How the mobile sign-in redirect is built: a custom URL scheme carrying
    # the tokens, or a web universal link carrying only the session id.
    mobile_deep_link: Literal["custom_scheme", "universal_link"] = Field(
        "custom_scheme",
        description="Mobile sign-in redirect: custom URL scheme (tokens) or universal link (session id).",
    )
    # Suffix stripped from an Azure AD ``unique_name`` to form the user's
    # provider id (``AzureAdConnector(username_domain=...)``); None strips
    # nothing. The old Azure client stripped one fixed suffix everywhere.
    identity_username_domain: str | None = Field(
        None,
        description="Suffix stripped from an Azure AD unique_name; none strips nothing.",
    )
    # Whether the v1 CRM gate needs a captured HCP with site and corp ids.
    crm_v1_requires_hcp_site_corp: bool = Field(
        False,
        description="Whether the v1 CRM gate needs a captured HCP with site and corp ids.",
    )
    # Suggested prompts per persona, merged into the app settings.
    persona_prompts: dict[str, tuple[str, ...]] = Field(
        {}, description="Suggested prompts per persona, merged into the app settings."
    )
    login: Login = Field(Login(), description="Sign-in screen: domains and providers.")
    # The client's own llm_models.json (next to config.yaml), raw; entries
    # there replace the shared model config per use case. Empty when absent.
    llm_models: dict[str, Any] = Field(
        {},
        description="Per-use-case model config; usually llm_models.json next to config.yaml.",
    )
    # The agent harness's plugins (``control_plane.agent.kernel``): the agent
    # loop and the sandbox model-written Python runs in. Omitted means the core
    # defaults; an unknown name fails when the kernel resolves it (startup).
    agent_runtime: str = Field(
        "langgraph_agent",
        description="The agent loop: langgraph_agent or deep_agent.",
    )
    sandbox: str = Field("executor", description="Where model-written Python runs.")
    # Core's builtin tools this client's agent binds (``agent.tools.builtin``),
    # by name, besides its pack's own tools. Omitted means none; an unknown
    # name fails when the kernel resolves it (startup), like ``agent_runtime``.
    builtin_tools: tuple[str, ...] = Field(
        (), description="Core builtin tools the agent binds, by name."
    )
    # Voice-turn plugins (``control_plane.agent.kernel.VOICE_PLUGINS``): what happens
    # around a live call's delegated question, by name, in order. Omitted means none;
    # an unknown name fails when the kernel resolves it (startup).
    voice_plugins: tuple[str, ...] = Field(
        (),
        description="Voice-turn plugins: ready_ack, answer_first, speculate.",
    )
    voice_reasoning: Literal["none", "minimal", "low", "medium", "high"] | None = Field(
        None,
        description="Reasoning effort of a live voice call's delegated turn (omitted: the "
        "chat profile). Low effort cuts the silence on a call.",
    )
    adaptive: AdaptiveConfig = Field(
        AdaptiveConfig(), description="The adaptive agent's settings."
    )
    prompts: PromptsConfig = PromptsConfig()
    users: UsersConfig = UsersConfig()
    # Queue jobs this client's worker runs (names from each feature's
    # wiring.py). A pack's worker.py JOBS overrides this.
    jobs: tuple[str, ...] = Field(
        (),
        description="Background jobs the worker runs; each one subscribes to "
        "its queue, so list only what is used. Empty is quiet.",
    )

    @model_validator(mode="after")
    def _sidecar_needs_data_refs(self) -> "ClientConfig":
        if self.adaptive.presenter == "sidecar" and not self.adaptive.data_refs:
            raise ValueError(
                "adaptive.presenter: sidecar needs adaptive.data_refs: true (the presenter "
                "reads the agent's results by handle)"
            )
        return self

    @field_validator("adaptive", mode="before")
    @classmethod
    def _adaptive_shorthand(cls, value: Any) -> Any:
        """``adaptive: true`` / ``adaptive: false`` as shorthand for the block."""
        return {"enabled": value} if isinstance(value, bool) else value

    @property
    def adaptive_enabled(self) -> bool:
        """The self-extending add-on is on (``adaptive: true``)."""
        return self.adaptive.enabled

    @field_validator("sdk")
    @classmethod
    def _sdk_range(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            return validate_specifier(value)
        except SdkIncompatible as exc:
            raise ValueError(f"{exc}") from None

    @field_validator("agent_runtime", "sandbox")
    @classmethod
    def _plugin_name(cls, value: str, info: ValidationInfo) -> str:
        if not value or value != value.strip():
            raise ValueError(f"{info.field_name} {value!r} must be a plugin name")
        return value

    @field_validator("voice_plugins")
    @classmethod
    def _voice_plugin_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        for name in names:
            if not name or name != name.strip():
                raise ValueError(f"voice_plugins {name!r} must be a plugin name")
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate voice_plugins: {', '.join(duplicates)}")
        return names

    @field_validator("builtin_tools")
    @classmethod
    def _builtin_tool_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        for name in names:
            if not name or name != name.strip():
                raise ValueError(f"builtin_tools {name!r} must be a tool name")
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"duplicate builtin_tools: {', '.join(duplicates)}")
        return names

    @field_validator("llm_models")
    @classmethod
    def _llm_models(cls, value: dict[str, Any]) -> dict[str, Any]:
        try:
            parse_models(value)
        except KeyError as exc:
            raise ValueError(f"llm_models entry without {exc}") from None
        return value

    def model_overrides(self) -> dict[str, LlmConfig]:
        """The client's per-use-case model config, for the LLM gateway."""
        return parse_models(self.llm_models)

    @model_validator(mode="before")
    @classmethod
    def _default_data_tenant(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("data_tenant") is None:
            return {**data, "data_tenant": data.get("name")}
        return data

    @field_validator("name", "data_tenant")
    @classmethod
    def _name(cls, value: str, info: ValidationInfo) -> str:
        if not value or value != value.strip().lower():
            raise ValueError(
                f"{info.field_name} {value!r} must be lowercase without spaces"
            )
        return value

    @field_validator("aliases")
    @classmethod
    def _aliases(cls, aliases: tuple[str, ...]) -> tuple[str, ...]:
        for alias in aliases:
            if not alias or alias != alias.strip().lower():
                raise ValueError(f"alias {alias!r} must be lowercase without spaces")
        duplicates = sorted({a for a in aliases if aliases.count(a) > 1})
        if duplicates:
            raise ValueError(f"duplicate aliases: {', '.join(duplicates)}")
        return aliases

    @model_validator(mode="after")
    def _alias_is_not_name(self) -> ClientConfig:
        if self.name in self.aliases:
            raise ValueError(f"alias {self.name!r} repeats the client name")
        return self

    @model_validator(mode="after")
    def _llm_use_cases_exist(self) -> ClientConfig:
        known = set(shared_models()) | set(self.model_overrides())
        unknown = sorted(set(self.connectors.llm_use_cases) - known)
        if unknown:
            raise ValueError(f"connectors.llm_use_cases: unknown use case {unknown}")
        return self

    @model_validator(mode="after")
    def _adaptive_needs_deep_agent(self) -> ClientConfig:
        if self.adaptive.enabled and self.agent_runtime != "deep_agent":
            raise ValueError(
                "adaptive.enabled needs agent_runtime: deep_agent "
                f"(it is {self.agent_runtime!r})"
            )
        return self

    def llm_vendor(self, use_case: str) -> str:
        """The vendor ``use_case`` goes to: its override, else the default."""
        return self.connectors.llm_use_cases.get(use_case, self.connectors.llm)

    def alias_map(self) -> dict[str, str]:
        """Each alias mapped to this client's name."""
        return dict.fromkeys(self.aliases, self.name)

"""What the core fills in for a pack from its config alone.

A pack that is only a ``config.yaml`` (plus optional ``seeds.json`` and
``prompts/base.md``) still has every extension point the adaptive agent and the
platform ask for: after the pack's own ``extensions.register`` ran, core
registers a default for each point the pack left empty:

- ``BasePromptProvider``: ``MarkdownPromptProvider`` over ``prompts.base``
  (default ``prompts/base.md``; a neutral built-in text when the file is absent);
- ``SeedCatalog``: ``FileSeedCatalog`` over ``adaptive.seed_catalog`` (default
  ``seeds.json``) when that file exists;
- ``UserDirectory``: ``ConfigUserDirectory`` over ``users.allow``; empty means
  nobody is recognised (the quiet default). Only for a pack that declares
  ``sdk:`` or a ``users:`` section, so legacy packs behave as before.

A pack replaces any of them by registering its own class for that point in
``extensions.py``. ``tenancy`` calls ``apply_config_defaults`` by name, so
tenancy itself never imports the agent or the prompts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from control_plane.agent.adaptive import FileSeedCatalog, SeedCatalog
from control_plane.prompts.provider import BasePromptProvider
from control_plane.sdk.markdown_provider import MarkdownPromptProvider
from control_plane.tenancy.domain.client_config import ClientConfig, UsersConfig
from control_plane.tenancy.domain.extensions import ExtensionRegistry
from control_plane.tenancy.domain.user_directory import UserDirectory

DEFAULT_SEEDS_FILE = "seeds.json"
DEFAULT_PROMPT_FILE = "prompts/base.md"


class ConfigUserDirectory(UserDirectory):
    """The users listed in the config (``users.allow``); nobody when empty."""

    def __init__(self, tenant: str, users: UsersConfig) -> None:
        self._tenant = tenant
        self._users = {u.id: u for u in users.allow}

    async def load(self) -> None:
        return None

    def user_exists(self, tenant_id: str, user_id: str) -> bool:
        return user_id in self._users

    def get_user_data(self, tenant_id: str, user_id: str) -> Optional[Dict]:
        user = self._users.get(user_id)
        if user is None:
            return None
        return {"user_id": user.id, "persona": user.persona, "tenant": self._tenant}

    def get_all_user_data(self) -> Dict[str, Dict]:
        return {
            f"{self._tenant}:{uid}": self.get_user_data(self._tenant, uid) or {}
            for uid in self._users
        }

    def is_user(self, provider_user_id: str) -> bool:
        return provider_user_id in self._users

    def refresh_cache(self) -> int:
        return len(self._users)

    def is_valid_user(self, provider_user_id: str, persona: str | None = None) -> bool:
        user = self._users.get(provider_user_id)
        return user is not None and (persona is None or user.persona == persona)

    def selected_user_persona(
        self, tenant_id: str, provider_user_id: str, default_persona: str
    ) -> Optional[str]:
        user = self._users.get(provider_user_id)
        return user.persona if user else None


def seeds_path(config: ClientConfig, directory: Path) -> Path | None:
    """The starter-tools file: the configured one, else ``seeds.json`` if present."""
    if config.adaptive.seed_catalog:
        return directory / config.adaptive.seed_catalog
    default = directory / DEFAULT_SEEDS_FILE
    return default if default.is_file() else None


def prompt_path(config: ClientConfig, directory: Path) -> Path | None:
    """The markdown prompt: the configured one, else ``prompts/base.md`` if present."""
    if config.prompts.base:
        return directory / config.prompts.base
    default = directory / DEFAULT_PROMPT_FILE
    return default if default.is_file() else None


def apply_config_defaults(
    registry: ExtensionRegistry, config: ClientConfig, directory: Path
) -> None:
    """Register the config-driven default of every point the pack left empty."""
    name = config.name
    if BasePromptProvider not in registry:
        path = prompt_path(config, directory)
        registry.register(
            BasePromptProvider, lambda: MarkdownPromptProvider(name, path)
        )
    if SeedCatalog not in registry:
        seeds = seeds_path(config, directory)
        if seeds is not None:
            registry.register(SeedCatalog, lambda: FileSeedCatalog(seeds))
    # The user directory decides who may sign in, so a legacy pack that never
    # had one keeps having none: the default needs a config-first pack
    # (``sdk:`` declared) or an explicit ``users:`` section.
    config_first = config.sdk is not None or "users" in config.model_fields_set
    if UserDirectory not in registry and config_first:
        registry.register(
            UserDirectory, lambda: ConfigUserDirectory(name, config.users)
        )


__all__ = [
    "ConfigUserDirectory",
    "apply_config_defaults",
    "prompt_path",
    "seeds_path",
]

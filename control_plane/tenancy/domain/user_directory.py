"""
Abstract interface for tenant-specific user/TAM seeder.

Each tenant provides an implementation in:
  libs.tenant_configs.<tenant_id>.user_seeder

Convention: the module must expose get_user_seeder_provider() -> UserDirectory.

Copied from ``libs/tenant_contract/user_seeder.py`` as a client-pack extension
point (socket): core asks the deployment's (or the named tenant's) pack for it
through ``client_extensions(tenant).get(...)``. Changes: the class name; methods
unchanged. ``selected_user_persona`` is new (client packs step 6): the chat
agent's persona lookup, which imported the old
``libs.tenant_configs.<tenant>.user_seeder.get_selected_user_context`` by path.
"""

import asyncio
from abc import ABC, abstractmethod
from typing import Dict, Optional


class UserDirectory(ABC):
    """Abstract interface for loading and querying tenant user data."""

    @abstractmethod
    async def load(self) -> None:
        """Load user data at application startup."""

    @abstractmethod
    def user_exists(self, tenant_id: str, user_id: str) -> bool:
        """Return True if the user exists for the given tenant."""

    @abstractmethod
    def get_user_data(self, tenant_id: str, user_id: str) -> Optional[Dict]:
        """Return user metadata dict or None if not found."""

    @abstractmethod
    def get_all_user_data(self) -> Dict[str, Dict]:
        """Return all user data keyed by 'tenant:user_id'."""

    async def get_all_user_data_async(self) -> Dict[str, Dict]:
        """Async sibling of get_all_user_data. Default offloads the sync
        implementation to a thread; providers override with a native async query."""
        return await asyncio.to_thread(self.get_all_user_data)

    @abstractmethod
    def is_user(self, provider_user_id: str) -> bool:
        """Check if a provider_user_id is a known user (cached lookup)."""

    @abstractmethod
    def refresh_cache(self) -> int:
        """Refresh user cache. Returns number of users cached."""

    def is_valid_user(self, provider_user_id: str, persona: str | None = None) -> bool:
        """Check if a provider_user_id is in the full user directory. Defaults to True."""
        return True

    def load_user_directory(self, persona: str | None = None) -> int:
        """Reload the user directory. Returns count of entries loaded. Defaults to no-op."""
        return 0

    def selected_user_persona(
        self, tenant_id: str, provider_user_id: str, default_persona: str
    ) -> Optional[str]:
        """The persona the client resolves for the selected user, or None when
        the client has no such lookup (the chat agent then keeps the persona it
        was given). Defaults to None: the old lookup found no
        ``get_selected_user_context`` for a client that had none."""
        return None

"""The tenancy services the moved routes use, built once and swappable in tests.

Same style as ``control_plane.auth.dependencies`` (which builds auth's own
services, sign-in included): each factory is ``functools.cache``d and takes
no arguments, so a route asks for it with ``Depends(factory)`` and a test
replaces it with ``app.dependency_overrides[factory] = lambda: fake``.

``get_user_directory`` is the client's ``UserAttributeSource`` from the
extension registry, the same one the shared access check uses (one lookup
path). Both packs register the old per-tenant user seeder there for now
(``clients/<x>/legacy_users.py``), so ``/auth/me`` and the flag conditions
behind ``/tenant/settings`` read it exactly as the old routes did.
"""

from __future__ import annotations

from functools import cache

from control_plane.auth import UserManagement
from control_plane.auth.dependencies import get_tenant_settings_service
from control_plane.config import get_settings
from control_plane.features.admin import Admin
from control_plane.features.analytics import Analytics
from control_plane.features.call_logging import CallLogging
from control_plane.features.conversations import Chat, Conversations
from control_plane.features.field_insights import FieldInsights
from control_plane.features.notifications import Notifications
from control_plane.features.voice import LiveCalls, Voice
from control_plane.tenancy import (
    FeatureFlagService,
    PostHogFlags,
    UserAttributeSource,
    get_extensions,
)


@cache
def get_user_directory() -> UserAttributeSource:
    """The client's user directory (its registered ``UserAttributeSource``)."""
    return get_extensions().get(UserAttributeSource)


@cache
def get_posthog_flags() -> PostHogFlags:
    return PostHogFlags(get_settings().feature_flags)


@cache
def get_feature_flag_service() -> FeatureFlagService:
    return FeatureFlagService(
        get_tenant_settings_service(),
        attributes=get_user_directory(),
        posthog=get_posthog_flags(),
    )


@cache
def get_conversations() -> Conversations:
    """The conversations feature (sessions, feedback, preferences)."""
    return Conversations()


@cache
def get_voice() -> Voice:
    """The voice feature (web calls, provider webhooks)."""
    return Voice()


@cache
def get_live_calls() -> LiveCalls:
    """This process's live voice calls (GPT-Live): one tracker, so a call can be
    ended and every call closed at shutdown."""
    return LiveCalls()


@cache
def get_chat() -> Chat:
    """Chat turns and their streams (conversations; run by the agent harness)."""
    return Chat()


@cache
def get_analytics() -> Analytics:
    """The analytics feature (dashboards, metrics, scorecard, feature-extract
    admin)."""
    return Analytics()


@cache
def get_field_insights() -> FieldInsights:
    """The field insights feature (HCP directory, alignments, territory map,
    rep dashboard, alerts, target lists)."""
    return FieldInsights()


@cache
def get_notifications() -> Notifications:
    """The notifications feature (inbox, admin send, system variables)."""
    return Notifications()


@cache
def get_user_management() -> UserManagement:
    """Auth's admin user management (list, create, update, delete users)."""
    return UserManagement()


@cache
def get_call_logging() -> CallLogging:
    """The call logging feature (CRM Overview, the partner CRM-read API)."""
    return CallLogging()


@cache
def get_admin() -> Admin:
    """The admin feature (the storage browser)."""
    return Admin()


__all__ = [
    "get_admin",
    "get_analytics",
    "get_call_logging",
    "get_chat",
    "get_conversations",
    "get_field_insights",
    "get_notifications",
    "get_feature_flag_service",
    "get_posthog_flags",
    "get_user_directory",
    "get_user_management",
]

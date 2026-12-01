"""Everything a prompt needs to know about one request, worked out once.

A client's provider builds the ``PromptContext`` (who the rep is, which channel, the
request's inputs) and hands the same object to the router and to every section, so no
section looks the rep up again and every part of the prompt agrees about who it is for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Optional, Tuple


class Channel(str, Enum):
    """Where the prompt is used: a typed chat or a voice call."""

    CHAT = "chat"
    VOICE = "voice"


@dataclass(frozen=True)
class VisitInputs:
    """What the voice setup knows about the visit a post-call session is logging.

    ``crm_call_context`` is a scheduled CRM record the rep started from;
    ``pre_selected_context`` the HCP(s) and/or account the rep picked in the app;
    ``eager_resolutions`` what the setup's lookup found for that pick (each with a
    ``context`` text); ``pick_resolved`` whether the pick needs no live lookup (it was
    resolved, or carries real ids).
    """

    crm_call_context: Optional[Mapping[str, Any]] = None
    pre_selected_context: Optional[Mapping[str, Any]] = None
    eager_resolutions: Optional[Tuple[Mapping[str, Any], ...]] = None
    pick_resolved: bool = False


@dataclass(frozen=True)
class PromptContext:
    """One request, as the prompt sees it.

    ``surface`` names which wording variant a section reads (for example a chat or a
    voice variant of the same block). The prompt being rendered sets it, so the context a
    provider builds leaves it empty. ``detail`` carries everything client-specific (who
    the rep is in the client's terms: a persona, a product line; its config): only
    that client's sections read it, so core never names those concepts.
    """

    tenant: str
    channel: Channel
    user_id: str
    now: datetime
    summary: Optional[str] = None
    focus: Optional[Mapping[str, Any]] = None
    realtime_enabled: bool = False
    s2s_enabled: bool = False
    surface: Optional[str] = None
    visit: Optional[VisitInputs] = None
    detail: Any = field(default=None, compare=False)

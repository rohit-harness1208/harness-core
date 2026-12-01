"""The entry point a client implements to hand out its prompts.

Core's features ask the deployed client's provider for a prompt of a kind: the chat
and voice pre-call prompts (``pre_call``), the voice post-call prompt (``post_call``),
the session extraction and the analytics run categoriser. Everything else a pack
renders (summaries, judges, extraction prompts) is the pack's own business and lives
in the pack.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, Mapping, Optional, Sequence, Tuple

from control_plane.prompts.base import RenderedPrompt
from control_plane.prompts.context import Channel, PromptContext, VisitInputs
from control_plane.prompts.registry import registry
from control_plane.prompts.router import pick
from control_plane.prompts.skills import SkillError


class BasePromptProvider(ABC):
    """Builds the request's context once, picks the prompt, renders it.

    A client sets ``client`` (the name its prompts register under) and implements
    ``build_context``; the other hooks are for the prompts it has.
    """

    client: ClassVar[str]

    @abstractmethod
    def build_context(
        self,
        user_id: str,
        tenant_id: str,
        channel: Channel,
        *,
        summary: Optional[str] = None,
        focus: Optional[Mapping[str, Any]] = None,
        realtime_enabled: bool = False,
        s2s_enabled: bool = False,
    ) -> PromptContext:
        """Everything the prompts need to know about this request."""

    def build_post_call_context(
        self,
        user_id: str,
        tenant_id: str,
        *,
        user_role: Optional[str] = None,
        selected_sub_ta: Optional[str] = None,
        s2s_enabled: bool = False,
        visit: Optional[VisitInputs] = None,
    ) -> PromptContext:
        """Everything the post-call prompts need. Clients with post-call prompts
        implement it."""
        raise NotImplementedError(f"{type(self).__name__} has no post-call prompts")

    def get_session_extract_prompt(
        self, persona: Optional[str] = None, sub_tas: Optional[Sequence[str]] = None
    ) -> Tuple[str, Dict[Tuple[str, ...], str]]:
        """The session-extraction system prompt, and each form field's instruction
        (by its path in the client's form config). Clients with one implement it."""
        raise NotImplementedError(f"{type(self).__name__} has no session extraction")

    def get_run_category_prompt(
        self, kind: str, categories_with_desc: str, content: str
    ) -> str:
        """The analytics run categoriser's prompt for one kind of run
        (``post_call``, ``text_and_voice``, ``msl``, ``tll``) around the given
        categories. The wording is the client's; a client without it raises."""
        raise NotImplementedError(f"{type(self).__name__} has no run category prompt")

    def problems(self) -> Tuple[str, ...]:
        """What is wrong with the client's own prompt files beyond its registered
        prompts (checked at startup). Default: nothing."""
        return ()

    def pick_prompt(self, kind: str, ctx: PromptContext):
        """The prompt class of ``kind`` for ``ctx``, chosen among this client's
        prompts for the request's channel."""
        prompts = [
            p
            for p in registry.all(self.client, kind)
            if getattr(p, "channel", ctx.channel) == ctx.channel
        ]
        return pick(prompts, ctx)

    def render(self, kind: str, ctx: PromptContext) -> RenderedPrompt:
        """The prompt of ``kind`` for ``ctx``, chosen among this client's prompts for
        the request's channel."""
        return self.pick_prompt(kind, ctx)().render(ctx)

    def load_skill(self, name: str, ctx: PromptContext) -> str:
        """A skill the chat agent's prompt for ``ctx`` offers, rendered for it.

        Raises ``SkillError`` (its message lists the offered skills) for a skill
        that prompt does not offer, or when it offers none."""
        prompt = self.pick_prompt("pre_call", ctx)()
        if not hasattr(prompt, "load_skill"):
            raise SkillError("No skills are available in this session.")
        return prompt.load_skill(name, ctx)

    def skill_files(self, ctx: PromptContext) -> Dict[str, str]:
        """Every skill the chat agent's prompt for ``ctx`` offers, as ``SKILL.md``
        texts by name (empty when it offers none)."""
        prompt = self.pick_prompt("pre_call", ctx)()
        return prompt.skill_files(ctx) if hasattr(prompt, "skill_files") else {}

    def get_system_prompt(
        self,
        provider_user_id: str,
        tenant_id: str,
        source: Optional[str] = None,
        pre_selected_context: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """The chat pre-call prompt. ``source`` is accepted for the old contract."""
        del source
        ctx = self.build_context(
            provider_user_id, tenant_id, Channel.CHAT, focus=pre_selected_context
        )
        return self.render("pre_call", ctx).text

    def get_assist_prompt(
        self,
        tam_user_id: str,
        tenant_id: str,
        summary_until_last_run: Optional[str] = None,
        pre_selected_context: Optional[Mapping[str, Any]] = None,
        realtime_enabled: bool = False,
        s2s_enabled: bool = False,
    ) -> str:
        """The voice pre-call prompt."""
        ctx = self.build_context(
            tam_user_id,
            tenant_id,
            Channel.VOICE,
            summary=summary_until_last_run,
            focus=pre_selected_context,
            realtime_enabled=realtime_enabled,
            s2s_enabled=s2s_enabled,
        )
        return self.render("pre_call", ctx).text

    def post_call_appendix(self, ctx: PromptContext) -> str:
        """What this client's post-call prompt adds after its own text from the
        visit inputs (the visit briefing, a closing rule), each part led by a
        blank line. The voice setup appends it to a caller-supplied prompt, as
        it appended the briefing before. Default: nothing."""
        return ""

    def _post_call_context(
        self,
        tam_user_id: str,
        tenant_id: str,
        user_role: Optional[str],
        selected_sub_ta: Optional[str],
        s2s_enabled: bool,
        crm_call_context: Optional[Mapping[str, Any]],
        pre_selected_context: Optional[Mapping[str, Any]],
        eager_resolutions: Optional[Sequence[Mapping[str, Any]]],
        pick_resolved: bool,
    ) -> PromptContext:
        return self.build_post_call_context(
            tam_user_id,
            tenant_id,
            user_role=user_role,
            selected_sub_ta=selected_sub_ta,
            s2s_enabled=s2s_enabled,
            visit=VisitInputs(
                crm_call_context=crm_call_context,
                pre_selected_context=pre_selected_context,
                eager_resolutions=tuple(eager_resolutions)
                if eager_resolutions is not None
                else None,
                pick_resolved=pick_resolved,
            ),
        )

    def get_post_call_appendix(
        self,
        tam_user_id: str,
        tenant_id: str,
        user_role: Optional[str] = None,
        selected_sub_ta: Optional[str] = None,
        s2s_enabled: bool = False,
        crm_call_context: Optional[Mapping[str, Any]] = None,
        pre_selected_context: Optional[Mapping[str, Any]] = None,
        eager_resolutions: Optional[Sequence[Mapping[str, Any]]] = None,
        pick_resolved: bool = False,
    ) -> str:
        """``post_call_appendix`` for these inputs (see ``get_post_call_prompt``)."""
        ctx = self._post_call_context(
            tam_user_id,
            tenant_id,
            user_role,
            selected_sub_ta,
            s2s_enabled,
            crm_call_context,
            pre_selected_context,
            eager_resolutions,
            pick_resolved,
        )
        return self.post_call_appendix(ctx)

    async def get_post_call_prompt(
        self,
        tam_user_id: str,
        tenant_id: str,
        user_role: Optional[str] = None,
        selected_sub_ta: Optional[str] = None,
        s2s_enabled: bool = False,
        crm_call_context: Optional[Mapping[str, Any]] = None,
        pre_selected_context: Optional[Mapping[str, Any]] = None,
        eager_resolutions: Optional[Sequence[Mapping[str, Any]]] = None,
        pick_resolved: bool = False,
    ) -> Tuple[str, str]:
        """The post-call prompt and its variant name (stored on the session).

        The visit inputs come from the voice setup, which looks the rep's pick up itself
        (it also scopes the call's tools by it); the prompt writes the briefing from
        them."""
        ctx = self._post_call_context(
            tam_user_id,
            tenant_id,
            user_role,
            selected_sub_ta,
            s2s_enabled,
            crm_call_context,
            pre_selected_context,
            eager_resolutions,
            pick_resolved,
        )
        rendered = self.render("post_call", ctx)
        return rendered.text, rendered.variant

"""``LearnerModel`` over the LLM gateway (the one door to every model call).

Every judgement of the learner, gate and watchdogs goes through here: the
Responses API with a strict JSON schema, so the reply is structured and the
tokens it cost are known. The use case names the model and params; it defaults
to the agent's own (``pre_call_agent``) and a deployment can point it at a
dedicated ``adaptive_learner`` entry in its client's model overrides.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from control_plane.agent.adaptive.learning.ports import LearnerModel, ModelReply
from control_plane.connectors.llm.gateway import LlmGateway
from control_plane.prompts.base import RenderedPrompt

DEFAULT_USE_CASE = "pre_call_agent"


def first_json_object(text: str) -> Any:
    """The JSON value at the start of ``text``; anything the model wrote after it is ignored (a strict
    schema still sometimes comes back with a trailing line or a repeated object)."""
    value, _ = json.JSONDecoder().raw_decode(text.lstrip())
    return value


class GatewayLearnerModel(LearnerModel):
    def __init__(
        self,
        gateway: LlmGateway,
        use_case: str = DEFAULT_USE_CASE,
        *,
        reasoning_effort: str = "low",
    ) -> None:
        self.gateway = gateway
        self.use_case = use_case
        self.reasoning_effort = reasoning_effort

    async def json(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        schema: Mapping[str, Any],
        max_output_tokens: int = 3000,
    ) -> ModelReply:
        response = await self.gateway.acreate(
            self.use_case,
            RenderedPrompt(text=user, variant=f"adaptive_learner:{purpose}"),
            api="responses",
            instructions=system,
            text={
                "format": {
                    "type": "json_schema",
                    "name": purpose,
                    "schema": dict(schema),
                    "strict": True,
                }
            },
            max_output_tokens=max_output_tokens,
            reasoning={"effort": self.reasoning_effort},
        )
        usage = getattr(response, "usage", None)
        details = getattr(usage, "input_tokens_details", None)
        return ModelReply(
            first_json_object(response.output_text),
            int(getattr(usage, "input_tokens", 0) or 0),
            int(getattr(usage, "output_tokens", 0) or 0),
            int(getattr(details, "cached_tokens", 0) or 0),
        )


__all__ = ["DEFAULT_USE_CASE", "GatewayLearnerModel"]

"""Caption model-written Python for the rep: what the code does, in steps.

Copied from ``libs/workflow/tools/python_executor.py`` (``get_summary`` and
``CodeSummary``). Changes: ``get_summary`` goes through the LLM gateway (use
case ``python_executor_summary``; the same request: the system message, then
the code as the user message, parsed into ``CodeSummary`` with the 30 s
timeout, the model's fallback on a rejected model, and ``gpt-4.1`` without
params on a deployment without the Azure keys). It runs the synchronous call in
a worker thread and returns the same "unavailable" captions on any error. The
sandbox run itself is the sandbox connector's (``connectors.sandbox``).
"""

import asyncio
import logging
from typing import List, Optional

from pydantic import BaseModel, Field

from control_plane.connectors.llm import LlmGateway
from control_plane.prompts.base import RenderedPrompt
from control_plane.tenancy import get_tenant_context

logger = logging.getLogger(__name__)

USE_CASE = "python_executor_summary"

# Bounds the caption request. Without it the SDK default (600s) applies, and a
# caller that stopped waiting still leaves the worker thread parked that long.
SUMMARY_REQUEST_TIMEOUT_SECONDS = 30.0

SUMMARY_SYSTEM_PROMPT = """
You will be given a piece of code.

Briefly explain what this Python code does in 1-2 sentences. Focus on the main purpose and expected outcome.

Summary should be in the form of: I will now ... (as if you are talking to the user and explaining what you are doing)

You will also return a one line summary of the code. Something like "Extracting ...", "Analyzing ...", "Calculating ...", etc.

You will also return a list of steps taken to solve the problem. Something like 'Loaded X, Y, Z data', 'Filtered by ...', 'Calculated ...', etc. Each step should be a concise phrase.
"""  # noqa: E501


class CodeSummary(BaseModel):
    summary: str = Field(description="A brief summary of what the code does")
    one_line_summary: str = Field(
        description="A one line summary of the code. Something like 'Extracting ...', 'Analyzing ...', 'Calculating ...', etc."  # noqa: E501
    )
    code_steps: List[str] = Field(
        description="A list of steps taken to solve the problem. Something like 'Loaded X, Y, Z data', 'Filtered by ...', 'Calculated ...', etc. Each step should be a concise phrase."  # noqa: E501
    )


def _gateway() -> LlmGateway:
    return LlmGateway.for_client(get_tenant_context().config)


async def get_summary(code: str, gateway: Optional[LlmGateway] = None) -> dict:
    """Generate a summary of what the code does using LLM."""
    try:
        llm = gateway or _gateway()
        # The client is synchronous; run it off the event loop so callers can
        # overlap the summary with the sandbox run instead of stalling on it.
        completion = await asyncio.to_thread(
            llm.parse,
            USE_CASE,
            RenderedPrompt(text=f"Here is the code:\n\n{code}\n\n", variant=USE_CASE),
            CodeSummary,
            messages_before=[{"role": "system", "content": SUMMARY_SYSTEM_PROMPT}],
            timeout=SUMMARY_REQUEST_TIMEOUT_SECONDS,
        )

        structured_data = completion.choices[0].message.parsed.model_dump()
        return {
            "summary": structured_data["summary"],
            "one_line_summary": structured_data["one_line_summary"],
            "code_steps": structured_data["code_steps"],
        }
    except Exception as e:
        logger.warning(f"Error generating summary: {e}")
        return {
            "summary": "Code analysis unavailable",
            "one_line_summary": "Code analysis unavailable",
            "code_steps": ["Code analysis unavailable"],
        }


__all__ = ["CodeSummary", "SUMMARY_SYSTEM_PROMPT", "get_summary"]

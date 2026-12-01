"""``python_executor``: run model-written Python in the deployment's sandbox.

The sandbox (the kernel's ``Sandbox`` plug) has direct database access via
``DATABASE_URL``; model-written code queries it with ``pd.read_sql()``.

What is specific to a client's data stays in its pack, behind ``CodeScope``
(registered like any extension point): what the model is told about the data
layer (``chat_description``), the checks and rewrites a call goes through
before it runs (``prepare``: placeholders, rejections, row scoping) and the
hint appended to a failed run (``error_hint``). A client without a
``CodeScope`` runs the code as written, with the generic description.
"""

# Copied from ``libs/tenant_configs/clienta/workflow_tools/tools/python_executor.py``
# (by way of the client pack's copy). Changes: a core builtin tool
# (``PythonExecutor``, enabled per client with ``builtin_tools``); the J&J
# data-layer steps (the ``__USER_EMAIL__`` placeholder, bind-cast rewrite,
# unknown-table rejection, sleeve scoping, schema hints) and the chat
# description moved to the J&J pack's ``CodeScope``; the sandbox run is the
# kernel's (``run_in_sandbox``); stdlib logging. Tool name, args schema, the
# summary grace window, the result card and the order of the steps unchanged.

import asyncio
import dataclasses
import logging
from typing import Annotated, Optional

from langchain_core.tools import InjectedToolArg, tool

from control_plane.agent.kernel import run_in_sandbox
from control_plane.agent.tools.base import Need
from control_plane.agent.tools.code_execution import CodeExecution
from control_plane.agent.tools.code_summary import get_summary
from control_plane.agent.tools.langchain import LangChainTool
from control_plane.agent.tools.spec import ParamSpec, ToolSpec
from control_plane.tenancy import get_extensions

logger = logging.getLogger(__name__)

NAME = "python_executor"

# The caption is a UI nicety and depends only on the code, so it runs alongside
# the sandbox. Once the sandbox returns it gets this much longer, then the step
# returns without it — it must never be what the rep is waiting on.
_SUMMARY_GRACE_SECONDS = 2.0

_SUMMARY_UNAVAILABLE = {
    "summary": "Code analysis unavailable",
    "one_line_summary": "Code analysis unavailable",
    "code_steps": ["Code analysis unavailable"],
}

DEFAULT_CHAT_DESCRIPTION = """Run Python code in a sandboxed container with direct database access.

Use it for questions that need aggregations, analytics or filtering across many
records. Write a complete script: connect with
sqlalchemy.create_engine(os.environ["DATABASE_URL"]), query with
pd.read_sql(text(...), conn, params={...}) using :param placeholders, and
print() every result you need (implicit returns are not shown)."""

SPEC = ToolSpec(
    name=NAME,
    chat_description=DEFAULT_CHAT_DESCRIPTION,
    params=(ParamSpec("code"), ParamSpec("timeout"), ParamSpec("user_email")),
)


@dataclasses.dataclass(frozen=True)
class PreparedCode:
    """A call's code after the client's checks.

    ``code`` is what the sandbox runs; ``shown_code`` what the rep sees (and the
    caption describes); ``rejection``, when set, is the model-facing reason the
    call does not run at all.
    """

    code: str
    shown_code: str
    rejection: Optional[str] = None


class CodeScope:
    """A client's data-layer rules for ``python_executor`` (extension point).

    The defaults run the code as written with the generic description.
    """

    #: What the chat model is told about the tool; None: the generic text.
    chat_description: Optional[str] = None

    async def prepare(self, code: str, provider_user_id: Optional[str]) -> PreparedCode:
        """The code to run for ``provider_user_id`` (the session's rep)."""
        del provider_user_id
        return PreparedCode(code=code, shown_code=code)

    def error_hint(self, shown_code: str, output: str) -> Optional[str]:
        """Text appended to a failed run's output; None for nothing."""
        del shown_code, output
        return None


def code_scope() -> CodeScope:
    """The deployed client's ``CodeScope``, else the default."""
    return get_extensions().get(CodeScope, None) or CodeScope()


@tool(description=DEFAULT_CHAT_DESCRIPTION)
async def python_executor(
    code: str,
    provider_user_id: Annotated[str | None, InjectedToolArg] = None,
    tenant_name: Annotated[str | None, InjectedToolArg] = None,
    persona: Annotated[str | None, InjectedToolArg] = None,
    timeout: float = 15.0,
    user_email: str = None,
):
    """
    Execute Python code in a sandboxed container with direct database access.
    """
    prepared = await code_scope().prepare(code, provider_user_id)
    if prepared.rejection is not None:
        message = prepared.rejection
        return _result(
            prepared.shown_code, f"[exit 1]\n{message}", message, _SUMMARY_UNAVAILABLE
        )

    shown_code = prepared.shown_code
    summary_task = asyncio.create_task(get_summary(shown_code))
    rc, out = await run_in_sandbox(prepared.code, timeout=max(timeout, 60.0))

    return_context = out if rc == 0 else f"[exit {rc}]\n{out}"
    if rc != 0:
        hint = code_scope().error_hint(shown_code, out)
        if hint:
            return_context = f"{return_context}\n{hint}"

    return _result(shown_code, return_context, out, await _settle_summary(summary_task))


async def _settle_summary(task: asyncio.Task) -> dict:
    """The caption if it is ready within the grace window, else the fallback."""
    try:
        return await asyncio.wait_for(task, timeout=_SUMMARY_GRACE_SECONDS)
    except asyncio.TimeoutError:
        logger.info("[python_executor] summary exceeded grace window; skipped")
    except Exception:
        logger.warning("[python_executor] summary failed", exc_info=True)
    return _SUMMARY_UNAVAILABLE


def _result(code: str, context: str, execution_result: str, summary: dict) -> dict:
    return {
        "context": context,
        "extra_kwargs": {
            "tool_display_name": "Python Executor",
            "tool_details": CodeExecution(
                code=code,
                summary=summary["summary"],
                one_line_summary=summary["one_line_summary"],
                execution_result=execution_result,
                code_steps=summary["code_steps"],
            ),
        },
    }


class PythonExecutor(LangChainTool):
    """The builtin ``python_executor``: the session's rep, tenant, persona,
    email and source are injected on chat, and no rep means no data access
    (fail closed). The chat description is the client's ``CodeScope`` text
    when it has one."""

    def __init__(self, scope: Optional[CodeScope] = None) -> None:
        scope = scope or code_scope()
        bound = python_executor
        if scope.chat_description is not None:
            bound = python_executor.model_copy(
                update={"description": scope.chat_description}
            )
        description = scope.chat_description or DEFAULT_CHAT_DESCRIPTION
        super().__init__(
            bound,
            needs={
                "source": Need.SOURCE,
                "provider_user_id": Need.SELECTED_REP,
                "tenant_name": Need.TENANT,
                "persona": Need.PERSONA,
                "user_email": Need.USER_EMAIL,
            },
            requires={
                Need.SELECTED_REP: "Data access is unavailable for this session."
            },
            spec=dataclasses.replace(SPEC, chat_description=description),
        )


__all__ = [
    "CodeScope",
    "DEFAULT_CHAT_DESCRIPTION",
    "PreparedCode",
    "PythonExecutor",
    "SPEC",
    "code_scope",
    "python_executor",
]

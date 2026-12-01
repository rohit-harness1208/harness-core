import asyncio
import base64
import io
import logging
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Annotated, List, Optional

import httpx
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

from libs.data_models.feature_flag.feature_flag_models import FEATURE_FLAG_KEYS
from libs.data_models.workflow.workflow_models import CodeExecution
from libs.feature_flagging.feature_flagging import feature_flagging
from libs.workflow.llm_models import call_with_fallback, get_llm_config

# Sandbox executor URL from environment variable
# Both local dev and AWS EC2 sandbox use port 8001
SANDBOX_EXECUTOR_URL = os.getenv("SANDBOX_EXECUTOR_URL", "http://localhost:8001")

# Bounds the caption request. Without it the SDK default (600s) applies, and a
# caller that stopped waiting still leaves the worker thread parked that long.
SUMMARY_REQUEST_TIMEOUT_SECONDS = 30.0


class CodeSummary(BaseModel):
    summary: str = Field(description="A brief summary of what the code does")
    one_line_summary: str = Field(
        description="A one line summary of the code. Something like 'Extracting ...', 'Analyzing ...', 'Calculating ...', etc."
    )
    code_steps: List[str] = Field(
        description="A list of steps taken to solve the problem. Something like 'Loaded X, Y, Z data', 'Filtered by ...', 'Calculated ...', etc. Each step should be a concise phrase."
    )


def _get_client() -> tuple:
    # Delegate to the shared ClientA client builder to avoid drift; imported
    # locally to sidestep a circular import (provider -> tools -> this module).
    from libs.tenant_configs.clienta.workflow.provider import _get_clienta_client

    return _get_clienta_client("python_executor_summary")


async def get_summary(code: str) -> dict:
    """Generate a summary of what the code does using LLM."""
    try:
        client, model = _get_client()
        # The client is synchronous; run it off the event loop so callers can
        # overlap the summary with the sandbox run instead of stalling on it.
        messages = [
            {
                "role": "system",
                "content": """
You will be given a piece of code.

Briefly explain what this Python code does in 1-2 sentences. Focus on the main purpose and expected outcome.

Summary should be in the form of: I will now ... (as if you are talking to the user and explaining what you are doing)

You will also return a one line summary of the code. Something like "Extracting ...", "Analyzing ...", "Calculating ...", etc.

You will also return a list of steps taken to solve the problem. Something like 'Loaded X, Y, Z data', 'Filtered by ...', 'Calculated ...', etc. Each step should be a concise phrase.
""",
            },
            {
                "role": "user",
                "content": f"Here is the code:\n\n{code}\n\n",
            },
        ]
        completion = await asyncio.to_thread(
            call_with_fallback,
            get_llm_config("python_executor_summary"),
            model,
            lambda m, params: client.beta.chat.completions.parse(
                model=m,
                messages=messages,
                response_format=CodeSummary,
                timeout=SUMMARY_REQUEST_TIMEOUT_SECONDS,
                **params,
            ),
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


def get_secure_data_path(user_workdir: Optional[str] = None) -> str:
    """
    Get the local data directory path on the host machine.
    This is where we READ files from to send to the sandbox.
    """
    # Resolve relative workdir against CWD first — sync_user_data() stores
    # files relative to CWD, so this works in both local dev and Docker.
    if user_workdir and not Path(user_workdir).is_absolute():
        cwd_based = Path.cwd() / user_workdir
        if cwd_based.exists() and cwd_based.is_dir():
            return str(cwd_based.resolve())

    current_dir = Path(__file__).resolve().parent
    search_dir = current_dir
    base_data_path = None

    # Locate the src/data directory by traversing up
    while search_dir.parent != search_dir:
        if (search_dir / "src").exists() and not search_dir.name == "src":
            base_data_path = search_dir / "src" / "data"
            break
        search_dir = search_dir.parent

    if not base_data_path:
        base_data_path = Path.cwd() / "data"

    if user_workdir:
        user_path = Path(user_workdir)
        if not user_path.is_absolute():
            clean_user_workdir = user_workdir.lstrip("./")
            if clean_user_workdir.startswith("data/"):
                clean_user_workdir = clean_user_workdir[5:]

            full_user_path = base_data_path / clean_user_workdir
            if full_user_path.exists():
                return str(full_user_path.resolve())
        else:
            try:
                user_path.resolve().relative_to(base_data_path.resolve())
                if user_path.exists():
                    return str(user_path.resolve())
            except ValueError:
                print(
                    "[DEBUG] User workdir outside data directory, ignoring for security"
                )

    base_data_path.mkdir(parents=True, exist_ok=True)
    return str(base_data_path.resolve())


def create_data_tar(data_path: str) -> Optional[str]:
    """
    Create a base64-encoded gzipped tar archive of the data directory.
    Returns None if the directory doesn't exist or is empty.
    """
    data_dir = Path(data_path)
    if not data_dir.exists() or not data_dir.is_dir():
        return None

    # Check if directory has any contents
    contents = list(data_dir.iterdir())
    if not contents:
        return None

    try:
        tar_buffer = io.BytesIO()
        with tarfile.open(fileobj=tar_buffer, mode="w:gz") as tar:
            for item in contents:
                tar.add(str(item), arcname=item.name)

        tar_bytes = tar_buffer.getvalue()
        return base64.b64encode(tar_bytes).decode("utf-8")
    except Exception as e:
        print(f"[WARNING] Failed to create data tar: {e}")
        return None


async def run_python_with_sandbox(
    code: str,
    workdir: Optional[str] = None,
    timeout: float = 15.0,
    data_tar_base64: Optional[str] = None,
) -> tuple[int, str]:
    """
    Run Python code by sending it to the remote sandbox executor service.
    Data is packaged as a tar archive and sent with the request.

    If `data_tar_base64` is provided, it is sent as-is — callers that build
    the tar in memory (e.g. ClientA pulling rep data from Postgres) bypass the
    disk-based `workdir` path entirely.
    """
    if data_tar_base64 is None:
        host_data_path = get_secure_data_path(workdir)
        data_tar_base64 = create_data_tar(host_data_path)

    # Prepare request payload
    payload = {
        "code": code,
        "timeout": timeout,
    }
    if data_tar_base64:
        payload["data_tar_base64"] = data_tar_base64

    # HTTP timeout includes buffer for network overhead
    http_timeout = timeout + 30.0

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(http_timeout)) as client:
            response = await client.post(
                f"{SANDBOX_EXECUTOR_URL}/execute",
                json=payload,
            )
            response.raise_for_status()

            result = response.json()
            exit_code = result.get("exit_code", 1)
            output = result.get("output", "")
            error = result.get("error")

            if error and exit_code != 0:
                return exit_code, error
            return exit_code, output or "Code executed successfully (no output)"

    except httpx.TimeoutException:
        return (
            1,
            f"Execution timed out after {http_timeout} seconds (code timeout: {timeout}s + 30s network buffer)",
        )
    except httpx.HTTPStatusError as e:
        return 1, f"Sandbox service error: {e.response.status_code} - {e.response.text}"
    except httpx.ConnectError:
        return 1, "Failed to connect to sandbox executor service"
    except Exception as e:
        return 1, f"System Error: {e}"


async def run_python_async(
    code: str,
    workdir: Optional[str] = None,
    timeout: float = 15.0,
    env: Optional[dict] = None,
) -> tuple[int, str]:
    """
    Run Python code in a secure subprocess with restricted file access.
    Returns (exit_code, combined_output).
    """
    # Get secure data directory - validate user-provided workdir for security
    secure_workdir = get_secure_data_path(workdir)

    # Create restricted environment
    restricted_env = {
        "PYTHONPATH": "",  # Clear Python path
        "PATH": "/usr/bin:/bin",  # Minimal PATH
        "HOME": secure_workdir,  # Set HOME to data directory
        "TMPDIR": secure_workdir,  # Set temp directory to data directory
        # Force UTF-8 everywhere so non-ASCII chars in LLM code / CSV data
        # (em-dashes, bullets, accented HCP names, etc.) don't trip
        # "SyntaxError: Non-UTF-8 code starting with '\\x97' ..." on Windows
        # or on containers with a non-UTF-8 default locale.
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
    }

    # Add any safe environment variables from the input
    if env:
        safe_env_vars = ["PYTHONIOENCODING", "LANG", "LC_ALL"]
        for key, value in env.items():
            if key in safe_env_vars:
                restricted_env[key] = value
    # Write the code to a temp file in the secure directory.
    # Force UTF-8 so the bytes on disk match what CPython expects when it
    # reads the source file (Py3 assumes UTF-8 unless a PEP 263 declaration
    # or BOM is present). Without encoding="utf-8" Python falls back to the
    # platform locale (cp1252 on Windows), which turns characters like the
    # em-dash "—" into byte 0x97 and causes:
    #   SyntaxError: Non-UTF-8 code starting with '\\x97' ... no encoding declared
    tmp = tempfile.NamedTemporaryFile(
        "w",
        suffix=".py",
        delete=False,
        dir=secure_workdir,
        encoding="utf-8",
        newline="",
    )
    try:
        # Add security wrapper to the code. The PEP 263 coding declaration is
        # belt-and-braces in case something downstream writes/re-reads this
        # file under a non-UTF-8 locale.
        secured_code = f"""# -*- coding: utf-8 -*-
# Security wrapper - restrict file operations to current directory only
import os
import sys
from pathlib import Path


# Override built-in open to restrict file access
_original_open = open
def secure_open(file, *args, **kwargs):
    file_path = Path(file).resolve()
    allowed_path = Path(os.getcwd()).resolve()
    
    # Allow access to Python libraries and system files that libraries need
    allowed_patterns = [
        '/usr/lib',
        '/System/Library',
        '/private/var/db/timezone',
        '.venv/lib/python',
        'site-packages',
        '__pycache__'
    ]
    
    file_str = str(file_path)
    is_library_file = any(pattern in file_str for pattern in allowed_patterns)
    
    
    if is_library_file:
        return _original_open(file, *args, **kwargs)
    
    try:
        file_path.relative_to(allowed_path)
    except ValueError:
        raise PermissionError(f"Access denied: File access restricted to data directory only")
    return _original_open(file, *args, **kwargs)

# Replace built-in open
import builtins
builtins.open = secure_open

# User code starts here:
{code}
"""

        tmp.write(secured_code)
        tmp.flush()
        tmp.close()

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            tmp.name,
            cwd=secure_workdir,  # Always use secure data directory
            env=restricted_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            # Make sure the process actually terminates
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                pass
            return 124, "Timed out"

        out = (stdout or b"").decode(errors="replace") + (stderr or b"").decode(
            errors="replace"
        )
        result = out.strip() or "Code executed successfully (no output)"
        return proc.returncode, result
    finally:
        Path(tmp.name).unlink(missing_ok=True)


python_executor_tool_instruction = """
    - Use the python_executor tool to run Python code when needed.
    - This tool is used for complex queries that require aggregations, analytics, or filtering across multiple HCPs/sites.
    - DO NOT use this tool when the user asks about a specific HCP or site by name - use get_hcp_info or get_site_info instead.
    - Sales data analysis: Use python_executor for complex sales analysis that requires:
        - Aggregating sales data across multiple sites
        - Time-series analysis (e.g., "Show product trends over last 6 months")
        - Calculations involving multiple DataFrames (e.g., joining fact_sales with dim_hcp or dim_site for filtering)
        - Comparative analysis (e.g., "Compare product volume across all P1 accounts")
        - Market share calculations across territories or segments
        - For simple single-site sales queries, use get_site_info with include_sales=True instead
        - Getting NBA suggestions for a longer time period, doing complex analysis etc.
    - This tool accepts a string of python code which runs as a script. So everytime you call this, pass in the entire script.
    - You will be able to see the output of print() statements as tool result.
    - The code should be self-contained and not rely on any external variables or previous code executions.
    - The backend preloads scoped structured datasets from Postgres into pandas DataFrames when user context is available: dim_tam, dim_hcp, dim_site, fact_hcp_interactions, fact_sales, fact_nba.
    - Prefer get_dataset("dataset_name") or direct DataFrame variables. Do NOT call pd.read_csv for structured datasets.
    - For sales/volume queries (e.g., "product trends", "compare volumes across sites", "market share analysis"), use fact_sales when available.
    - You can explore the data and perform multiple code executions as needed.
    - IMPORTANT: Always use print() statements to display results. Don't rely on implicit returns.
    - IMPORTANT: Do NOT call DataFrame.to_markdown(). The sandbox does not include the `tabulate` optional dependency and the call will raise ImportError. To print a DataFrame, use `print(df.to_string(index=False))` instead.
    - When you have the final answer, provide it clearly without using any tools.
    - Always use pandas and other appropriate libraries for data analysis.
    - Format your final answer in markdown.
    - Follow the markdown_formatting_instructions.
    - Don't say things like: "If you'd like, I can export this to CSV or make a plot"."""


def _provider_user_id_from_workdir(workdir: Optional[str]) -> Optional[str]:
    if not workdir:
        return None
    normalized = str(workdir).replace("\\", "/")
    match = re.search(r"(?:^|/)processed/filtered/([^/]+)/data/?$", normalized)
    return match.group(1) if match else None


def _resolve_executor_persona(provider_user_id: str, tenant_name: str) -> str | None:
    try:
        mod = __import__(
            f"libs.tenant_configs.{tenant_name}.user_seeder",
            fromlist=["get_selected_user_context"],
        )
        get_ctx = getattr(mod, "get_selected_user_context", None)
        if get_ctx is not None:
            return get_ctx(tenant_name, provider_user_id, default_persona="tam").persona
    except Exception:
        pass
    return None


@tool(description=python_executor_tool_instruction)
async def python_executor(
    code: str,
    workdir: Annotated[str | None, InjectedToolArg] = None,
    timeout: float = 15.0,
    user_email: str = None,
):
    """
    Execute Python code asynchronously in a secure containerized sandbox.
    """
    provider_user_id = _provider_user_id_from_workdir(workdir)
    if provider_user_id:
        tenant_name = os.getenv("TENANT_NAME", "")
        if not tenant_name:
            return "TENANT_NAME environment variable is not set."
        executor_mod = __import__(
            f"libs.tenant_configs.{tenant_name}.workflow_tools.tools.python_executor",
            fromlist=["run_python_with_structured_data"],
        )
        run_python_with_structured_data = executor_mod.run_python_with_structured_data

        rc, out = await run_python_with_structured_data(
            code,
            provider_user_id=provider_user_id,
            tenant_name=tenant_name,
            persona=_resolve_executor_persona(provider_user_id, tenant_name),
            timeout=max(float(timeout), 30.0),
        )
        code_summary_result = await get_summary(code)
        return_context = out if rc == 0 else f"[exit {rc}]\n{out}"
        extra_kwargs = {
            "tool_display_name": "Python Executor",
            "tool_details": CodeExecution(
                code=code,
                summary=code_summary_result["summary"],
                one_line_summary=code_summary_result["one_line_summary"],
                execution_result=out,
                code_steps=code_summary_result["code_steps"],
            ),
            "success": rc == 0,
        }
        if rc != 0:
            head = (out or "").split("\n", 1)[0].strip()
            error_type = None
            error_message = head
            if ":" in head:
                candidate, _, message = head.partition(":")
                candidate = candidate.strip()
                if candidate and candidate.replace("_", "").isalnum():
                    error_type = candidate
                    error_message = message.strip() or head
            extra_kwargs["exit_code"] = rc
            extra_kwargs["error_type"] = error_type
            extra_kwargs["error_message"] = error_message
        return {"context": return_context, "extra_kwargs": extra_kwargs}

    is_enabled = feature_flagging.is_enabled(
        key=FEATURE_FLAG_KEYS.PYTHON_SANDBOX_ENABLED.value,
        user_email=user_email,
        user_properties={"email": user_email},
    )
    rc, out = None, None
    if is_enabled:
        rc, out = await run_python_with_sandbox(code, workdir=workdir, timeout=timeout)
    else:
        rc, out = await run_python_async(code, workdir=workdir, timeout=timeout)

    if rc == 0:
        return_context = out
    else:
        return_context = f"[exit {rc}]\n{out}"

    # Generate summary in parallel or after execution
    code_summary_result = await get_summary(code)

    extra_kwargs = {
        "tool_display_name": "Python Executor",
        "tool_details": CodeExecution(
            code=code,
            summary=code_summary_result["summary"],
            one_line_summary=code_summary_result["one_line_summary"],
            execution_result=out,
            code_steps=code_summary_result["code_steps"],
        ),
        "success": rc == 0,
    }
    if rc != 0:
        head = (out or "").split("\n", 1)[0].strip()
        error_type = None
        error_message = head
        if ":" in head:
            candidate, _, message = head.partition(":")
            candidate = candidate.strip()
            if candidate and candidate.replace("_", "").isalnum():
                error_type = candidate
                error_message = message.strip() or head
        extra_kwargs["exit_code"] = rc
        extra_kwargs["error_type"] = error_type
        extra_kwargs["error_message"] = error_message

    return {"context": return_context, "extra_kwargs": extra_kwargs}

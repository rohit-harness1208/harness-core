"""The code-execution card a chat tool returns as its ``tool_details``.

Copied from ``libs/data_models/workflow/workflow_models.py`` (``CodeExecution``
only). Unchanged.
"""

from typing import List

from pydantic import BaseModel


class CodeExecution(BaseModel):
    code: str
    summary: str
    one_line_summary: str
    execution_result: str
    code_steps: List[str]


__all__ = ["CodeExecution"]

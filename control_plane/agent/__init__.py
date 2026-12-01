"""The agent harness: everything around the model loop is a plugin.

A small kernel (``kernel.py``) resolves this deployment's plugins from its
client's ``config.yaml`` and a registry: the loop (``runtime/``), the session
store (``session/``), the sandbox (``connectors/sandbox``); the tools are the
client pack's (``tools/``: ``ToolProvider``, ``BaseTool`` and their declared
needs). ``AgentOrchestration.run`` runs one turn with them.

Features import only this package's public names.
"""

from control_plane.agent.domain.events import RunCompleted
from control_plane.agent.domain.requests import RunRequest
from control_plane.agent.orchestration import AgentOrchestration

__all__ = ["AgentOrchestration", "RunCompleted", "RunRequest"]

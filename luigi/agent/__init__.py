"""Agents through a shared tool contract (B4): the service API every client calls, approvals, the call log, the local
MCP server and the agent guide. Design: docs/B4_PLAN.md.

    from luigi.agent import Api, Scope
    Api(store, Scope(projects={"demo"}), client="claude-code").call("get_project", {"project": "demo"})
"""
from __future__ import annotations

from ..editor import tools as _editor_tools  # noqa: E402, F401  (registers the B6 editorial tools on the same contract)
from .api import TOOLS, Api, Scope
from .errors import CODES, AgentError

__all__ = ["CODES", "TOOLS", "AgentError", "Api", "Scope"]

"""Error codes every tool can return (B4.1). Each error says what happened, how to fix it, and whether a retry can work.

The list is the contract: the guide and `list_capabilities` are generated from CODES, and a test keeps them in step.
"""
from __future__ import annotations

CODES: dict[str, str] = {
    "not_found": "An unknown project, asset, item, job, batch or evidence id.",
    "outside_scope": "The project or file is not in what this server was started with (--project, --media-root).",
    "invalid_args": "The tool's arguments do not match its schema.",
    "invalid_ops": "An operation fails its schema or the project validation; every problem is listed.",
    "protected": "An operation touches a protected constraint; only a person can lift it.",
    "stale_revision": "expected_revision is not the head; the changes since are listed.",
    "approval_required": "The action is outside the current approval; a person must approve the request named in details.",
    "budget_exceeded": "The estimate is above what the approval or the project budget allows.",
    "policy_refused": "The execution policy forbids this step or data flow.",
    "preflight_blocked": "The job cannot run on this machine (pack, font, encoder, disk); the lines say how to fix it.",
    "missing_file": "A source file is gone or changed since it was added; relink candidates are listed.",
    "job_not_finished": "The job has not completed yet; poll get_job.",
    "not_ready": "The output exists but a required check failed; the failing checks are listed.",
    "duplicate": "client_request_id was already used with different arguments.",
    "read_only": "This server was started read-only.",
    "proposal_open": "A change is waiting for the person's answer on Luigi's review page (details.page has the link); an agent cannot write over it.",
    "needs_decision": "Luigi has no grounds to choose; a person must answer the question named in details. Luigi asks them itself (the card's buttons in Claude Desktop, the form in Claude Code); details.page links Luigi's review page, where it waits too.",
    "loop_limit": "The edit run reached a limit (repair passes, time, spend, or the same repair twice); details say which.",
    "outside_feedback_scope": "The change touches objects the review notes do not point at.",
    "too_many_requests": "A person declined a request on this project moments ago, or too many requests are waiting; details say when to ask again.",
    "unsupported": "This build or machine does not offer that capability or operation.",
    "internal": "A bug in Luigi. Report the call id; nothing was changed unless the details say so.",
}

RETRYABLE = {"stale_revision", "approval_required", "job_not_finished", "preflight_blocked", "missing_file", "proposal_open", "needs_decision"}


class AgentError(Exception):
    """A tool failure with a code from CODES, a plain message, the fix, and machine-readable details."""

    def __init__(self, code: str, message: str, fix: str = "", details: dict | None = None):
        if code not in CODES:
            raise ValueError(f"unknown error code {code!r}")
        super().__init__(message)
        self.code, self.message, self.fix, self.details = code, message, fix, details or {}

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "fix": self.fix, "retryable": self.code in RETRYABLE, "details": self.details}


def throttled(e) -> AgentError:
    """An approvals.Throttled refusal as a tool error: do not re-ask in a loop."""
    return AgentError("too_many_requests", f"Luigi will not ask the person again yet: {e}.",
                      "Do not retry in a loop. Ask the person in the chat what they want instead; try again later only if they say so.",
                      {"retry_after_s": getattr(e, "retry_after_s", 60.0)})

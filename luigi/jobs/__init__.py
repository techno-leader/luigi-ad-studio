"""Durable jobs (B1 design section 5): a job id at once, staged status with previews, decisions waiting for input,
checkpoints that survive a killed worker, and paid calls that are never submitted twice.

    from luigi.jobs import Jobs, Worker
    jid = Jobs(store).submit("my_project", "render")       # returns at once
    Worker(store).run_once()                                  # or `luigi worker` in its own process
    Jobs(store).status(jid)                                   # stage, story, previews, decisions waiting
"""
from __future__ import annotations

from .store import STATES, JobError, Jobs
from .worker import Cancelled, Engine, OutcomeUnknown, WaitForInput, Worker

__all__ = ["STATES", "Cancelled", "Engine", "JobError", "Jobs", "OutcomeUnknown", "WaitForInput", "Worker"]

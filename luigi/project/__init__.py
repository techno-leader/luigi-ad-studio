"""The shared project (B1): one canonical project that the CLI, the review app, the assistant and agents all edit.

    from luigi.project import Store, Service
    svc = Service(Store("~/Claude code/luigi-workspace"))
    p = svc.open("my_project")
    svc.apply(p.id, p.revision, [{"op": "caption.set_text", "id": "cap_...", "text": "Soft skin"}], actor={"kind": "cli"})

Design: docs/B1_DESIGN.md. The project at a revision is one JSON document (schema.py); every accepted change batch writes
a new immutable revision with its SHA-256 (store.py); operations and their inverses are in ops.py; the change service
(apply, undo, conflicts, history) is service.py.
"""
from __future__ import annotations

from .ids import new_id
from .schema import SCHEMA, ProjectInvalid, doc_sha, new_document, validate
from .store import Store, StoreError
from .timebase import Rate

__all__ = ["SCHEMA", "ProjectInvalid", "Rate", "Store", "StoreError", "doc_sha", "new_document", "new_id", "validate"]


def __getattr__(name):  # the service imports ops, which imports schema: keep the package import light
    if name in ("Service", "Conflict", "OpError"):
        from . import service

        return getattr(service, name)
    raise AttributeError(name)

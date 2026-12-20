"""The lightweight review workspace (B5): a local page for watching a draft, pointing at a problem, comparing a
proposed change, accepting or undoing it, and handing the result to Premiere.

The page talks to `ReviewBackend` (backend.py). `LocalBackend` (local.py) implements it on the B1 library; B4's
service can replace it behind the same interface.
"""

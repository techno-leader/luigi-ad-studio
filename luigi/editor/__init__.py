"""The bounded editorial agent (B6): the structured brief, evidence-based material selection, the editorial blueprint and
its format rules, assembly into typed operations, the critic, the loop limits, feedback scoping and preferences.

Luigi ships no model provider (B4 Decision D5). The judgement comes from a driver: a connected agent calling the tools
in `luigi.editor.tools` over the B4 service API, or the rule-based built-in driver in `luigi.editor.auto`
(`luigi editor run`). Both use the same `Api`, the same approvals and the same proposal path as the review app.
Design: docs/B6_PLAN.md.
"""

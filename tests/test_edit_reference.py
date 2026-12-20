"""P6: the engine reference documents every registered capability and stays in step with the registry."""
from __future__ import annotations

from luigi.edit import licences as L
from luigi.edit import reference as R
from luigi.edit.registry import all_caps

REQUIRED = ("phase", "use", "example", "outputs", "metrics", "qc", "runtime", "cost", "limits")


def test_every_capability_has_notes_and_no_stale_notes():
    caps = set(all_caps())
    assert caps - set(R.NOTES) == set(), "registered but not documented in reference.NOTES"
    assert set(R.NOTES) - caps == set(), "documented in reference.NOTES but not registered"


def test_notes_are_complete_and_examples_validate():
    for name, cap in all_caps().items():
        n = R.NOTES[name]
        for k in REQUIRED:
            assert n.get(k), f"{name}: notes lack {k}"
        ex = n["example"]
        assert set(cap.inputs) <= set(ex["inputs"]) <= set(cap.inputs) | set(cap.optional), f"{name}: example inputs"
        for extra in [{}] + list(n.get("variants", [])):
            cap.validate({**ex["params"], **extra})  # raises on an unknown or bad param


def test_every_model_in_the_reference_is_registered_and_client_ok():
    for e in R.catalogue():
        for m in e["models"]:
            assert m["status"] != "missing", f"{e['name']}: {m['model']} not in licences.json"
            assert m["status"] in L.CLIENT_OK, f"{e['name']}: {m['model']} is {m['status']}"


def test_reference_doc_is_current():
    assert R.is_current(), "docs/ENGINE_REFERENCE.md is out of date: run `luigi edit reference`"


def test_reference_has_a_section_per_capability_with_version():
    doc = R.DOC.read_text(encoding="utf-8")
    for name, cap in all_caps().items():
        assert f"\n## {name}\n\nVersion {cap.version}," in doc
    assert "## How to call" in doc and "from luigi.edit import run" in doc

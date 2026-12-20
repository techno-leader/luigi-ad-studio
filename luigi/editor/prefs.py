"""B6.8 Preferences: what a person has explicitly accepted, kept with its scope and where it came from.

A preference is recorded only from something a person did: a change they accepted in the review app, a question they
answered, or a review note they wrote. It has a scope (this project, the brand, or the user: every project in the
workspace) and a kind: a `preference` is used again by the next brief interpretation; an `exception` is a one-off that
is kept for the record and never reused. A person can list and reset them (`luigi editor prefs`); nothing is inferred
silently.
"""
from __future__ import annotations

import json
import re
import time

from ..project.ids import new_id

SCOPES = ("project", "brand", "user")
KINDS = ("preference", "exception")
KEYS = {"caption_preset": "the caption style", "duration_s": "the cut's length as {min, max} seconds", "cta_text": "the end line",
        "music_gain_db": "the music level under the voice", "forbidden_words": "words never to put on screen", "note": "a remark kept for people; never applied",
        "sound_changes": "what you change on the sound plan (B6.5): layers on or off, levels"}


def _row(r) -> dict:
    d = dict(r)
    d["value"], d["source"] = json.loads(d["value"]), json.loads(d["source"])
    return d


def _said(text: str, value) -> bool:
    """Whether a person's own words carry the value: every word of it (or every number, for a length) is in the text."""
    low = re.sub(r"[^a-z0-9%]+", " ", str(text).lower())
    parts = [str(int(float(value[k]))) for k in ("min", "max")] if isinstance(value, dict) else [str(x) for x in value] if isinstance(value, list) else [str(value)]
    words = [w for part in parts for w in re.sub(r"[^a-z0-9%.\-]+", " ", part.lower()).split()]
    return bool(words) and all(w in low.split() for w in words)


def source_ok(store, pid: str, source: dict, key: str, value) -> str | None:
    """Why this source does not show that a person accepted this value for this key, or None when it does. The source
    must be something a person did, and it must carry the value: an answer they gave or confirmed on the page, to the
    question that key is about; a change they accepted, in which the value is visible; or a note they wrote that says it."""
    if not isinstance(source, dict) or len(source) != 1:
        return "source is one of {proposal}, {question} or {note}"
    (k, v), = source.items()
    if k == "question":
        r = store.q1("SELECT state, via, topic, answer FROM editor_questions WHERE id=? AND project=?", (v, pid))
        if r is None or r["state"] != "answered":
            return "that question has not been answered"
        if str(r["via"] or "").startswith("relayed:"):
            return "that answer was relayed by an agent and the person has not confirmed it yet"
        about = {"cta": "cta_text", "duration": "duration_s"}.get(r["topic"])
        if key == "note":
            return None
        if about != key:
            return f"that question is about {r['topic']}, not about {key}"
        m = re.match(r"\s*(\d+)\s*to\s*(\d+)", str(r["answer"]))
        same = (isinstance(value, dict) and m and (float(value.get("min", -1)), float(value.get("max", -1))) == (float(m.group(1)), float(m.group(2)))) \
            if key == "duration_s" else str(value) == str(r["answer"])
        return None if same else "the value is not the answer the person gave"
    if k == "proposal":
        r = store.q1("SELECT state, new_rev FROM review_proposals WHERE id=? AND project=?", (v, pid))
        if r is None or r["state"] not in ("accepted", "kept"):
            return "that change has not been accepted by a person"
        if key == "note":
            return None
        doc = store.revision(pid, r["new_rev"])["doc"]
        from ..project.schema import rate_of

        secs = float(rate_of(doc).seconds(doc["sequence"]["duration"]))
        seen = {"cta_text": any(t.get("role") == "cta" and t.get("text") == value for t in doc["titles"].values()),
                "caption_preset": (doc.get("brief") or {}).get("caption_preset", "") == value,
                "music_gain_db": doc["sound"].get("music") is not None and isinstance(value, int | float) and not isinstance(value, bool)
                and abs(float(doc["sound"]["music"].get("gain_db", 0)) - float(value)) < 0.05,
                # an accepted cut shows one length, not a range: the range recorded from it stays close to that length
                "duration_s": isinstance(value, dict) and {"min", "max"} <= set(value) and secs * 0.8 <= float(value["min"]) <= secs <= float(value["max"]) <= secs * 1.25,
                "forbidden_words": False}.get(key, False)
        return None if seen else f"the accepted change does not show that value for {key}"
    if k == "note":
        r = store.q1("SELECT text, actor FROM review_notes WHERE id=? AND project=?", (v, pid))
        if r is None:
            return "no such review note in this project"
        if key == "note" or _said(r["text"], value):
            return None
        return "the person's note does not say that"
    return "source is one of {proposal}, {question} or {note}"


def record(store, scope: str, scope_ref: str, key: str, value, kind: str, source: dict, by: str, state: str = "active") -> dict:
    """`state` is `active`, or `proposed`: a suggestion that is not in force until a person confirms it (an agent may not
    put a preference in force outside the one project it works in)."""
    if scope not in SCOPES or kind not in KINDS or key not in KEYS or state not in ("active", "proposed"):
        raise ValueError(f"scope is one of {', '.join(SCOPES)}; kind is one of {', '.join(KINDS)}; key is one of {', '.join(KEYS)}")
    pid, t = new_id("prf"), time.time()
    with store.tx() as db:
        if kind == "preference" and state == "active":   # the newest preference for a key replaces the one before it
            db.execute("UPDATE editor_preferences SET state='replaced', reset_at=?, reset_by=? WHERE scope=? AND scope_ref=? AND key=? AND kind='preference' AND state='active'",
                       (t, by, scope, scope_ref, key))
        db.execute("INSERT INTO editor_preferences VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL)",
                   (pid, scope, scope_ref, key, json.dumps(value), kind, json.dumps(source), by, state, t))
    return _row(store.q1("SELECT * FROM editor_preferences WHERE id=?", (pid,)))


def decide(store, pref_id: str, keep: bool, by: str) -> dict:
    """A person's answer to a suggested preference: put it in force, or discard it (the row stays on record)."""
    r = store.q1("SELECT * FROM editor_preferences WHERE id=? AND state='proposed'", (pref_id,))
    if r is None:
        raise ValueError(f"no suggested preference {pref_id}")
    t = time.time()
    with store.tx() as db:
        if keep:
            if r["kind"] == "preference":
                db.execute("UPDATE editor_preferences SET state='replaced', reset_at=?, reset_by=? WHERE scope=? AND scope_ref=? AND key=? AND kind='preference' AND state='active'",
                           (t, by, r["scope"], r["scope_ref"], r["key"]))
            db.execute("UPDATE editor_preferences SET state='active', recorded_by=recorded_by || ?, created=? WHERE id=?", (f" (confirmed by {by})", t, pref_id))
        else:
            db.execute("UPDATE editor_preferences SET state='discarded', reset_at=?, reset_by=? WHERE id=?", (t, by, pref_id))
    return _row(store.q1("SELECT * FROM editor_preferences WHERE id=?", (pref_id,)))


def suggested(store, project: dict, doc: dict) -> list[dict]:
    """Preferences an agent suggested from this project that wait for a person (they name the project in their source)."""
    return [r for r in (_row(x) for x in store.q("SELECT * FROM editor_preferences WHERE state='proposed' ORDER BY created")) if r["source"].get("project") == project["id"]]


def listing(store, project: dict | None = None, doc: dict | None = None, include_reset: bool = False) -> list[dict]:
    rows = [_row(r) for r in store.q("SELECT * FROM editor_preferences ORDER BY created")]
    if project is not None:
        brand = (doc or {}).get("brand") or ""
        rows = [r for r in rows if (r["scope"] == "user") or (r["scope"] == "brand" and brand and r["scope_ref"] == brand)
                or (r["scope"] == "project" and r["scope_ref"] == project["id"])]
    return [r for r in rows if include_reset or r["state"] == "active"]


def effective(store, project: dict, doc: dict) -> dict:
    """The values in force for a project: user, then brand, then project (the narrower scope wins). Exceptions and notes
    are never applied."""
    out: dict = {}
    rows = [r for r in listing(store, project, doc) if r["kind"] == "preference" and r["key"] != "note"]
    for scope in ("user", "brand", "project"):
        for r in rows:
            if r["scope"] == scope:
                out[r["key"]] = r["value"]
    return out


def reset(store, pref_id: str | None, by: str, scope: str | None = None, scope_ref: str | None = None) -> int:
    """Reset one preference, or every active one in a scope. Returns how many were reset; the rows are kept."""
    t = time.time()
    with store.tx() as db:
        if pref_id:
            return db.execute("UPDATE editor_preferences SET state='reset', reset_at=?, reset_by=? WHERE id=? AND state='active'", (t, by, pref_id)).rowcount
        return db.execute("UPDATE editor_preferences SET state='reset', reset_at=?, reset_by=? WHERE scope=? AND scope_ref=? AND state='active'",
                          (t, by, scope, scope_ref or "")).rowcount

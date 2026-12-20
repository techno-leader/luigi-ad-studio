"""`ReviewBackend` on the B1 library: luigi.project for versions and changes, luigi.jobs for renders.

Proposals before B4: B1 has apply and undo but no pending state, so a proposal is applied as the next revision,
marked open in `review_proposals`, and rendered. Accept clears the mark; reject undoes the batch (history keeps
it). While a proposal is open the head is the proposed revision; `project()["accepted"]` is the last agreed one.
B4's stored proposals and preview job replace this behind the same interface.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import quote

from .. import safety
from ..jobs import Jobs
from ..jobs.store import LIVE
from ..project import Conflict, OpError, Service
from ..project.ids import is_id, new_id
from ..project.ops import apply_one
from ..project.store import Store, StoreError, now
from . import readmodel as rm
from .backend import ReviewError

ACTOR = {"kind": "ui", "name": "review"}
MEDIA_EXT = {".mp4", ".jpg", ".jpeg", ".png", ".srt", ".txt"}
NOTE_STATES = ("open", "proposed", "done", "dismissed")
ANCHORS = ("shot", "range", "caption", "region")
STAGE_WORDS = {"materialise": "Read the project", "effects": "Apply effects", "deliver": "Cut, mix, set captions and encode",
               "checks": "Run the checks", "publish": "Publish the files", "plan": "Plan", "make": "Make"}
WHO = {"ui": "You", "human": "You", "cli": "Command line", "agent": "Agent", "assistant": "Assistant", "system": "Luigi"}


def tc(seconds: float) -> str:
    tenths = int(round(max(0.0, float(seconds)) * 10))
    return f"{tenths // 600}:{tenths // 10 % 60:02d}.{tenths % 10}"


_ID = re.compile(r"\s*\(?\b(?:itm|cap|ast|ttl|mot|con|sfx|evd|bat)_[0-9A-HJKMNP-TV-Z]{16}\b\)?")


_FRAMES = re.compile(r"\b(\d+):(\d\d)\.(\d\d)\b")
_FILE = re.compile(r"^import EDL\b.*$", re.IGNORECASE)


def plain(text: str, fps: float = 30.0) -> str:
    """A diff line for a reviewer: no internal ids, no arrows, no secrets, and times in tenths like everywhere else
    on the page (the project's own lines count frames after the point)."""
    t = _ID.sub("", safety.redact(text)).replace(" -> ", " to ").replace("  ", " ")
    t = _FRAMES.sub(lambda m: tc(int(m[1]) * 60 + int(m[2]) + int(m[3]) / fps), t)
    return _FILE.sub("Imported the edit", t.strip())


_RT = r"(\d+):(\d\d)\.(\d\d)"
_MOVE = re.compile(rf"^(.*?)(?: on the timeline)?: {_RT} to {_RT} to {_RT} to {_RT}$")
_SRC = re.compile(rf"^(Shot '.*?'): (.+?) {_RT} to {_RT} to \2 {_RT} to {_RT}$")


def _name(label: str) -> str:
    """A diff label with its quoted name in proper quote marks ("Shot 'hook'"). Only ever run on the label."""
    return re.sub(r"'(.*)'", lambda m: "\u201c" + m[1][:1].upper() + m[1][1:] + "\u201d", label).replace("Caption timing", "A caption").replace("Shot ", "Clip ", 1)


def plain_list(lines: list[str], fps: float = 30.0) -> list[str]:
    """A change as a reviewer would say it: what changed length first, then one line for everything that only
    moved along with it (a trim moves every later clip and caption; fifteen lines of that is noise). Lengths are
    compared in whole frames, before anything is rounded for display."""
    def fr(m, i):
        return round((int(m[i]) * 60 + int(m[i + 1])) * fps) + int(m[i + 2])      # the inverse of the project's own m:ss.ff, right at 29.97 too

    def show(f):
        return tc(f / fps)

    out, named, moved, shifts = [], set(), 0, set()
    pres = [_ID.sub("", safety.redact(x)).replace(" -> ", " to ").replace("  ", " ").strip() for x in lines]
    trimmed = set()                                        # labels whose timeline line shows a change of length
    for q in pres:
        mq = None if _SRC.match(q) else _MOVE.match(q)
        if mq and fr(mq, 5) - fr(mq, 2) != fr(mq, 11) - fr(mq, 8):
            trimmed.add(mq[1])
    for raw, pre in zip(lines, pres, strict=True):
        m = None if _SRC.match(pre) else _MOVE.match(pre)
        if m:
            a, b, c, d = fr(m, 2), fr(m, 5), fr(m, 8), fr(m, 11)
            if b - a == d - c:                             # same length: it only moved
                moved += 1
                shifts.add(round((c - a) / fps, 1))
                continue
            named.add(m[1])
            what = _name(m[1])
            if a == c:
                out.append(f"{what} now ends at {show(d)} (was {show(b)})")
            else:
                out.append(f"{what} now runs {show(c)} to {show(d)} (was {show(a)} to {show(b)})")
        elif pre.endswith(": changed tl"):                 # an item with no times in its line that moved along
            moved += 1
        elif (sm := _SRC.match(pre)) and sm[1] in trimmed and sm[1] != "Shot ''":
            continue                                       # the same trim, told again in source time
        elif pre.startswith("Project brief: "):
            old, new = _brief_sides(pre[len("Project brief: "):])
            if old is None:
                out.append("The project brief changed")
                continue
            if old.get("caption_preset") != new.get("caption_preset"):
                names = {s["id"]: s["name"] for s in caption_styles()}
                nm = lambda x: names.get(x, x) if x else "Standard"  # noqa: E731
                out.append(f'Caption style: "{nm(old.get("caption_preset"))}" to "{nm(new.get("caption_preset"))}"')
            if {k: v for k, v in old.items() if k != "caption_preset"} != {k: v for k, v in new.items() if k != "caption_preset"}:
                out.append("The project brief changed")
        else:
            t = plain(raw, fps)
            lm = re.match(r"^(\w+(?: \w+)?) '(.*?)'(?=:| |$)", t)          # only the label at the start of a line, never what people wrote
            out.append(f"{'Clip' if lm[1] == 'Shot' else lm[1]} \u201c{lm[2][:1].upper() + lm[2][1:]}\u201d{t[lm.end():]}" if lm else t)
    if moved:
        by = ""
        if len(shifts) == 1 and (x := next(iter(shifts))) != 0:
            by = f" {abs(x):.1f} s {'earlier' if x < 0 else 'later'}"
        many = moved != 1
        out.append(f"{moved} later clip{'s' if many else ''} and caption{'s' if many else ''} move{'' if many else 's'}{by}" if named
                   else f"{moved} item{'s' if many else ''} move{'' if many else 's'}{by}")
    return out


def _brief_sides(text: str) -> tuple[dict | None, dict | None]:
    """The two dictionaries in a "{...} to {...}" diff line, or (None, None) when they cannot be read."""
    for m in re.finditer(r"\} to \{", text):
        try:
            a, b = ast.literal_eval(text[: m.start() + 1]), ast.literal_eval(text[m.end() - 1:])
        except (ValueError, SyntaxError):
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            return a, b
    return None, None


def _batch_words(ops: list[dict]) -> str:
    """Several fixes sent as one, said in a line: "2 captions, 1 clip end and the caption style"."""
    caps = len({o.get("id") for o in ops if o.get("op") == "caption.set_text"})
    trims = len({o.get("id") for o in ops if o.get("op") == "item.trim"})
    parts = ([f"{caps} caption{'s' if caps != 1 else ''}"] if caps else []) + ([f"{trims} clip end{'s' if trims != 1 else ''}"] if trims else [])
    parts += (["the caption style"] if any(o.get("op") == "project.set" for o in ops) else []) + (["the music level"] if any(o.get("op") == "sound.set_music" for o in ops) else [])
    return "Changed " + (", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0] if parts else f"{len(ops)} things")


def caption_styles() -> list[dict]:
    """The engine's caption presets as the page's one-click list: id, name, family, what a sample tile needs, and
    `draw`: the numbers the engine itself sets that style with (font, size on a 1080-wide frame, colours, where it
    sits, how the spoken word shows), so the viewer can draw the captions live. `approx` names what the browser
    cannot draw the way the engine does for that style; an empty list means only the general differences apply."""
    from PIL import ImageFont

    from ..edit.text import captions as TC
    from ..edit.text.fonts import Library, Spec

    if "captions" not in TC.catalogue():
        return []
    lib, out = Library(), []

    def step(family: str, weight: int, italic: bool, line_height: float) -> float:
        """The distance between two lines, in ems, as the engine's typesetter sets it (luigi/edit/text/runs.py)."""
        try:
            asc, desc = ImageFont.truetype(lib.path(Spec(family, weight, italic))[0], 200).getmetrics()
            return round(max(line_height, (desc + 0.9 * asc) / 200), 4)
        except (OSError, ValueError):
            return line_height
    for c in TC.catalogue()["captions"]:
        cp = TC.PRESETS[c["id"]]["params"]
        st = TC.caption_style(cp, "Newsreader", lib)          # the serif the engine uses unless a brand names its own
        approx = []
        if cp["in"] != "cut" or cp["out"] != "cut":
            approx.append("how a caption comes in and goes out")
        if cp["two_tier"]:
            approx.append("the size of the small linking words")
        if cp["tablet"]:
            approx.append("the size of the tablet behind the words")
        if st["family"] == "Bebas Neue":                     # measured in round 8: the live letters are about 30% narrower than the engine's
            approx.append("the width of the letters")
        draw = {"family": st["family"], "weight": st["weight"], "italic": st["italic"], "case": cp["case"], "tracking": st["tracking"], "px": round(float(st["size"]), 2),
                "colour": cp["colour"], "stroke": float(cp["stroke"]), "stroke_colour": cp["stroke_colour"], "mode": cp["mode"], "hi": cp["hi"], "box_text": cp["box_text"],
                "y": float(cp["y"]), "y_of": "frame", "shadow": float(cp["shadow"]), "in": cp["in"], "out": cp["out"], "tablet": cp["tablet"], "two_tier": bool(cp["two_tier"]),
                "hook_single": float(cp["hook_single"]), "punctuation": cp["punctuation"], "line_height": float(cp["line_height"]), "width": float(cp["width"]),
                "max_lines": int(cp["max_lines"]), "pad": 16, "pop": 1.0,
                "lh": step(st["family"], st["weight"], st["italic"], float(cp["line_height"]))}
        out.append({"id": c["id"], "name": c["name"], "family": c["family"], "preview": c["preview"], "draw": draw, "approx": approx})
    return out


def caption_live() -> dict:
    """What the live captions need besides the styles: the look captions get when no style is picked (the type
    capability's own defaults, as the render job calls it), the bundled font files by family, and the linking words
    the two-tier style sets small."""
    from ..edit.caps import typeset as TY
    from ..edit.text import captions as TC
    from ..edit.text.fonts import BUNDLED
    from ..media.typekit import BUILTIN

    d = TY.Type.defaults
    fam = TY.family(d["font"])
    try:
        lh = round(TY.Face(d["font"], int(d["size"]), int(d["stroke"])).height * float(d["line_height"]) / float(d["size"]), 4)
    except (OSError, ValueError):
        lh = 1.3
    std = {"family": fam, "weight": int(BUILTIN.get(d["font"], BUILTIN["body"])[1] or 700), "italic": False, "case": "as_is", "tracking": 0, "px": float(d["size"]),
           "colour": d["colour"], "stroke": float(d["stroke"]), "stroke_colour": d["stroke_colour"], "mode": d["style"], "hi": d["highlight"], "box_text": d["box_text"],
           "y": float(d["y"]), "y_of": "safe", "shadow": float(d["shadow"]), "in": "rise", "out": "cut", "tablet": None, "two_tier": False, "hook_single": 0.0,
           "punctuation": "keep", "line_height": float(d["line_height"]), "width": 1.0, "max_lines": int(d["max_lines"]), "pad": int(d["pad"]), "pop": float(d["pop"]), "lh": lh}
    fonts = {name: {"upright": f"/font/{quote(b['upright'])}", "italic": f"/font/{quote(b['italic'])}" if b.get("italic") else None} for name, b in BUNDLED.items()}
    return {"standard": std, "fonts": fonts, "weak": sorted(TC.WEAK)}


def engine_pages(words: list[dict], preset: str, breaks: list[float], placement: str, duration: float) -> list[dict]:
    """The caption pages as the engine itself would set these words in this style: which words share a page, when
    each page is on, its size and its line breaks. This is the type step's own pagination (luigi/edit/caps/typeset.py,
    `execute`), run without drawing anything, so the live captions show the pages a render will show."""
    from ..edit.caps import typeset as TY
    from ..edit.text import captions as TC
    from ..edit.text.fonts import Library
    from ..edit.text.runs import Typesetter

    p = dict(TY.Type.defaults, breaks=sorted(breaks), case="as_is", punctuation="keep", max_words=12, placement=placement)   # as luigi/jobs/render.py calls it
    zw, zh = TY.zones()[placement]["size"]
    w, h = 1080, round(1080 * zh / zw)
    rect = TY.scaled_rect(placement, w, h)
    if preset:
        cp = TC.preset(preset, {})
        lib = Library()
        cst = TC.caption_style(cp, p["serif"], lib)
        pp = dict(p, size=max(8, int(round(cst["size"]))), min_size=max(8, int(round(cst["size"] * 0.92))), max_words=int(cp["max_words"]),
                  max_lines=int(cp["max_lines"]), case="auto" if cp["case"] == "auto" else "as_is", punctuation=cp["punctuation"])

        class _Face:
            def __init__(self, size):
                self.ts = Typesetter(lib, 1.0, base=dict(cst, size=size))
                self.stroke = 0

            def width(self, text):
                return self.ts.word(text, self.ts.base).w

        pages = TY.paginate(words, pp, lambda sz: _Face(sz), (rect[2] - rect[0] - 32) * float(cp["width"]))
        pages = TC.split_hook(pages, float(cp["hook_single"]))
    else:
        r = TY.Renderer(p, w, h, rect)
        pages = TY.paginate(words, p, lambda sz: r.face(sz), r.maxw())
    return [{"a": round(float(pg["start"]), 3), "b": round(min(float(pg["end"]), duration), 3), "px": float(pg["size"]), "lines": [list(ln) for ln in pg["lines"]],
             "words": [{"w": x["text"], "a": round(float(x["start"]), 3), "b": round(float(x["end"]), 3)} for x in pg["words"]]} for pg in pages]


def font_file(name: str) -> Path:
    """A bundled caption font (OFL, luigi/assets/fonts) by file name: the same file the engine sets captions with."""
    from ..edit.text.fonts import BUNDLED
    from ..media.typekit import builtin_dir

    allowed = {f for b in BUNDLED.values() for f in (b["upright"], b.get("italic")) if f}
    if name not in allowed:
        raise ReviewError("not_found", "No such file.", 404)
    p = builtin_dir() / name
    if not p.is_file():
        raise ReviewError("not_found", "No such file.", 404)
    return p


def safe_zones() -> dict:
    """Where the platforms draw their own interface over a 9:16 video (luigi/edit/safezones.json, with its sources)."""
    try:
        d = json.loads((Path(__file__).resolve().parent.parent / "edit" / "safezones.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"about": "", "placements": {}}
    return {"about": d.get("_about", ""), "placements": {k: v for k, v in d.get("placements", {}).items() if v.get("aspect") == "9:16"}}


def who(actor: dict | None) -> str:
    a = actor or {}
    name = (a.get("name") or "").strip()
    if a.get("kind") in ("agent", "assistant") and name:
        return name
    return WHO.get(a.get("kind"), "Someone")


class LocalBackend:
    def __init__(self, store: Store, ref: str, start_worker: bool = True):
        self.store, self.svc, self.jobs = store, Service(store), Jobs(store)
        try:
            p = store.project(ref)
        except (StoreError, KeyError, TypeError) as e:
            raise ReviewError("no_project", f"No project called {ref!r} in this workspace.", 404) from e
        self.pid, self.slug = p["id"], p["slug"]
        self.start_worker = start_worker
        self._worker: threading.Thread | None = None
        self._styles: list[dict] | None = None
        self._live_info: dict | None = None
        self._first_memo: str | None = None      # the caption style of the first revision
        self._label_memo: tuple | None = None    # (head and proposal states, labels, count)
        self._lock = threading.Lock()          # one change at a time
        self._wlock = threading.Lock()         # one worker thread
        self._flock = threading.Lock()         # guards the per-file locks below
        self._files: dict[str, threading.Lock] = {}
        self._ffmpeg = threading.Semaphore(4)  # thumbnails and waveforms never start more than four ffmpeg at once

    # ---------------- reading
    def _open(self, rev: int | None = None):
        try:
            return self.svc.open(self.pid, rev)
        except (StoreError, KeyError, TypeError) as e:
            raise ReviewError("no_version", f"There is no version {rev}.", 404) from e

    def _render_for(self, rev: int) -> dict | None:
        """The finished render of this exact content (matched by the revision's hash, so a rejected proposal's undo
        reuses the render of the version it returned to)."""
        row = self.store.q1("SELECT sha256 FROM revisions WHERE project=? AND rev=?", (self.pid, int(rev)))   # the hash only: not the whole document
        if row is None:
            raise StoreError(f"project {self.pid} has no revision {rev}")
        sha = row["sha256"]
        for r in self.store.q("SELECT id, outputs FROM jobs WHERE project=? AND kind='render' AND state='completed' AND input_sha=? "
                              "ORDER BY created DESC", (self.pid, sha)):
            out = json.loads(r["outputs"] or "{}")
            masters = out.get("masters") or {}
            pick = next((p for k, p in masters.items() if "h264" in k.lower() or str(p).endswith("_h264.mp4")), None)
            if pick and Path(pick).is_file():
                return {"job": r["id"], "name": Path(pick).name, "path": pick, "url": f"/media/{r['id']}/{quote(Path(pick).name)}", "outputs": out}
        return None

    def _open_proposal(self) -> dict | None:
        r = self.store.q1("SELECT * FROM review_proposals WHERE project=? AND state='open' ORDER BY created DESC", (self.pid,))
        return self._prop(r) if r else None

    @staticmethod
    def _prop(r) -> dict:
        d = dict(r)
        d["notes"], d["actor"] = json.loads(d["notes"]), json.loads(d["actor"])
        return d

    def project(self) -> dict:
        o = self._open()
        prop = self._open_proposal()
        labels, n = self._labels()
        return {"id": o.id, "slug": o.slug, "name": o.doc["name"], "head": o.head, "sha256": o.sha256, "version": n, "labels": labels,
                "accepted": prop["base_rev"] if prop else o.head, "proposal": prop["id"] if prop else None,
                "duration": rm.build(o.doc)["duration"], "rate": o.doc["sequence"]["rate"],
                "aspects": [d["aspect"] for d in o.doc.get("deliverables", [])]}

    def pulse(self) -> dict:
        """What the page polls: cheap, and it changes whenever anything the page shows has changed."""
        head = self.store.project(self.pid)["head"]
        rows = self.store.q("SELECT id, state FROM review_notes WHERE project=? UNION ALL SELECT id, state FROM review_proposals WHERE project=? ORDER BY 1",
                            (self.pid, self.pid))
        sig = hashlib.sha256(("|".join(f"{r[0]}{r[1]}" for r in rows)).encode()).hexdigest()[:12]
        ag = self.store.q1("SELECT (SELECT COUNT(*) FROM approvals WHERE project=? AND status='pending') n, (SELECT id FROM tool_calls WHERE project=? ORDER BY t DESC LIMIT 1) last",
                           (self.pid, self.pid))
        qn = self.store.q1("SELECT COUNT(*) n FROM editor_questions WHERE project=? AND (state='open' OR (state='answered' AND via LIKE 'relayed:%'))",
                           (self.pid,))["n"]            # B6: questions only a person answers, and relayed answers they have not confirmed
        qn += self.store.q1("SELECT COUNT(*) n FROM editor_preferences WHERE state='proposed' AND source LIKE ?", (f'%"project": "{self.pid}"%',))["n"]
        qn += self.store.q1("SELECT COUNT(*) n FROM editor_spend_requests WHERE project=? AND state='pending'", (self.pid,))["n"]
        pl = self.store.q1("SELECT (SELECT id || state || COALESCE(proposal, '') FROM editor_plans WHERE project=? ORDER BY created DESC, rowid DESC LIMIT 1) p, "
                           "(SELECT GROUP_CONCAT(id || state || COALESCE(pick, '')) FROM editor_looks WHERE project=?) l", (self.pid, self.pid))   # B6.5
        psig = hashlib.sha256(f"{pl['p']}|{pl['l']}".encode()).hexdigest()[:8]
        return {"job": self.job(), "head": head, "sig": f"{head}:{len(rows)}:{sig}:{ag['n']}:{(ag['last'] or '')[-6:]}:{qn}:{psig}", "asks": int(ag["n"] or 0) + int(qn or 0)}

    def timeline(self, rev: int | None = None) -> dict:
        o = self._open(rev)
        m = rm.build(o.doc)
        video = self._render_for(o.revision)
        if video:
            self._add_mix(m, video, o.doc)
        m.update(caption_preset_first=self._first_preset(), revision=o.revision, version=self._labels()[0].get(o.revision, o.revision), head=o.head, sha256=o.sha256, name=o.doc["name"],
                 video={k: video[k] for k in ("job", "name", "url")} if video else None, checks=self._checks(video["job"]) if video else [])
        if video:
            m["video"].update(self._live(video, o.doc, m))
        return m

    def _first_preset(self) -> str:
        """The caption style the cut came with: the style of the project's first revision, which never changes. The
        page offers its "Edit captions" switch only once a different style is chosen."""
        if self._first_memo is None:
            row = self.store.q1("SELECT MIN(rev) r FROM revisions WHERE project=?", (self.pid,))
            doc = self._open(row["r"]).doc if row and row["r"] is not None else {}
            self._first_memo = (doc.get("brief") or {}).get("caption_preset") or ""
        return self._first_memo

    def _live(self, video: dict, doc: dict, m: dict) -> dict:
        """The caption-free copy of this render, when it has one, and what the engine decided when it set the captions
        (each page's size and line breaks, and the safe area it kept them in), on a 1080-wide frame."""
        from ..edit.caps import typeset as TY

        clean = Path(video["path"]).with_name(video["name"].replace("_h264.mp4", "_nocaptions.mp4"))
        if clean.name == video["name"] or not clean.is_file():
            return {"clean": None}
        out = {"clean": f"/media/{video['job']}/{quote(clean.name)}", "safe": None, "canvas": [1080, 1920], "pages": {}}
        try:
            dl = next((d for d in doc.get("deliverables") or [] if d.get("aspect") == "9:16"), None) or (doc.get("deliverables") or [{}])[0]
            placement = dl.get("placement") or "all_916"
            zw, zh = TY.zones()[placement]["size"]
            ch = round(1080 * zh / zw)
            out["canvas"], out["safe"] = [1080, ch], list(TY.scaled_rect(placement, 1080, ch))
            lay = json.loads(clean.with_name(clean.name.replace("_nocaptions.mp4", "_caption_layout.json")).read_text(encoding="utf-8"))
            pages = list(lay.get("pages") or [])
            if len(pages) == len(m["lines"]):                    # one page per caption, in order: the engine kept the project's pages
                out["pages"] = {ln["id"]: {"px": float(pg["size"]), "lines": pg["lines"]}      # sizes are set for a 1080-wide frame
                                for ln, pg in zip(m["lines"], pages, strict=True)}
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            pass                                                 # the picture alone is enough: the page lays the words out itself
        return out

    def _mix_elements(self, video: dict) -> tuple[Path, list[dict]]:
        hp = Path(video["outputs"].get("handoff") or "")
        if not hp.is_file():
            return hp.parent, []
        try:
            return hp.parent, [e for e in json.loads(hp.read_text(encoding="utf-8")).get("elements") or [] if e.get("kind") in ("music", "sfx")]
        except (OSError, ValueError):
            return hp.parent, []

    def _add_mix(self, m: dict, video: dict, doc: dict | None = None) -> None:
        """Music and sound effects the mix added that the project document does not list: shown read-only, from the
        render's own manifest, so the timeline matches what is heard."""
        fps = m["fps"]
        by = {t["id"]: t for t in m["tracks"]}
        snd = (doc or {}).get("sound") or {}
        no_bed = bool(snd.get("design")) and not snd.get("music") and not ((snd.get("design") or {}).get("bed") or {}).get("placeholder")
        for e in self._mix_elements(video)[1]:
            if e["kind"] == "music" and no_bed:        # B6.5: a designed mix with no music has no bed; its music stem is silence, not a clip
                continue
            tr = by["music" if e["kind"] == "music" else "sfx"]
            if any(not c.get("mix") for c in tr["clips"]):
                continue
            name = str(e.get("name") or e["kind"])
            tr["clips"].append({"id": f"mix:{e['id']}", "kind": "audio" if e["kind"] == "music" else "sfx", "mix": True, "protected": False,
                                "a": round(e["tl"]["in"] / fps, 4), "b": round(e["tl"]["out"] / fps, 4),
                                "label": "Music, mixed and ducked" if e["kind"] == "music" else name.replace("sfx ", "").capitalize(),
                                "text": name.replace("sfx ", "").capitalize()})

    def _checks(self, jid: str) -> list[dict]:
        out = []
        for c in self.jobs.checks(jid):
            ev = c.get("evidence")
            detail = ev.get("detail") or ev.get("message") or "" if isinstance(ev, dict) else (ev if isinstance(ev, str) else "")
            out.append({"id": c["id"], "requirement": c["requirement"], "scope": c["scope"], "status": c["status"], "severity": c["severity"],
                        "detail": safety.redact(str(detail))[:240]})
        order = {"fail": 0, "needs_review": 1, "skipped": 2, "pass": 3}
        return sorted(out, key=lambda c: order.get(c["status"], 9))

    def _labels(self, hist: list[dict] | None = None) -> tuple[dict[int, int], int]:
        """The version numbers people see. A proposal is a revision underneath, but it only gets a number when it is
        accepted; a rejected proposal and the undo that removed it leave the number where it was."""
        state = {r["batch"]: r["state"] for r in self.store.q("SELECT batch, state FROM review_proposals WHERE project=?", (self.pid,))}
        key = (self.store.project(self.pid)["head"], tuple(sorted(state.items())))     # the numbers only move when the head or a proposal does
        memo = self._label_memo
        if memo is not None and memo[0] == key:
            return dict(memo[1]), memo[2]
        passed = hist is not None
        hist = hist if passed else self.svc.history(self.pid)
        labels, n = {1: 1}, 1
        for b in hist:
            st = state.get(b["id"])
            if st in ("open", "rejected", "superseded") or state.get(b.get("undo_of") or "") in ("rejected", "superseded"):
                labels[b["new_rev"]] = n
            else:
                n += 1
                labels[b["new_rev"]] = n
        again = {r["batch"]: r["state"] for r in self.store.q("SELECT batch, state FROM review_proposals WHERE project=?", (self.pid,))}
        if not passed and (self.store.project(self.pid)["head"], tuple(sorted(again.items()))) == key:      # nothing moved while this was read
            self._label_memo = (key, dict(labels), n)
        return labels, n

    def versions(self) -> list[dict]:
        hist = self.svc.history(self.pid)
        labels, _ = self._labels(hist)
        fps = float(rm.fps_of(self._open().doc))
        by_id = {b["id"]: b for b in hist}
        props = {p["batch"]: p for p in (self._prop(r) for r in self.store.q("SELECT * FROM review_proposals WHERE project=?", (self.pid,)))}
        undone = {b["undo_of"]: b for b in hist if b.get("undo_of")}
        head = self.store.project(self.pid)["head"]
        open_prop = self._open_proposal()
        out = []
        for b in hist:
            p = props.get(b["id"])
            undo_of = b.get("undo_of")
            if (p and p["state"] == "superseded") or (undo_of and props.get(undo_of, {}).get("state") == "superseded"):
                continue                               # folded into the change that replaced it: nothing a person needs to see
            if undo_of and props.get(undo_of, {}).get("state") == "rejected":
                continue                               # the undo half of a rejected proposal: shown on the rejected row
            kind = "proposed" if p and p["state"] == "open" else "rejected" if p and p["state"] == "rejected" else "undo" if undo_of else "version"
            diff = plain_list(b["diff"], fps)
            summary = self._summary(b, fps)
            same = None
            if kind == "undo" and undo_of in by_id:
                n_undone = labels.get(by_id[undo_of]["new_rev"])
                summary = f"Undid version {n_undone}" if n_undone else "Undid: " + self._summary(by_id[undo_of], fps)
                same = labels.get(by_id[undo_of]["base_rev"]) if by_id[undo_of]["new_rev"] == b["base_rev"] else None
            out.append({"rev": b["new_rev"], "label": labels.get(b["new_rev"]), "batch": b["id"], "kind": kind, "summary": summary, "same_as": same, "diff": diff[:12], "more": max(0, len(diff) - 12),
                        "who": who(b["actor"]), "applied_directly": str(b.get("reason") or "").startswith("Small fix applied directly:"),
                        "created": b["created"], "undone": b["id"] in undone, "current": b["new_rev"] == head and kind != "rejected",
                        "can_undo": kind == "version" and b["id"] not in undone and not open_prop and b["base_rev"] >= 1 and len(hist) > 1,
                        "has_video": self._render_for(b["new_rev"]) is not None, "proposal": p["id"] if p else None})
        if open_prop is not None:
            for v in out:
                v["current"] = v["rev"] == open_prop["base_rev"] and v["kind"] != "rejected"
            if open_prop["base_rev"] != 1 and not any(v["current"] for v in out):
                open_prop = None                       # its base is the undo of a rejected change: fall through to the rule below
        if open_prop is None and out and not any(v["current"] for v in out):
            # the head is the undo of a rejected proposal: the version it returned to is the current one
            for v in reversed(out):
                if v["kind"] in ("version", "undo") and not v["undone"]:
                    v["current"] = True
                    break
        return list(reversed(out))

    @staticmethod
    def _summary(b: dict, fps: float = 30.0) -> str:
        r = (b.get("reason") or "").strip()
        if r and not r.startswith("undo bat_"):
            return plain(r[:1].upper() + r[1:], fps)[:140]
        return plain(b["diff"][0], fps)[:140] if b["diff"] else "Change"

    # ---------------- notes
    def _label(self, anchor: dict, model: dict, doc: dict) -> str:
        k = anchor["kind"]
        clips = {c["id"]: c for t in model["tracks"] if t["id"] in ("video", "broll") for c in t["clips"]}
        if k == "shot":
            c = clips[anchor["item"]]
            name = "B-roll clip" if c.get("n", "").startswith("B") else "Video clip"
            return f"{name} · {tc(c['a'])} to {tc(c['b'])}"
        if k == "range":
            return f"{tc(anchor['a'])} to {tc(anchor['b'])}"
        if k == "caption":
            n = [ln["id"] for ln in model["lines"]].index(anchor["caption"]) + 1
            w = anchor.get("words")
            return f"Caption {n}" + (f" · {w[1] - w[0] + 1} word{'s' if w[1] > w[0] else ''}" if w else "")
        return f"Frame {tc(anchor['t'])} · region"

    def _clean_anchor(self, a: dict, doc: dict, model: dict) -> dict:
        if not isinstance(a, dict) or a.get("kind") not in ANCHORS:
            raise ReviewError("bad_anchor", "Pick a shot, a stretch of time, some words or a place on the frame first.")
        k, out = a["kind"], {"kind": a["kind"]}
        dur = model["duration"]
        try:
            if k == "shot":
                it = doc["items"].get(a.get("item"))
                if it is None or it.get("track") not in ("V1", "V2"):
                    raise ReviewError("gone", "That shot is no longer in this version.", 409)
                out.update(item=a["item"], target=a["item"])
            elif k == "range":
                x, y = sorted((float(a["a"]), float(a["b"])))
                x, y = max(0.0, x), min(dur, y)
                if y - x < 0.05:
                    raise ReviewError("bad_anchor", "That range is too short. Drag a little further along the ruler.")
                out.update(a=round(x, 3), b=round(y, 3))
                hit = [c["id"] for t in model["tracks"] if t["id"] == "video" for c in t["clips"] if c["a"] < y and c["b"] > x]
                out.update(items=hit, target=hit[0] if len(hit) == 1 else None)
            elif k == "caption":
                c = doc["captions"].get(a.get("caption"))
                if c is None:
                    raise ReviewError("gone", "That caption is no longer in this version.", 409)
                out.update(caption=a["caption"], target=a["caption"])
                w = a.get("words")
                if w is not None:
                    i, j = sorted((int(w[0]), int(w[1])))
                    if not (0 <= i <= j < max(1, len(c.get("words", [])))):
                        raise ReviewError("bad_anchor", "Those words are not in this caption.")
                    out["words"] = [i, j]
                    out["quote"] = " ".join(x["w"] for x in c["words"][i:j + 1])[:120]
            else:
                t = min(dur, max(0.0, float(a["t"])))
                box = [min(1.0, max(0.0, float(v))) for v in a["box"]]
                if len(box) != 4:
                    raise ReviewError("bad_anchor", "That target could not be read. Pick it again.")
                box[2], box[3] = min(box[2], 1 - box[0]), min(box[3], 1 - box[1])
                if box[2] < 0.02 or box[3] < 0.02:
                    raise ReviewError("bad_anchor", "Drag a slightly bigger box on the frame.")
                hit = next((c["id"] for tid in ("broll", "video") for tr in model["tracks"] if tr["id"] == tid for c in tr["clips"] if c["a"] <= t < c["b"]), None)
                out.update(t=round(t, 3), box=[round(v, 4) for v in box], target=hit)
        except ReviewError:
            raise
        except (KeyError, TypeError, ValueError, IndexError) as e:
            raise ReviewError("bad_anchor", "That target could not be read. Pick it again.") from e
        obj = rm.find(doc, out["target"]) if out.get("target") else None
        out["digest"] = rm.digest(obj) if obj is not None else None
        try:
            out["label"] = self._label(out, model, doc)
        except (KeyError, ValueError, IndexError, TypeError) as e:
            raise ReviewError("bad_anchor", "That target could not be read. Pick it again.") from e
        return out

    def add_note(self, anchor: dict, text: str, rev: int | None = None) -> dict:
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            raise ReviewError("empty", "Write what should change before adding the note.")
        if len(text) > 2000:
            raise ReviewError("too_long", "Keep a note under 2,000 characters.")
        o = self._open(rev)
        a = self._clean_anchor(anchor, o.doc, rm.build(o.doc))
        nid, t = new_id("nte"), now()
        with self.store.tx() as db:
            db.execute("INSERT INTO review_notes VALUES (?, ?, ?, ?, ?, ?, 'open', NULL, ?, ?)",
                       (nid, self.pid, o.revision, json.dumps(a), text, json.dumps(ACTOR), t, t))
        return next(n for n in self.notes() if n["id"] == nid)

    def notes(self) -> list[dict]:
        head = self._open()
        hist = self.svc.history(self.pid)
        undone = {b["undo_of"] for b in hist if b.get("undo_of")}
        props = {r["id"]: self._prop(r) for r in self.store.q("SELECT * FROM review_proposals WHERE project=?", (self.pid,))}
        labels, _ = self._labels(hist)
        out = []
        for r in self.store.q("SELECT * FROM review_notes WHERE project=? ORDER BY created", (self.pid,)):
            a = json.loads(r["anchor"])
            if a.get("label"):                      # notes written before shots lost their numbers
                a["label"] = re.sub(r"^Shot \d+", "Video clip", re.sub(r"^B-roll \d+", "B-roll clip", a["label"]))
            what = a.get("label", "Its target").split(" · ")[0]
            n = {"id": r["id"], "rev": r["rev"], "version": labels.get(r["rev"], r["rev"]), "anchor": a, "text": r["text"], "state": r["state"], "proposal": r["proposal"],
                 "who": who(json.loads(r["actor"])), "created": r["created"], "outdated": None}
            own = props.get(r["proposal"], {}).get("batch") if r["proposal"] else None
            tid = a.get("target")
            if r["state"] in ("open", "proposed") and tid:
                later = [b for b in hist if b["new_rev"] > r["rev"] and tid in b["affected"] and b["id"] != own
                         and b["id"] not in undone and not b.get("undo_of")]
                obj = rm.find(head.doc, tid)
                if obj is None:
                    n["outdated"] = f"{what} was removed in a later version. This note may no longer apply."
                elif later and rm.digest(obj) != a.get("digest"):
                    n["outdated"] = f"{what} changed in version {labels.get(later[-1]['new_rev'], later[-1]['new_rev'])}. This note may no longer apply."
            out.append(n)
        return out

    def set_note(self, note_id: str, state: str) -> dict:
        if state not in ("open", "done", "dismissed"):
            raise ReviewError("bad_state", "A note can be open, done or dismissed.")
        with self.store.tx() as db:
            cur = db.execute("UPDATE review_notes SET state=?, updated=? WHERE id=? AND project=? AND state != 'proposed'", (state, now(), note_id, self.pid))
            if cur.rowcount != 1:
                raise ReviewError("no_note", "That note is tied to an open change, or no longer exists.", 409)
        return next(n for n in self.notes() if n["id"] == note_id)

    def edit_note(self, note_id: str, text: str) -> dict:
        """Reword a note. Its target, its number and its state stay; a note tied to a waiting change is left alone."""
        text = text.strip() if isinstance(text, str) else ""
        if not text:
            raise ReviewError("empty", "A note needs some words. To remove it, dismiss it.")
        if len(text) > 2000:
            raise ReviewError("too_long", "Keep a note under 2,000 characters.")
        with self.store.tx() as db:
            cur = db.execute("UPDATE review_notes SET text=?, updated=? WHERE id=? AND project=? AND state != 'proposed'", (text, now(), note_id, self.pid))
            if cur.rowcount != 1:
                raise ReviewError("no_note", "That note is tied to an open change, or no longer exists.", 409)
        return next(n for n in self.notes() if n["id"] == note_id)

    # ---------------- changes
    def _ops_for(self, change: dict, doc: dict) -> tuple[list[dict], str]:
        if not isinstance(change, dict):
            raise ReviewError("bad_change", "That kind of change is not one the review page can make.")
        k = change.get("kind")
        fps = rm.fps_of(doc)
        if k == "caption":
            c = doc["captions"].get(change.get("id"))
            text = " ".join(str(change.get("text") or "").split())
            if c is None:
                raise ReviewError("gone", "That caption is no longer in this version.", 409)
            if not text:
                raise ReviewError("empty", "A caption needs at least one word.")
            if text == c["text"]:
                raise ReviewError("same", "That is what the caption already says.")
            bad = safety.lint_copy(text)
            if bad:
                raise ReviewError("copy", bad[0])
            return [{"op": "caption.set_text", "id": change["id"], "text": text}], f'Caption: "{c["text"]}" to "{text}"'
        if k == "trim":
            it = doc["items"].get(change.get("id"))
            if it is None:
                raise ReviewError("gone", "That shot is no longer in this version.", 409)
            secs = float(change["out"])
            if not 0 <= secs < 86400:
                raise ReviewError("bad_change", "That change could not be read.")
            out = int(round(secs * fps))
            if change.get("was") is not None:          # relative to the end the reader saw: earlier fixes in the same batch may have moved the clip
                out = it["tl"]["out"] + int(round((secs - float(change["was"])) * fps))
            if out - it["tl"]["in"] < int(round(0.2 * float(fps))):
                raise ReviewError("short", "A shot needs to stay at least 0.2 s long.")
            if out == it["tl"]["out"]:
                raise ReviewError("same", "The shot already ends there.")
            left = rm.room_frames(doc, it)
            if left is not None and out - it["tl"]["out"] > left:
                raise ReviewError("no_more", f"The clip this shot comes from ends {left / float(fps):.1f} s after this point. The shot cannot end later than that."
                                  if left >= float(fps) / 10 else "This shot already uses the last frame of its clip, so it cannot end later.")
            d = (out - it["tl"]["out"]) / float(fps)
            word = "earlier" if d < 0 else "later"
            return ([{"op": "item.trim", "id": change["id"], "tl": {"in": it["tl"]["in"], "out": out}, "ripple": True}],
                    f"Clip ends {abs(d):.1f} s {word}")
        if k == "music":
            m = (doc.get("sound") or {}).get("music")
            if not m:
                raise ReviewError("no_music", "This cut has no music to adjust.")
            g = max(-30.0, min(6.0, float(change["gain_db"])))
            if abs(g - float(m.get("gain_db") or 0)) < 0.05:
                raise ReviewError("same", "The music is already at that level.")
            return ([{"op": "sound.set_music", "asset": m["asset"], "start_sample": m.get("start_sample") or 0, "gain_db": round(g, 1)}],
                    f"Music level {g:+.1f} dB")
        if k == "style":
            pid = change.get("preset") or ""       # "" is the engine's own look ("Standard")
            cat = {c["id"]: c for c in caption_styles()}
            if pid and pid not in cat:
                raise ReviewError("bad_change", "That caption style is not one Luigi has.")
            brief = dict(doc.get("brief") or {})
            was = brief.get("caption_preset") or ""
            if was == pid:
                raise ReviewError("same", "The captions already use that style.")
            brief["caption_preset"] = pid          # Standard ("") is kept as a choice (B6.5): the novelty check never changes a chosen style
            name = lambda x: cat[x]["name"] if x in cat else "Standard" if not x else x  # noqa: E731
            return [{"op": "project.set", "brief": brief}], f'Caption style: "{name(was)}" to "{name(pid)}"'
        raise ReviewError("bad_change", "That kind of change is not one the review page can make.")

    def fix(self, changes, note_ids: list[str] | None = None, dry: bool = False) -> dict:
        """Direct fixes from the page: any number of them become ONE new revision with ONE preview render, and go
        through the same compare, accept path as any other change. If a change is already waiting, the new fixes are
        folded into it (the waiting revision is taken back and one revision with everything is put in its place), so
        there is never more than one thing to decide and never a render per edit. `dry` only checks."""
        if isinstance(changes, dict) or changes is None:
            changes = [changes]
        if not isinstance(changes, list) or not changes or len(changes) > 200:
            raise ReviewError("bad_change", "That change could not be read.")
        with self._lock:
            o, open_p = self._open(), self._open_proposal()
            work, ops, summaries = copy.deepcopy(o.doc), [], []
            try:
                for ch in changes:                 # each fix is worked out on the project as the fixes before it left it
                    step, summary = self._ops_for(ch, work)
                    for op in step:
                        apply_one(work, copy.deepcopy(op), ACTOR)
                    ops += step
                    summaries.append(summary)
            except ReviewError:
                raise
            except OpError as e:
                raise ReviewError("refused", "Luigi could not make that change: " + "; ".join(safety.redact(p) for p in e.problems)[:400]) from e
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as e:
                raise ReviewError("bad_change", "That change could not be read.") from e
            if dry:
                r = self.svc.preview(self.pid, ops, ACTOR)
                if not r.get("ok"):
                    raise ReviewError("refused", "Luigi could not make that change: " + "; ".join(safety.redact(p) for p in r.get("problems", []))[:400])
                return {"ok": True, "summaries": summaries}
            notes = [n for n in (note_ids or []) if is_id(n, "nte")]
            if open_p is None:
                prop = self._propose(o, ops, summaries[0] if len(summaries) == 1 else _batch_words(ops), notes, ACTOR)
                self._said("propose_change", prop["summary"], prop.get("job"))
                return prop
            # fold into the waiting change
            if o.head != open_p["new_rev"]:
                raise ReviewError("moved", "Something else changed the project after this change was proposed. Accept or reject the waiting change first, then send these.", 409)
            old = self.store.batch(open_p["batch"])
            all_ops = copy.deepcopy(old["ops"]) + ops
            t = now()
            try:
                with self.store.tx() as db:
                    back = self.svc.undo(self.pid, open_p["batch"], o.head, ACTOR, "Folded into a newer change")
                    db.execute("UPDATE review_proposals SET state='superseded', updated=? WHERE id=?", (t, open_p["id"]))
                    db.execute("UPDATE review_notes SET state='open', proposal=NULL, updated=? WHERE proposal=? AND state='proposed'", (t, open_p["id"]))
                    base = self._open(back["revision"])
                    prop = self._propose(base, all_ops, _batch_words(all_ops), sorted(set(open_p["notes"]) | set(notes)), ACTOR, base_rev=open_p["base_rev"])
            except Conflict as e:
                raise ReviewError("stale", "The project changed while you were looking at it. The page has been refreshed; try again.", 409) from e
            except OpError as e:
                raise ReviewError("refused", "Luigi could not make that change: " + "; ".join(safety.redact(p) for p in e.problems)[:400]) from e
            j = self.jobs.job(open_p["job"]) if open_p.get("job") else None
            if j and j["state"] in LIVE:
                self.jobs.cancel(open_p["job"], ACTOR)     # the preview of the older, smaller change is no longer wanted
            self._said("propose_change", prop["summary"], prop.get("job"))
            return prop

    def _propose(self, o, ops: list[dict], summary: str, note_ids: list[str], actor: dict, base_rev: int | None = None) -> dict:
        prid, t = new_id("prp"), now()
        try:
            with self.store.tx() as db:            # the new version and its "proposed" mark land together, or not at all
                r = self.svc.apply(self.pid, o.head, ops, actor, summary)
                db.execute("INSERT INTO review_proposals VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, NULL, ?, ?)",
                           (prid, self.pid, base_rev if base_rev is not None else o.head, r["revision"], r["batch"], summary, json.dumps(note_ids), json.dumps(actor), t, t))
                for n in note_ids:
                    db.execute("UPDATE review_notes SET state='proposed', proposal=?, updated=? WHERE id=? AND project=? AND state='open'", (prid, t, n, self.pid))
        except Conflict as e:
            raise ReviewError("stale", "The project changed while you were looking at it. The page has been refreshed; try again.", 409) from e
        except OpError as e:
            raise ReviewError("refused", "Luigi could not make that change: " + "; ".join(safety.redact(p) for p in e.problems)[:400]) from e
        self._start_preview(prid, r["revision"])
        return self.proposal()

    def _start_preview(self, prid: str, rev: int) -> None:
        if self._render_for(rev) is not None:
            return                                 # this exact content was rendered before
        try:
            jid = self.jobs.submit(self.pid, "render", rev=rev, options={"preview": True})
        except Exception:  # noqa: BLE001 (the proposal stands; the page offers to render it)
            return
        with self.store.tx() as db:
            db.execute("UPDATE review_proposals SET job=?, updated=? WHERE id=?", (jid, now(), prid))
        self._ensure_worker()

    def proposal(self) -> dict | None:
        p = self._open_proposal()
        if p is None:
            return None
        b = self.store.batch(p["batch"])
        base, new = self._open(p["base_rev"]), self._open(p["new_rev"])
        bm, nm = rm.build(base.doc), rm.build(new.doc)
        touched = set(b["affected"])
        kept = {t["id"]: sum(1 for c in t["clips"] if c["id"] not in touched) for t in nm["tracks"] if t["clips"]}
        bv, nv = self._render_for(p["base_rev"]), self._render_for(p["new_rev"])
        pick = lambda v: {k: v[k] for k in ("job", "name", "url")} if v else None  # noqa: E731
        labels, n = self._labels()
        fps = float(rm.fps_of(new.doc))
        j = self.jobs.job(p["job"]) if p.get("job") else None
        return {"id": p["id"], "base_rev": p["base_rev"], "new_rev": p["new_rev"], "base_version": labels.get(p["base_rev"], n), "next_version": n + 1,
                "batch": p["batch"], "summary": p["summary"], "who": who(p["actor"]), "preview": j["state"] if j else ("ready" if nv else "none"),
                "created": p["created"], "diff": plain_list(b["diff"], fps)[:20], "affected": b["affected"], "notes": p["notes"], "job": p["job"],
                "base": {"video": pick(bv), "duration": bm["duration"], "tracks": bm["tracks"]},
                "new": {"video": pick(nv), "duration": nm["duration"], "tracks": nm["tracks"]},
                "kept": kept, "same_length": abs(bm["duration"] - nm["duration"]) < 1e-6, "relayed_answers": self._relayed(), "agent_reading": self._agent_reading(p)}

    def _agent_reading(self, prop: dict) -> list[dict]:
        """What the agent's own reading of the brief added to the run this change came from (its `fields`): shown with the change."""
        from ..editor import tools

        r = self.store.q1("SELECT brief FROM editor_runs WHERE project=? AND proposal=? ORDER BY created DESC LIMIT 1", (self.pid, prop["id"]))
        return tools.agent_reading(json.loads(r["brief"]) if r and r["brief"] else None)

    def _relayed(self) -> list[dict]:
        """Answers an agent passed on from chat that the person has not confirmed here: a change built while one stands says so."""
        from ..editor import loop

        return [{"id": q["id"], "topic": q["topic"], "question": q["question"], "answer": q["answer"], "by": str(q["via"]).split(":", 1)[1], "t": q["answered"],
                 "needs_you": loop.needs_person(q["topic"])} for q in loop.questions(self.store, self.pid, "answered") if loop.relayed(q)]

    # ---------------- agents (B4): what they asked for, what they did, and the person's answer
    def agents(self) -> dict:
        """B4's activity snapshot, cut down to this project: requests waiting for an answer, approvals in force, and the
        newest things agents (and the person, from this page) did."""
        from ..agent import activity

        snap = activity.snapshot(self.store, self.slug, limit=60)
        mine = lambda a: a.get("project") == self.slug  # noqa: E731
        mine_words = {"answer_question_page": "answered a question", "reset_preference": "reset a preference", "confirm_answer": "confirmed a relayed answer",
                      "reopen_question": "took back a relayed answer", "set_spend_limit": "set the spend limit", "grant_spend": "granted more spend",
                      "refuse_spend": "refused more spend", "save_preference": "saved a suggested preference", "discard_preference": "discarded a suggested preference", "propose_change": "proposed a change", "accept_change": "accepted a change", "reject_change": "rejected a change", "undo_change": "undid a change"}
        calls = [{"id": c["id"], "t": c["t"], "who": c["client"], "what": mine_words.get(c["tool"], c["words"]), "detail": safety.redact(c["detail"] or "")[:300], "ok": c["ok"],
                  "why": c["error_words"], "count": c["count"], "cost_usd": c["cost_usd"]} for c in snap["calls"]]
        from ..editor import loop, prefs

        doc = self._open().doc
        qs = [{k: q[k] for k in ("id", "topic", "question", "options", "created")} | {"note": (q.get("context") or {}).get("note")}
              for q in loop.questions(self.store, self.pid, "open")]
        # answers an agent says the person gave in chat: shown until the person confirms or takes each one back
        relayed = [{"id": q["id"], "topic": q["topic"], "question": q["question"], "answer": q["answer"], "by": str(q["via"]).split(":", 1)[1], "answered": q["answered"]}
                   for q in loop.questions(self.store, self.pid, "answered") if loop.relayed(q)]
        suggested = [{"id": r["id"], "key": r["key"], "words": prefs.KEYS.get(r["key"], r["key"]), "value": r["value"], "scope": r["scope"], "kind": r["kind"],
                      "by": r["recorded_by"], "created": r["created"]} for r in prefs.suggested(self.store, {"id": self.pid}, doc)]
        pf = [{"id": r["id"], "key": r["key"], "words": prefs.KEYS.get(r["key"], r["key"]), "value": r["value"], "scope": r["scope"], "kind": r["kind"],
               "by": r["recorded_by"], "created": r["created"]} for r in prefs.listing(self.store, {"id": self.pid}, doc)]
        return {"routine": snap["routine"], "pending": [a for a in snap["pending"] if mine(a)],
                "active": [a for a in snap["approvals"] if mine(a) and a["status"] in ("granted", "used")][:5], "calls": calls,
                "questions": qs, "relayed": relayed, "preferences": pf, "suggested": suggested, "spend": self._spend()}

    def _spend(self) -> dict:
        """The project's spend limit for paid steps, what has been used, each paid step, and a request for more if one waits."""
        from ..editor import spend

        v = spend.view(self.store, self.pid)
        return {**v, "entries": [{"t": e["t"], "what": e["what"], "provider": e["provider"], "model": e["model"], "state": e["state"],
                                  "usd": e["usd"] if e["state"] == "settled" else None, "estimate_usd": e["estimate_usd"]} for e in spend.entries(self.store, self.pid)][-8:]}

    def decide_spend(self, body: dict) -> dict:
        """The person's answer to an agent's request for a higher spend limit, or their own new limit for this project."""
        from ..editor import spend

        b = body or {}
        try:
            if b.get("action") == "set":
                usd = float(b.get("limit_usd"))
                if not 0 <= usd <= 1000:
                    raise ValueError("limit")
                spend.set_limit(self.store, self.pid, usd, "human:review")
                self._said("set_spend_limit", f"Spend limit set to USD {usd:.2f}")
            else:
                mine = {r["id"] for r in spend.requests(self.store, self.pid)}
                if str(b.get("id")) not in mine or b.get("action") not in ("grant", "refuse"):
                    raise ReviewError("gone", "That request has already been answered.", 409)
                try:                                   # a grant names the amount the page showed; anything else is not what the person saw
                    r = spend.decide(self.store, str(b["id"]), b["action"] == "grant", "human:review", b.get("amount_usd"))
                except ValueError as e:
                    raise ReviewError("changed", "That request is not the one shown here any more. Look at it again before you answer.", 409) from e
                self._said("grant_spend" if b["action"] == "grant" else "refuse_spend", f"USD {r['amount_usd']:.2f} more: {r['reason']}")
        except ReviewError:
            raise
        except (TypeError, ValueError) as e:
            raise ReviewError("bad_answer", "That amount could not be read.") from e
        return {"ok": True}

    def answer_question(self, body: dict) -> dict:
        """The person's answer to an editorial question (B6): one of the offered options, recorded as given on this page."""
        from ..editor import loop

        qid, choice = str((body or {}).get("id") or ""), str((body or {}).get("choice") or "")
        q = next((x for x in loop.questions(self.store, self.pid, "open") if x["id"] == qid), None)
        if q is None:
            raise ReviewError("gone", "That question has already been answered.", 409)
        try:
            loop.answer(self.store, qid, choice, "human:review", "review-app")
        except ValueError as e:
            raise ReviewError("bad_answer", "Pick one of the offered answers.") from e
        self._said("answer_question_page", f"{q['question']} {choice}")
        self._settle_build()
        return {"ok": True}

    def _settle_build(self) -> None:
        """B6.5: a build of an approved plan that waited for this answer or approval goes on (planview.settle)."""
        from . import planview
        planview.settle(self)

    def decide_relayed(self, body: dict) -> dict:
        """The person's word on an answer an agent relayed from chat: confirm it (it becomes their answer, given here) or
        take it back (the question is open again)."""
        from ..editor import loop

        qid, action = str((body or {}).get("id") or ""), str((body or {}).get("action") or "")
        q = next((x for x in loop.questions(self.store, self.pid, "answered") if x["id"] == qid and loop.relayed(x)), None)
        if q is None or action not in ("confirm", "reopen"):
            raise ReviewError("gone", "That answer has already been confirmed or taken back.", 409)
        shown = (body or {}).get("answer")
        if shown is not None and str(shown) != q["answer"]:  # the page showed another answer: confirm only what was shown (PR 33 review)
            raise ReviewError("changed", "That answer changed since this page showed it. Look at it again before you confirm.", 409)
        if action == "confirm":
            try:
                loop.confirm(self.store, qid, "human:review", "review-app", answer=q["answer"] if shown is None else str(shown))
            except ValueError as e:
                raise ReviewError("changed", "That answer changed since this page showed it. Look at it again before you confirm.", 409) from e
        else:
            loop.reopen(self.store, qid)
        self._said("confirm_answer" if action == "confirm" else "reopen_question", f"{q['question']} {q['answer']}")
        self._settle_build()
        return {"ok": True}

    def decide_preference(self, body: dict) -> dict:
        """The person's word on a preference an agent suggested for more than this project: save it or discard it."""
        from ..editor import prefs

        pid, action = str((body or {}).get("id") or ""), str((body or {}).get("action") or "")
        mine = {r["id"] for r in prefs.suggested(self.store, {"id": self.pid}, self._open().doc)}
        if pid not in mine or action not in ("save", "discard"):
            raise ReviewError("gone", "That suggestion has already been answered.", 409)
        prefs.decide(self.store, pid, action == "save", "human:review")
        self._said("save_preference" if action == "save" else "discard_preference", "A suggested preference")
        return {"ok": True}

    def reset_preference(self, body: dict) -> dict:
        """Reset one saved preference (B6); the record of it stays."""
        from ..editor import prefs

        doc = self._open().doc
        mine = {r["id"] for r in prefs.listing(self.store, {"id": self.pid}, doc)}
        pid = str((body or {}).get("id") or "")
        if pid not in mine or not prefs.reset(self.store, pid, "human:review"):
            raise ReviewError("gone", "That preference is no longer in force.", 409)
        self._said("reset_preference", "Reset a saved preference")
        return {"ok": True}

    def decide_approval(self, body: dict, origin: dict) -> dict:
        """The person's answer to an agent's request, through the studio's own rule (luigi.web.server.Studio)."""
        from types import SimpleNamespace

        from ..agent import approvals
        from ..web.server import Studio

        a = approvals.get(self.store, str((body or {}).get("id") or ""))
        if a is None or a["project"] != self.pid:
            raise ReviewError("not_found", "That request is not one of this project's.", 404)
        try:
            out = Studio.decide_approval(SimpleNamespace(_store=lambda: self.store), body, origin)
        except (KeyError, ValueError) as e:
            raise ReviewError("bad_answer", safety.redact(e)[:300]) from e
        if (body or {}).get("action") == "approve":      # B6.5: an approved plan that was waiting only for this approval is built now
            from . import planview
            planview.kick_build(self)
        else:
            self._settle_build()                           # declined: the plan shows Build
        return out

    # ---------------- the plan step and the look work (B6.5): luigi/review/planview.py and lookview.py
    def plan(self) -> dict:
        from . import planview
        return planview.view(self)

    def plan_brief(self) -> dict | None:
        from . import planview
        return planview.brief(self)

    def decide_plan(self, body: dict, origin: dict | None = None) -> dict:
        from . import planview
        return planview.decide(self, body, origin)

    def build_plan(self, body: dict) -> dict:
        from . import planview
        return planview.build(self, body)

    def set_plan_settings(self, body: dict) -> dict:
        from . import planview
        return planview.set_settings(self, body)

    def remember_plan_change(self, body: dict) -> dict:
        from . import planview
        return planview.remember(self, body)

    def start_look(self, body: dict) -> dict:
        from . import lookview
        return lookview.start(self, body)

    def pick_look(self, body: dict) -> dict:
        from . import lookview
        return lookview.pick(self, body)

    def look_file(self, look_id: str, name: str) -> Path:
        from . import lookview
        return lookview.file(self, look_id, name)

    def _said(self, what: str, summary: str, job: str | None = None) -> None:
        """Put what the person did from this page into the same activity log agents write to, so one list tells the whole story."""
        try:
            from ..agent import activity

            activity.record_local(self.store, "person (review app)", what, summary, project=self.pid, job=job)
        except Exception as e:  # noqa: BLE001 (a missing log line never fails the action)
            print(f"luigi review: activity log: {safety.redact(e)[:200]}", file=sys.stderr)

    def styles(self) -> list[dict]:
        if self._styles is None:
            try:
                self._styles = caption_styles()
            except Exception:  # noqa: BLE001 (the review page works without the picker)
                self._styles = []
        return self._styles

    def zones(self) -> dict:
        return safe_zones()

    def caption_layout(self, preset: str | None, texts: dict | None = None, rev: int | None = None) -> dict:
        """The engine's pages for this version's captions in a style, with caption words that were changed on the page
        and not sent yet. Changed words have no times of their own: they share their caption's time by length."""
        from ..edit.text import captions as TC

        preset = preset or ""
        if not isinstance(preset, str) or (preset and preset not in TC.PRESETS):
            raise ReviewError("bad_style", "That caption style is not one Luigi has.")
        if texts is not None and (not isinstance(texts, dict) or len(texts) > 500 or any(not isinstance(v, str) or len(v) > 200 for v in texts.values())):
            raise ReviewError("bad_change", "Those caption words could not be read.")
        o = self._open(rev)
        m = rm.build(o.doc)
        words = []
        for ln in m["lines"]:
            new = " ".join(str((texts or {}).get(ln["id"]) or "").split())
            if (new and new != ln["text"]) or not ln["words"]:
                parts = (new or ln["text"]).split()
                total, at = sum(len(x) + 1 for x in parts) or 1, ln["a"]
                for x in parts:
                    d = (len(x) + 1) / total * (ln["b"] - ln["a"])
                    words.append({"word": x, "start": at, "end": at + d})
                    at += d
            else:
                words += [{"word": x["w"], "start": x["a"], "end": x["b"]} for x in ln["words"]]
        dl = next((d for d in o.doc.get("deliverables") or [] if d.get("aspect") == "9:16"), None) or (o.doc.get("deliverables") or [{}])[0]
        try:
            # a page never runs over a cut: the render breaks at every caption's start and at every shot on V1 (deliver does the same)
            cuts = [c["a"] for t in m["tracks"] if t["id"] == "video" for c in t["clips"] if c["a"] > 0]
            pages = engine_pages(words, preset, sorted({round(x, 4) for x in [ln["a"] for ln in m["lines"] if ln["a"] > 0] + cuts}), dl.get("placement") or "all_916", float(m["duration"]))
            for pg in pages:                                     # which caption a page belongs to: the one its first word is spoken in
                t = pg["words"][0]["a"] if pg["words"] else pg["a"]
                own = next((ln for ln in m["lines"] if ln["a"] - 1e-3 <= t < ln["b"]), None) or min(m["lines"], key=lambda ln: abs(ln["a"] - t), default=None)
                pg["cap"] = own["id"] if own else None
        except ReviewError:
            raise
        except Exception as e:  # noqa: BLE001 (the engine refuses some text, such as letters a font lacks: the page then lays the words out itself)
            raise ReviewError("no_layout", "Luigi could not set those words in that style.") from e
        return {"preset": preset, "revision": o.revision, "pages": pages}

    def live(self) -> dict:
        if self._live_info is None:
            try:
                self._live_info = caption_live()
            except Exception:  # noqa: BLE001 (the engine's text package is optional for the page: without it the rendered video plays)
                self._live_info = {}
        return self._live_info

    def compare(self, a_rev: int, b_rev: int) -> dict:
        """Any two versions side by side: both timelines, both videos when they exist, and what differs between them
        (worked out from the two timelines, so it holds for versions many changes apart)."""
        a, b = self._open(a_rev), self._open(b_rev)
        am, bm = rm.build(a.doc), rm.build(b.doc)
        labels, _ = self._labels()
        av, bv = self._render_for(a.revision), self._render_for(b.revision)
        pick = lambda v: {k: v[k] for k in ("job", "name", "url")} if v else None  # noqa: E731
        before = {c["id"]: (t["name"], c) for t in am["tracks"] for c in t["clips"]}
        after = {c["id"]: (t["name"], c) for t in bm["tracks"] for c in t["clips"]}
        diff, affected, moved = [], [], 0
        for cid, (tn, c) in after.items():
            o = before.get(cid)
            if o is None:
                diff.append(f"{tn}: added at {tc(c['a'])}")
                affected.append(cid)
                continue
            oc = o[1]
            if c.get("text") != oc.get("text") and c.get("kind") in ("caption", "title"):
                diff.append(f'{"Caption" if c["kind"] == "caption" else "Title"} at {tc(c["a"])}: "{oc.get("text", "")}" to "{c.get("text", "")}"')
                affected.append(cid)
            elif c.get("gain_db") != oc.get("gain_db"):
                diff.append(f"Music level {float(c.get('gain_db') or 0):+.1f} dB (was {float(oc.get('gain_db') or 0):+.1f} dB)")
                affected.append(cid)
            elif (c.get("asset"), c.get("frame")) != (oc.get("asset"), oc.get("frame")):
                diff.append(f"{tn} at {tc(c['a'])}: shows a different part of its source")
                affected.append(cid)
            elif abs((c["b"] - c["a"]) - (oc["b"] - oc["a"])) > 1e-4:
                diff.append(f"{tn} at {tc(oc['a'])}: now runs {tc(c['a'])} to {tc(c['b'])} (was {tc(oc['a'])} to {tc(oc['b'])})")
                affected.append(cid)
            elif abs(c["a"] - oc["a"]) > 1e-4:
                moved += 1
                affected.append(cid)
        for cid, (tn, c) in before.items():
            if cid not in after:
                diff.append(f"{tn} at {tc(c['a'])}: removed")
        if am.get("caption_preset") != bm.get("caption_preset"):
            names = {s["id"]: s["name"] for s in self.styles()}
            diff.append(f'Caption style: "{names.get(am.get("caption_preset"), "Standard")}" to "{names.get(bm.get("caption_preset"), "Standard")}"')
        if moved:
            diff.append(f"{moved} item{'s' if moved != 1 else ''} moved in time")
        kept = {t["id"]: sum(1 for c in t["clips"] if c["id"] not in set(affected)) for t in bm["tracks"] if t["clips"]}
        if not diff and a.sha256 != b.sha256:
            diff.append("Something differs that this list cannot name")
        return {"a_rev": a.revision, "b_rev": b.revision, "a_version": labels.get(a.revision, a.revision), "b_version": labels.get(b.revision, b.revision),
                "diff": diff[:40], "affected": affected, "kept": kept, "same_length": abs(am["duration"] - bm["duration"]) < 1e-6, "same": a.sha256 == b.sha256,
                "base": {"video": pick(av), "duration": am["duration"], "tracks": am["tracks"]},
                "new": {"video": pick(bv), "duration": bm["duration"], "tracks": bm["tracks"]}}

    def _get_prop(self, proposal_id: str) -> dict:
        p = self._open_proposal()
        if p is None or p["id"] != proposal_id:
            raise ReviewError("no_proposal", "That change has already been accepted or rejected.", 409)
        return p

    def accept(self, proposal_id: str) -> dict:
        with self._lock:
            p = self._get_prop(proposal_id)
            t = now()
            with self.store.tx() as db:
                db.execute("UPDATE review_proposals SET state='accepted', updated=? WHERE id=?", (t, p["id"]))
                db.execute("UPDATE review_notes SET state='done', updated=? WHERE proposal=?", (t, p["id"]))
            queued = self._render_if_needed(p["new_rev"])
            try:
                ver = self._labels()[1]
            except Exception:  # noqa: BLE001 (the decision is saved; the page falls back to its own number)
                ver = None
            try:                                       # B6.5: the brand's usage log, kept in the background (never a reason for an accept to fail)
                from ..editor import techniques

                techniques.log_use(self.store, self.store.revision(self.pid, p["new_rev"])["doc"], self.pid, p["new_rev"], "person (review app)")
            except Exception as e:  # noqa: BLE001
                print(f"luigi review: technique log: {safety.redact(e)[:200]}", file=sys.stderr)
            self._said("accept_change", f"accepted as version {ver}: {p['summary']}" if ver else f"accepted: {p['summary']}")
            return {"accepted": p["new_rev"], "version": ver, "batch": p["batch"], "summary": p["summary"], "render": queued}

    def reject(self, proposal_id: str) -> dict:
        """Undo the proposed change. If it was already undone elsewhere the proposal just closes. If later changes sit on
        top of it, it cannot be removed cleanly: the proposal closes as an ordinary version (never a stuck proposal)."""
        with self._lock:
            p = self._get_prop(proposal_id)
            head = self.store.project(self.pid)["head"]
            already = any(b.get("undo_of") == p["batch"] for b in self.svc.history(self.pid))
            state, rev = "rejected", head
            if not already:
                try:
                    rev = self.svc.undo(self.pid, p["batch"], head, ACTOR, f"Rejected: {p['summary']}")["revision"]
                except (Conflict, OpError):
                    state = "kept"
            t = now()
            with self.store.tx() as db:
                db.execute("UPDATE review_proposals SET state=?, updated=? WHERE id=?", (state, t, p["id"]))
                if state == "kept":            # the change stays, so the notes it answered are answered
                    db.execute("UPDATE review_notes SET state='done', updated=? WHERE proposal=? AND state='proposed'", (t, p["id"]))
                else:
                    db.execute("UPDATE review_notes SET state='open', proposal=NULL, updated=? WHERE proposal=? AND state='proposed'", (t, p["id"]))
            j = self.jobs.job(p["job"]) if p.get("job") else None
            if j and j["state"] in LIVE and state == "rejected":
                self.jobs.cancel(p["job"], ACTOR)
            if state == "kept":
                return {"kept": p["id"], "revision": head,
                        "message": "Other changes were made on top of this one, so it could not be removed. It is now an ordinary version; undo it from Versions."}
            self._said("reject_change", f"rejected: {p['summary']}")
            return {"rejected": p["id"], "revision": rev, "summary": p["summary"]}

    def undo(self, batch_id: str) -> dict:
        with self._lock:
            if self._open_proposal():
                raise ReviewError("proposal_open", "Accept or reject the change you are comparing before undoing another.", 409)
            head = self.store.project(self.pid)["head"]
            try:
                what = self._summary(self.store.batch(batch_id), float(rm.fps_of(self._open().doc)))
                r = self.svc.undo(self.pid, batch_id, head, ACTOR)
            except Conflict as e:
                raise ReviewError("blocked", "A later version changed the same things. Undo that one first.", 409) from e
            except (OpError, StoreError) as e:
                raise ReviewError("refused", "That version cannot be undone: " + safety.redact(e)[:300]) from e
            reopened = 0
            with self.store.tx() as db:            # a note that this change had answered is open again
                for row in db.execute("SELECT id FROM review_proposals WHERE project=? AND batch=? AND state IN ('accepted', 'kept')", (self.pid, batch_id)).fetchall():
                    reopened += db.execute("UPDATE review_notes SET state='open', updated=? WHERE proposal=? AND state='done'", (now(), row[0])).rowcount
            queued = self._render_if_needed(r["revision"])
            self._said("undo_change", f"undid: {what}")
            return {"revision": r["revision"], "batch": r["batch"], "summary": what, "reopened": reopened, "render": queued}

    # ---------------- jobs
    def _render_if_needed(self, rev: int) -> str:
        """After a decision that is already saved: queue the render, and if that fails say so without failing the
        decision (the page offers Render again). Returns "ready", "queued", "busy" or "failed"."""
        try:
            if self._render_for(rev) is not None:
                return "ready"
            if self._live_job():
                return "busy"
            self.jobs.submit(self.pid, "render", rev=rev, options={})
            self._ensure_worker()
            return "queued"
        except Exception:  # noqa: BLE001 (the decision stands whatever went wrong here)
            print(safety.redact("".join(traceback.format_exc()))[-4000:], file=sys.stderr)
            return "failed"

    def _ensure_worker(self) -> None:
        if not self.start_worker:
            return
        from ..jobs import Worker

        with self._wlock:
            if self._worker is not None and self._worker.is_alive():
                return
            root = self.store.root
            t = threading.Thread(target=lambda: Worker(Store(root), log=lambda *a, **k: None).run(idle_exit_s=30), daemon=True)
            t.start()
            self._worker = t

    def _live_job(self) -> dict | None:
        r = self.store.q1(f"SELECT id FROM jobs WHERE project=? AND state IN ({','.join('?' * len(LIVE))}) ORDER BY created DESC",  # noqa: S608
                          (self.pid, *LIVE))
        return self.jobs.job(r["id"]) if r else None

    def render(self, rev: int | None = None) -> dict:
        with self._lock:
            if self._live_job():
                raise ReviewError("busy", "A render is already running. Wait for it or stop it first.", 409)
            o = self._open(rev)
            jid = self.jobs.submit(self.pid, "render", rev=o.revision, options={})
            self._ensure_worker()
            return {"job": jid, "revision": o.revision}

    def job(self) -> dict | None:
        r = self.store.q1("SELECT id FROM jobs WHERE project=? ORDER BY created DESC", (self.pid,))
        if r is None:
            return None
        st = self.jobs.status(r["id"])
        j = self.jobs.job(r["id"])
        if st["state"] in LIVE and st["state"] != "waiting_for_input":    # a paused job is woken by the worker; only one waiting on a person needs none
            self._ensure_worker()
        prop = self._open_proposal()
        ver = self._labels()[0].get(st["revision"], st["revision"])
        spend = self.jobs.spend(r["id"])
        usd = sum(float(s["usd"] or 0) for s in spend if s["state"] in ("settled", "submitted"))
        blocker = st["blocker"]
        decisions = [{"id": d["id"], "question": d["question"], "options": d["options"] if isinstance(d["options"], list) else json.loads(d["options"] or "[]"),
                      "default": d.get("default_choice"), "blocking": bool(d.get("blocking"))} for d in st["decisions_waiting"]]
        err = None
        if st["state"] in ("failed", "outcome_unknown"):
            last = next((e["message"] for e in reversed(self.jobs.events(r["id"], "state"))), "")
            err = safety.redact(st["error"] or last or "The job stopped.")[:400]
        return {"id": r["id"], "state": st["state"], "revision": st["revision"], "live": st["state"] in LIVE,
                "what": "Preview of your change" if prop and prop["job"] == r["id"] else f"Render of version {ver}",
                "version": ver, "proposal": bool(prop and prop["job"] == r["id"]),
                "done": st["done_stages"], "total": st["stages"], "story": safety.redact(st["story"] or ""),
                "stages": [{"name": STAGE_WORDS.get(s["name"], s["name"].replace("_", " ").capitalize()), "status": s["status"]} for s in st["stage_list"]],
                "elapsed_s": st["elapsed_s"], "estimate_s": st["estimate_s"], "error": err, "ready": st["ready"],
                "blocker": {"kind": blocker.get("kind"), "message": safety.redact(blocker.get("message", "")), "clears": safety.redact(blocker.get("clears", ""))} if blocker else None,
                "decisions": decisions, "fallbacks": [safety.redact(f) for f in st["fallbacks"]][-3:], "left_device": st["left_device"]["summary"],
                "usd": round(usd, 2), "budget_usd": j["options"].get("budget_usd"), "updated": j["updated"]}

    def _own_job(self, job_id: str) -> dict:
        try:
            j = self.jobs.job(job_id)
        except Exception as e:  # noqa: BLE001 (JobError or a malformed id: the same answer)
            raise ReviewError("no_job", "That job does not exist.", 404) from e
        if j["project"] != self.pid:
            raise ReviewError("no_job", "That job does not exist.", 404)
        return j

    def job_cancel(self, job_id: str) -> dict:
        self._own_job(job_id)
        self.jobs.cancel(job_id, ACTOR)
        return {"job": job_id, "state": self.jobs.job(job_id)["state"]}

    def job_answer(self, job_id: str, decision: str, choice: str) -> dict:
        self._own_job(job_id)
        try:
            self.jobs.answer(job_id, decision, choice, ACTOR)
        except Exception as e:  # noqa: BLE001
            raise ReviewError("bad_answer", "That answer was not one of the choices.") from e
        self._ensure_worker()
        self._settle_build()
        return {"job": job_id, "state": self.jobs.job(job_id)["state"]}

    # ---------------- files
    def media(self, job_id: str, name: str) -> Path:
        j = self._own_job(job_id)
        out = j["outputs"] or {}
        roots = [Path(self.jobs.job_dir(job_id))] + ([Path(out["render_dir"])] if out.get("render_dir") else [])
        if "/" in name or "\\" in name or Path(name).suffix.lower() not in MEDIA_EXT:
            raise ReviewError("not_found", "No such file.", 404)
        for root in roots:
            p = safety.safe_join(root, name)
            if p.is_file():
                return p
        raise ReviewError("not_found", "No such file.", 404)

    def _file_lock(self, key: str) -> threading.Lock:
        with self._flock:
            return self._files.setdefault(key, threading.Lock())

    def _cache(self, kind: str) -> Path:
        d = self.store.project_dir(self.slug) / "derived" / "review" / kind
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _asset_file(self, doc: dict, aid: str) -> tuple[Path, dict]:
        a = doc.get("assets", {}).get(aid)
        loc = self.store.asset_location(self.pid, aid) if a else None
        if not a or not loc or not Path(loc).is_file():
            raise ReviewError("not_found", "That source file is not on this Mac.", 404)
        return Path(loc), a

    def thumb(self, asset_id: str, frame: int) -> Path:
        from fractions import Fraction

        from ..media import ffmpeg

        if not is_id(asset_id, "ast") or not 0 <= int(frame) < 10_000_000:
            raise ReviewError("not_found", "No such picture.", 404)
        dst = self._cache("thumbs") / f"{asset_id}_{int(frame)}.jpg"
        with self._file_lock(dst.name):            # two requests for one picture: the second waits, then reads the whole file
            if not dst.is_file():
                src, a = self._asset_file(self._open().doc, asset_id)
                tmp = dst.with_name(dst.stem + ".part.jpg")
                with self._ffmpeg:
                    if a.get("kind") == "image":
                        ffmpeg.run(["-y", "-loglevel", "error", "-i", safety.media_arg(src), "-vf", "scale=-2:192", "-frames:v", "1", safety.media_arg(tmp)])
                    else:
                        t = float(Fraction(int(frame)) / Fraction(a.get("rate") or "30/1"))
                        ffmpeg.frame_at(src, t, tmp, width=108)
                os.replace(tmp, dst)
        return dst

    def peaks(self, item_id: str, rev: int | None = None, n: int | None = None) -> list[float]:
        from fractions import Fraction

        import numpy as np

        from ..media import ffmpeg

        o = self._open(rev)
        if item_id.startswith("mix:"):
            video = self._render_for(o.revision)
            pkg, els = self._mix_elements(video) if video else (Path(), [])
            el = next((e for e in els if f"mix:{e['id']}" == item_id), None)
            if el is None:
                raise ReviewError("not_found", "No such sound.", 404)
            src = safety.safe_join(pkg, *str(el["src"]["file"]).split("/"))
            if not src.is_file():
                raise ReviewError("not_found", "No such sound.", 404)
            f = self._cache("peaks") / f"{video['job']}_{safety.slugify(el['id'])}.json"
            t0, d = 0.0, float(Fraction(el["tl"]["out"] - el["tl"]["in"]) / rm.fps_of(o.doc))
        elif item_id == "music":
            m = (o.doc.get("sound") or {}).get("music")
            if not m:
                raise ReviewError("not_found", "No such sound.", 404)
            src, a = self._asset_file(o.doc, m["asset"])
            ar = int(o.doc["sequence"].get("audio_rate", 48000))
            t0 = max(0.0, (m.get("start_sample") or 0) / ar)
            d = rm.build(o.doc)["duration"]
            f = self._cache("peaks") / f"music_{m['asset']}_{int(t0 * 1000)}_{int(d * 1000)}.json"
        else:
            it = o.doc["items"].get(item_id) if is_id(item_id, "itm") else None
            if it is None:
                raise ReviewError("not_found", "No such shot.", 404)
            f = self._cache("peaks") / f"{item_id}_{it['src']['in']}_{it['src']['out']}.json"
            src, a = self._asset_file(o.doc, it["asset"])
            ar = Fraction(a.get("rate") or "30/1")
            t0, d = float(Fraction(it["src"]["in"]) / ar), float(Fraction(it["src"]["out"] - it["src"]["in"]) / ar)
        want = int(max(8, min(2400, n if n else d * 30)))
        want = next(x for x in (60, 120, 240, 480, 960, 2400) if x >= want)      # a few fixed sizes, so zooming reuses the cache
        f = f.with_name(f"{f.stem}_{want}.json")
        with self._file_lock(f.name):
            if f.is_file():
                return json.loads(f.read_text())
            miss = f.with_name(f.stem.rsplit("_", 1)[0] + ".miss")     # per source, whatever size was asked for
            if miss.is_file() and time.time() - miss.stat().st_mtime < 600:
                return [0.0] * want
            with self._ffmpeg:
                p = subprocess.run([ffmpeg.exe(), "-loglevel", "error", "-ss", f"{t0:.3f}", "-t", f"{d:.3f}", "-i", safety.media_arg(src), "-vn", "-ac", "1",  # noqa: S603
                                    "-ar", "4000", "-f", "s16le", "-"], capture_output=True, timeout=120, check=False)
            x = np.frombuffer(p.stdout[: len(p.stdout) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
            n = want
            if p.returncode != 0 and x.size < n:
                miss.write_text("")                   # no sound in it, or ffmpeg could not read it: flat, and not tried again for ten minutes
                return [0.0] * n
            if x.size < n:
                peaks = [0.0] * n
            else:
                x = np.abs(x[: (x.size // n) * n]).reshape(n, -1).max(axis=1)
                peaks = [round(float(v), 3) for v in x]
            tmp = f.with_suffix(".part")
            tmp.write_text(json.dumps(peaks))
            os.replace(tmp, f)
            return peaks

    # ---------------- hand-off
    def _package(self, rev: int | None) -> tuple[dict, Path, dict]:
        o = self._open(rev)
        v = self._render_for(o.revision)
        if v is None:
            raise ReviewError("no_render", "This version has not been rendered yet, so there is nothing to hand over.", 409)
        hp = Path(v["outputs"].get("handoff") or "")
        if not hp.is_file():
            raise ReviewError("no_package", "The render has no Premiere package.", 409)
        return v, hp.parent, json.loads(hp.read_text(encoding="utf-8"))

    def handoff(self, rev: int | None = None) -> dict:
        o = self._open(rev)
        v, pkg, doc = self._package(rev)
        groups: dict[str, dict[str, list[str]]] = {"native": {}, "rendered": {}, "missing": {}, "relink": {}}
        for el in doc.get("elements") or []:
            lvl = el.get("level") if el.get("level") in groups else "rendered"
            groups[lvl].setdefault(str(el.get("kind") or "element"), []).append(str(el.get("name") or el.get("id") or "")[:60])
        levels = {lvl: [{"kind": k, "count": len(v), "names": v[:4]} for k, v in sorted(kinds.items())] for lvl, kinds in groups.items()}
        caps = doc.get("captions") or {}
        checks = self._checks(v["job"])
        size = Path(v["path"]).stat().st_size
        probe = {}
        try:
            from ..media import ffmpeg
            pr = ffmpeg.probe(v["path"])
            probe = {"width": pr.get("width"), "height": pr.get("height"), "duration": pr.get("duration")}
        except Exception:  # noqa: BLE001, S110 (the size line is optional)
            pass
        return {"revision": o.revision, "accepted": self._open_proposal() is None, "video": {**{k: v[k] for k in ("job", "name", "url")}, "bytes": size, **probe},
                "package": {"folder": str(pkg), "files": len(doc.get("files") or []), "captions": caps.get("form") or "", "levels": doc.get("levels") or {}},
                "elements": levels, "limitations": [safety.redact(x) for x in (doc.get("limitations") or [])][:8],
                "checks": {"pass": sum(1 for c in checks if c["status"] == "pass"), "review": [c for c in checks if c["status"] in ("needs_review", "fail")],
                           "skipped": sum(1 for c in checks if c["status"] == "skipped"), "all": checks},
                "premiere": self._bridge_ready()}

    @staticmethod
    def _bridge_ready() -> bool:
        try:
            from ..export.adobe import bridge
            return bool(bridge.available(timeout=1))
        except Exception:  # noqa: BLE001 (no bridge, no Premiere, no token: all mean "not available")
            return False

    def open_in_premiere(self, rev: int | None = None) -> dict:
        _, pkg, _ = self._package(rev)
        if not self._bridge_ready():
            raise ReviewError("no_bridge", "Premiere or the Luigi bridge is not running. Use Show in Finder and follow IMPORT.md in the package.", 409)
        from ..export.adobe import premiere
        try:
            r = premiere.open_package(pkg, premiere.fresh_project(pkg.parent, f"{self.slug}_review"), aspects=["9:16"])
        except Exception as e:  # noqa: BLE001 (Premiere refused; say why, never click a dialog)
            raise ReviewError("premiere", "Premiere did not open the package: " + safety.redact(e)[:300], 502) from e
        return {"opened": True, "sequences": r.get("sequences"), "steps": r.get("steps")}

    def reveal(self, what: str, rev: int | None = None) -> dict:
        v, pkg, _ = self._package(rev)
        target = Path(v["path"]) if what == "video" else pkg
        cmd = ["open", "-R", str(target)] if sys.platform == "darwin" else ["explorer", "/select,", str(target)] if sys.platform == "win32" else ["xdg-open", str(target.parent)]
        if not target.exists():
            raise ReviewError("not_found", "That file is no longer on this Mac. Render the version again.", 404)
        r = subprocess.run(cmd, check=False, timeout=15)  # noqa: S603 (a fixed command on a path Luigi made)
        if r.returncode != 0 and sys.platform != "win32":      # explorer returns 1 even when it worked
            raise ReviewError("reveal", "The folder could not be opened.", 500)
        return {"revealed": target.name}

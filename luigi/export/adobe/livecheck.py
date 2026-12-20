"""B7.4's proof in a live Premiere: the keyed music arrives, plays like the reference, and moves when it is changed.

`keyed_music(pkg, work)` does, in order, and stops at the first thing that does not hold:

1. the probe's own start check (`probe.Probe.precheck`): the folder is Luigi's, Premiere reports its version, and
   Premiere has NO project open, read fail-closed. Nothing is saved for anyone;
2. a new, timestamped project in `work`; its path, as Premiere reports it, must be the one asked for. From here every
   script carries the probe's guard: it runs only while that project is the active one, checked in the same
   evaluation. If the active project changes, nothing more is sent;
3. the package's XML for one aspect is imported. No caption track is made and no proxy is attached (neither is needed
   here, and making a caption track is not a proven operation);
4. the music clip's Volume keys are read back and held against the XML: the same count, each value within
   `probe.DB_TOL` dB, each key at its frame of the file. This is the proof the keys arrived;
5. export, then `compare` against the reference master;
6. every key is multiplied by a 6 dB cut (`jsx.scale_level_keys`), read back, exported again, and the loudness must
   move by what the package's own stems say;
7. the project is saved (guarded) and LEFT OPEN: Luigi closes it only through a guarded close, later.

`motion(pkg, work)` is B7.3's proof, with the same start, guards and ending: the package's native moves, speed
changes and transitions are read back against its XML (`natives_arrived`), then the untouched export is compared with
the reference master. Both write the same run record, so `luigi premiere keyed-close` closes either's project.

It never quits Premiere, never answers a dialog, and never touches a project it did not make. A timeout is raised to
the caller with nothing more sent. Exports are timestamped, so a second run writes new files.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
from pathlib import Path

from .. import fcp7 as X
from .. import handoff as HO
from . import bridge as B
from . import compare as C
from . import jsx as J
from . import premiere as P
from . import probe as PR
from . import prproj as PJ

CUT_DB = -6.0


class Failed(RuntimeError):
    """A step did not hold. The message says which; `.report` has what was found so far."""

    def __init__(self, msg: str, report: dict):
        super().__init__(msg)
        self.report = report


def keys_arrived(xml_clip: dict, seen: dict, fps: float) -> dict:
    """The music clip's level keys as Premiere holds them (`seen`: an audio entry of probe.SEQ_DETAIL) against the
    XML's clip (`fcp7.read`): count, value in dB, and the frame of the file each key sits on."""
    want = xml_clip.get("level_keys") or []
    lv = seen.get("level") or {}
    ticks, vals = lv.get("keys") or [], lv.get("values") or []
    tick = J.TICKS / fps
    out = {"wanted": len(want), "found": len(ticks), "varying": lv.get("varying"), "error": lv.get("error"), "worst_db": None, "worst_frames": None}
    if lv.get("error") or not lv.get("varying") or len(want) < 2 or len(ticks) != len(want) or len(vals) != len(want):
        return {**out, "ok": False, "detail": f"the XML has {len(want)} keys; Premiere holds {len(ticks)} (time-varying: {lv.get('varying')})"}
    if seen.get("inPoint") is None or abs(seen["inPoint"] / tick - xml_clip["in"]) > 0.5:
        at = f"frame {seen['inPoint'] / tick:.2f}" if isinstance(seen.get("inPoint"), (int, float)) else "not reported"
        return {**out, "ok": False, "detail": f"the clip's in point is {at}; the XML says frame {xml_clip['in']}"}
    worst_db, worst_f, silent = 0.0, 0.0, J.gain_from_db(-90.0)
    for (when, gain), t, v in zip(want, ticks, vals, strict=True):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return {**out, "ok": False, "detail": f"a key's value read back is not a number: {v!r}"}
        worst_f = max(worst_f, abs(t / tick - when))
        got_gain = v / J.level_from_db(0.0)
        if gain <= silent or got_gain <= silent:  # silence has no dB: both must be silent
            if max(gain, got_gain) > 10 * silent:
                worst_db = float("inf")
            continue
        worst_db = max(worst_db, abs(J.db_from_level(v) - J.db_from_gain(gain)))
    ok = worst_db <= PR.DB_TOL and worst_f <= 0.5
    return {**out, "ok": ok, "worst_db": round(worst_db, 3) if worst_db != float("inf") else None, "worst_frames": round(worst_f, 3),
            "detail": f"{len(want)} keys; furthest value {worst_db:.2f} dB from the XML (limit {PR.DB_TOL}); furthest key {worst_f:.2f} frames from its frame of the file"}


def keyed_music(pkg: str | os.PathLike, work: str | os.PathLike, *, aspect: str = "9:16", timeout: float = 90, export_timeout: float = 1800,
                send=None, limits_path: str | os.PathLike | None = None, report: dict | None = None) -> dict:
    """See the module's note. Returns the report; raises probe.Refused (nothing was made), Failed (a step did not
    hold), probe.Stopped (the active project changed) or bridge.BridgeTimeout (Premiere did not answer)."""
    pkg = Path(pkg).resolve()
    rep: dict = report if report is not None else {}  # the caller's own dict, so what was found is there whatever stops the run
    rep.update({"package": None, "steps": [], "left_open": None, "saved": None, "ok": False})
    try:
        ver = HO.verify(pkg)  # before anything is sent: a missing or changed file would be a Link Media dialog in Premiere
    except (OSError, ValueError) as e:
        raise PR.Refused(f"{pkg.name} is not a package Luigi can read ({type(e).__name__})") from e
    if not ver["ok"]:
        raise PR.Refused("the package does not verify (" + "; ".join(c["check"] for c in ver["checks"] if not c["ok"])[:200] + "): nothing was sent to Premiere")
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    rep["package"] = doc.get("package_id")

    def fail(msg: str):
        raise Failed(msg, rep)

    mus = (doc.get("sound") or {}).get("music") or {}
    if mus.get("mode") != "keys":
        raise PR.Refused("the package's music is not keyed (sound.music.mode is not keys): there is nothing to prove")
    seq_rec = next((s for s in doc["sequences"] if s["aspect"] == aspect), None)
    ref_rel = next((v for k, v in ((doc.get("colour") or {}).get("reference") or {}).items() if aspect.replace(":", "x") in k), None)
    preset = pkg / doc["export_preset"] if doc.get("export_preset") else None
    master = (pkg / ref_rel).resolve() if ref_rel else None
    if not seq_rec or not master or not master.is_file() or not preset or not preset.is_file():
        raise PR.Refused(f"the package lacks the {aspect} sequence, its reference master or an export preset")
    lim = C.limits(limits_path)
    expected = C.expected_change(pkg, {"music": CUT_DB})
    rep["expected_change"] = expected
    if abs(expected["change_lu"]) < 2 * lim["loudness"]["expected_change_lu"]:
        raise PR.Refused(f"taking the music down {abs(CUT_DB):g} dB moves this package's loudness by only {expected['change_lu']:+.2f} LU, too little to tell "
                         f"from no change (limit {lim['loudness']['expected_change_lu']:g} LU): use a package whose music is louder")
    rn = next((k for k, v in seq_rec["roots"].items() if Path(v).expanduser().resolve() == pkg), next(iter(seq_rec["roots"])))
    wait = {"s": timeout}
    pr = PR.Probe(work, timeout=timeout, send=send or (lambda code: B.jsx(code, timeout=wait["s"])))
    st = pr.precheck()  # Refused unless the folder is Luigi's and Premiere has no project open
    rep["premiere"] = {"version": st.get("version"), "build": st.get("build")}
    pr.work.mkdir(parents=True, exist_ok=True)
    project = P.fresh_project(pr.work, "luigi_b7_compare")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    # named before the call, marked unconfirmed: if Premiere makes it and then does not answer, keyed-close can still
    # find it through this run's record (and closes it only when it is the one project open, and active)
    rep["project"], rep["left_open"], rep["saved"], rep["project_confirmed"] = str(project), str(project), False, False
    r = pr.call(J.new_project(str(project)))
    if not isinstance(r, dict) or not r.get("ok") or not r.get("path") or PR.norm(r["path"]) != PR.norm(project):
        fail(f"newProject returned {r}: the active project is not {project.name}. Nothing more was sent")
    pr.guard_path = r["path"]
    rep["project_confirmed"] = True  # open from here on; saved only by the last step
    rep["steps"].append({"step": "new project", "ok": True})

    xml = P.rebased_xml(pkg, seq_rec["xml"][rn]["originals"], seq_rec["roots"][rn], project.parent / "xml" / f"{stamp}_{Path(seq_rec['xml'][rn]['originals']).name}")
    name = seq_rec["name"]
    imp = pr.call(J.import_files([str(xml)]))
    if name not in (imp.get("sequences") or []):
        fail(f"the sequence {name} did not arrive from the XML")
    ins = next((q for q in pr.call(J.INSPECT)["sequences"] if q["name"] == name), None) or {}
    src = next((c for c in ins.get("audio", []) if c["name"].startswith("music source")), None)
    stem = next((c for c in ins.get("audio", []) if c["name"].startswith("music (mixed")), None)
    off = [c["name"] for c in ins.get("video", []) + ins.get("audio", []) if c.get("offline")]
    if not src or not stem or off or src.get("disabled") or not stem.get("disabled"):
        fail(f"after import: music file clip {'on' if src and not src.get('disabled') else 'off or absent'}, stem {'off' if stem and stem.get('disabled') else 'on or absent'}, offline {off or 'none'}")
    rep["steps"].append({"step": "import", "ok": True, "music_track": src["track"]})

    want = next(c for c in X.read(xml.read_text(encoding="utf-8"))["clips"] if c["name"].startswith("music source"))
    fps = HO._fps(doc)

    def read_keys() -> dict:
        d = pr.call(PR._fill(PR.SEQ_DETAIL, seq=name))
        return next((c for c in d.get("audio", []) if c["name"].startswith("music source")), {})

    seen = read_keys()
    arrived = keys_arrived(want, seen, fps)
    rep["keys"] = arrived
    rep["steps"].append({"step": "level keys read back", "ok": arrived["ok"], "detail": arrived["detail"]})
    if not arrived["ok"]:
        fail("the music's level keys did not arrive as written: " + arrived["detail"])

    def export(tag: str) -> Path:
        out = pr.work / "exports" / f"{stamp}_{tag}.mp4"
        out.parent.mkdir(parents=True, exist_ok=True)
        wait["s"] = export_timeout
        try:
            e = pr.call(J.export(name, str(out), str(preset)))
        finally:
            wait["s"] = timeout
        _open, active, why = PR.read_open(pr.call(PR.OPEN))  # guarded: throws, and stops, if the active project changed meanwhile
        if why or not isinstance(e, dict) or e.get("error") or not out.is_file():
            fail(f"the {tag} export did not finish: {e}" + (f"; {why}" if why else ""))
        return out

    first = C.compare(export("untouched"), master, limits_path=limits_path)
    rep["untouched"] = first
    rep["steps"].append({"step": "untouched export matches the reference", "ok": first["ok"]})
    if not first["ok"]:
        fail("the untouched export differs from the reference: " + ", ".join(c["check"] for c in first["checks"] if not c["ok"]))

    factor = J.gain_from_db(CUT_DB)
    sc = pr.call(J.scale_level_keys(name, src["track"], src["start"], factor))
    before, after = sc.get("before") or [], sc.get("after") or []
    moved = (not sc.get("error") and sc.get("keyed") is True and len(before) == len(want["level_keys"]) == len(after)
             and all(abs(float(a) - float(b) * factor) <= 1e-3 * max(abs(float(b) * factor), 1e-6) for a, b in zip(after, before, strict=True)))
    after_seen = read_keys()
    lowered = {**want, "level_keys": [(w, g * factor) for w, g in want["level_keys"]]}
    arrived2 = keys_arrived(lowered, after_seen, fps)
    rep["lowered"] = {"script": {k: sc.get(k) for k in ("clip", "keyed", "error")}, "keys": len(after), "read_back": arrived2}
    rep["steps"].append({"step": f"every key down {abs(CUT_DB):g} dB, read back", "ok": bool(moved and arrived2["ok"]), "detail": arrived2["detail"]})
    if not (moved and arrived2["ok"]):
        fail(f"the keys were not all lowered by {abs(CUT_DB):g} dB: script said {rep['lowered']['script']}; read back: {arrived2['detail']}")

    second = C.compare(export("music_minus_6"), master, limits_path=limits_path, expect_lu=expected["change_lu"])
    rep["music_minus_6"] = second
    rep["steps"].append({"step": "loudness moved by the expected amount", "ok": second["ok"]})
    if not second["ok"]:
        fail("after the change the export is not what the stems predict: " + ", ".join(c["check"] for c in second["checks"] if not c["ok"]))
    sv = pr.call(J.SAVE)
    rep["saved"] = bool(isinstance(sv, dict) and sv.get("ok"))
    rep["steps"].append({"step": "save", "ok": rep["saved"]})
    rep["ok"] = rep["saved"]
    return rep


# ---------------------------------------------------------------- B7.3: native moves, speed and transitions
def _decode_center(hv, doc: dict) -> tuple[float, float]:
    enc = doc["xml"]["position"]
    k = 2.0 if enc["unit"] == "half_frame" else 1.0
    return (0.5 + hv[0] / k, 0.5 + hv[1] / k * (1.0 if enc["y_down"] else -1.0))


def speeds_stored(xml: dict, stored: list[dict], src_in: dict | None = None) -> dict:
    """Each sped video clip of the XML against what Premiere stored for it in the project it saved
    (prproj.video_clips: media ticks): the speed, the length on the timeline, and the source frames it plays, from the
    handoff element's `src.in` (`src_in`: clip name -> source frame; the XML's in times the speed where none is given,
    and a mismatch between the two is itself a failure) for its length times the speed. {ok, detail, rows}."""
    tick, fps = J.TICKS, xml.get("rate_fps") or 30
    rows, bad = [], []
    for c in xml["clips"]:
        if c["kind"] != "video" or not c.get("speed"):
            continue
        s = next((x for x in stored if x.get("name") == c["name"] and abs((x.get("start") or 0) * fps / tick - c["start"]) <= 0.5), None)
        if s is None or s.get("in") is None or s.get("out") is None or s.get("end") is None:
            bad.append(f"{c['name']}: no clip at frame {c['start']} with source times in the saved project")
            continue
        length = (s["end"] - (s.get("start") or 0)) * fps / tick
        i, o = s["in"] * fps / tick, s["out"] * fps / tick
        from_xml = c.get("src_in", c["in"] * c["speed"])
        want_i = (src_in or {}).get(c["name"], from_xml)
        if abs(want_i - from_xml) > 0.5:
            bad.append(f"{c['name']}: the handoff starts it at source frame {want_i:g}, its XML at {from_xml:g}")
        want_o = want_i + (c["end"] - c["start"]) * c["speed"]
        rows.append(f"{c['name']}: stored speed {s.get('speed'):g}, {length:g} frames on the timeline, source frames {i:g} to {o:g} (meant {want_i:g} to {want_o:g})")
        if abs((s.get("speed") or 1.0) - c["speed"]) > 1e-3:
            bad.append(f"{c['name']}: stored speed {s.get('speed')}, written {c['speed']:g}")
        if abs(length - (c["end"] - c["start"])) > 0.5:
            bad.append(f"{c['name']}: {length:g} frames on the timeline, written {c['end'] - c['start']}")
        if abs(i - want_i) > 0.5 or abs(o - want_o) > 0.5:
            bad.append(f"{c['name']}: plays source frames {i:g} to {o:g}, meant {want_i:g} to {want_o:g}")
    return {"ok": not bad, "detail": "; ".join(bad) or "every sped clip plays the source frames written", "rows": rows}


def natives_arrived(xml: dict, seen: dict, doc: dict | None = None) -> dict:
    """The package's native B7.3 forms against what Premiere holds after import (`seen`: SEQ_DETAIL's answer):
    every transition at its cut with its name, every clip speed, and per keyed property the same number of keys
    with the first and last values the XML wrote (position read as fractions of the frame, rotation in degrees,
    opacity in percent). {ok, detail, rows}."""
    from . import mapping as MAP

    m = doc or MAP.load()
    tick, fps = J.TICKS, xml.get("rate_fps") or 30  # Premiere answers in ticks; the XML counts frames
    rows, bad = [], []
    want_t = sorted((t["cut"], MAP.premiere_name(t["name"], t.get("color"), m)) for t in xml.get("transitions") or [])  # as Premiere names them
    got_t_f = sorted((int(round((t["start"] + t["end"]) / 2 * fps / tick)), t["name"]) for t in seen.get("transitions") or [])
    rows.append(f"transitions: {len(want_t)} written, {len(got_t_f)} arrived")
    if want_t != got_t_f:
        bad.append(f"transitions written {want_t}, arrived {got_t_f}")
    vids = {(c["name"], int(round(c["start"] * fps / tick))): c for c in seen.get("video") or []}
    for c in xml["clips"]:
        if c["kind"] != "video" or not (c.get("keys") or c.get("speed")):
            continue
        s = vids.get((c["name"], c["start"]))
        if s is None:
            bad.append(f"{c['name']}: not found at frame {c['start']}")
            continue
        # where the clip starts in its file. A sped clip's in and out, in the XML and in Premiere's scripting answer
        # alike, count its own speed-scaled frames (the second probe of 14 Dec 2026), and the answer only echoes the
        # XML: it is held to the XML here (the right clip arrived), and the source frames Premiere really plays are
        # read from the project it saves (`speeds_stored`) and seen in the export's compare with the master
        try:
            got_in = s["inPoint"] * fps / tick
        except (KeyError, TypeError):
            got_in = None
        if got_in is None or abs(got_in - c["in"]) > 0.5:
            bad.append(f"{c['name']}: starts at frame {got_in} of its file, written {c['in']:g}" + (" (in its scaled frames)" if c.get("speed") else ""))
        if c.get("speed"):
            sp = s.get("speed")
            ok = isinstance(sp, (int, float)) and (abs(sp - c["speed"]) <= 1e-3 or abs(sp - c["speed"] * 100) <= 0.1)
            want_out = c["in"] + (c["end"] - c["start"])
            try:
                got_out = s["outPoint"] * fps / tick
            except (KeyError, TypeError):
                got_out = None
            rows.append(f"{c['name']}: speed {sp} (written {c['speed']:g}), scripting in and out {got_in} to {got_out} (the XML's {c['in']:g} to {want_out:g}, "
                        "an echo; the source frames are read from the saved project)")
            if not ok:
                bad.append(f"{c['name']}: speed {sp}, written {c['speed']:g}")
            if got_out is None or abs(got_out - want_out) > 0.5:
                bad.append(f"{c['name']}: ends at frame {got_out} in its scaled frames, written {want_out:g}")
        for prop, keys in (c.get("keys") or {}).items():
            name = {"center": "position"}.get(prop, prop)
            got = s.get(name) or {}
            vals = got.get("values") or []
            want = [(_decode_center(v, m) if prop == "center" else v) for (_w, v, _b) in keys]
            if prop == "rotation" and not m["xml"]["rotation"]["clockwise"]:
                want = [-v for v in want]
            ok = len(vals) == len(want) and bool(vals)
            ticks = got.get("keys") or []
            want_at = [w for (w, _v, _b) in keys]  # keys sit at frames of the file
            if ok and not (len(ticks) == len(want_at) and abs(ticks[0] * fps / tick - want_at[0]) <= 0.5 and abs(ticks[-1] * fps / tick - want_at[-1]) <= 0.5):
                ok = False
                bad.append(f"{c['name']}: {name} keys at file frames {[round(t * fps / tick, 2) for t in ticks[:1] + ticks[-1:]]}, written {want_at[:1] + want_at[-1:]}")
                continue
            if ok:
                for a, b in ((vals[0], want[0]), (vals[-1], want[-1])):
                    if prop == "center":
                        ok = ok and isinstance(a, list) and abs(float(a[0]) - b[0]) <= 0.002 and abs(float(a[1]) - b[1]) <= 0.002
                    else:
                        ok = ok and isinstance(a, (int, float)) and abs(float(a) - float(b)) <= max(0.02, abs(float(b)) * 1e-3)
            rows.append(f"{c['name']}: {name} {len(vals)} keys (written {len(want)})")
            if not ok:
                bad.append(f"{c['name']}: {name} {len(vals)} keys {vals[:1]}..{vals[-1:]}, written {len(want)} {want[:1]}..{want[-1:]}")
    return {"ok": not bad, "detail": "; ".join(bad or rows)[:400], "rows": rows}


def motion(pkg: str | os.PathLike, work: str | os.PathLike, *, aspect: str = "9:16", timeout: float = 90, export_timeout: float = 1800,
           send=None, limits_path: str | os.PathLike | None = None, report: dict | None = None) -> dict:
    """B7.3's proof: a package with native moves, speed or transitions imported into a new Luigi project (the same
    guards as keyed_music: no project open, a guarded project of its own, never quit, never a dialog), its native
    forms read back against the XML, then exported and compared with the reference master. Saved and LEFT OPEN;
    keyed-close closes it. Raises as keyed_music does."""
    pkg = Path(pkg).resolve()
    rep: dict = report if report is not None else {}
    rep.update({"package": None, "steps": [], "left_open": None, "saved": None, "ok": False, "check": "motion"})
    try:
        ver = HO.verify(pkg)
    except (OSError, ValueError) as e:
        raise PR.Refused(f"{pkg.name} is not a package Luigi can read ({type(e).__name__})") from e
    if not ver["ok"]:
        raise PR.Refused("the package does not verify (" + "; ".join(c["check"] for c in ver["checks"] if not c["ok"])[:200] + "): nothing was sent to Premiere")
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    rep["package"] = doc.get("package_id")

    def fail(msg: str):
        raise Failed(msg, rep)

    native = [e for e in doc.get("elements") or [] if e.get("aspect") == aspect and e.get("effects") and e.get("mode") == "native"]
    if not native:
        raise PR.Refused(f"the package has no native move, speed change or transition in {aspect}: there is nothing to prove")
    seq_rec = next((s for s in doc["sequences"] if s["aspect"] == aspect), None)
    ref_rel = next((v for k, v in ((doc.get("colour") or {}).get("reference") or {}).items() if aspect.replace(":", "x") in k), None)
    preset = pkg / doc["export_preset"] if doc.get("export_preset") else None
    master = (pkg / ref_rel).resolve() if ref_rel else None
    if not seq_rec or not master or not master.is_file() or not preset or not preset.is_file():
        raise PR.Refused(f"the package lacks the {aspect} sequence, its reference master or an export preset")
    rn = next((k for k, v in seq_rec["roots"].items() if Path(v).expanduser().resolve() == pkg), next(iter(seq_rec["roots"])))
    wait = {"s": timeout}
    pr = PR.Probe(work, timeout=timeout, send=send or (lambda code: B.jsx(code, timeout=wait["s"])))
    st = pr.precheck()
    rep["premiere"] = {"version": st.get("version"), "build": st.get("build")}
    pr.work.mkdir(parents=True, exist_ok=True)
    project = P.fresh_project(pr.work, "luigi_b7_compare")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rep["project"], rep["left_open"], rep["saved"], rep["project_confirmed"] = str(project), str(project), False, False
    r = pr.call(J.new_project(str(project)))
    if not isinstance(r, dict) or not r.get("ok") or not r.get("path") or PR.norm(r["path"]) != PR.norm(project):
        fail(f"newProject returned {r}: the active project is not {project.name}. Nothing more was sent")
    pr.guard_path = r["path"]
    rep["project_confirmed"] = True
    rep["steps"].append({"step": "new project", "ok": True})

    xml = P.rebased_xml(pkg, seq_rec["xml"][rn]["originals"], seq_rec["roots"][rn], project.parent / "xml" / f"{stamp}_{Path(seq_rec['xml'][rn]['originals']).name}")
    name = seq_rec["name"]
    imp = pr.call(J.import_files([str(xml)]))
    if name not in (imp.get("sequences") or []):
        fail(f"the sequence {name} did not arrive from the XML")
    ins = next((q for q in pr.call(J.INSPECT)["sequences"] if q["name"] == name), None) or {}
    off = [c["name"] for c in ins.get("video", []) + ins.get("audio", []) if c.get("offline")]
    if off:
        fail(f"after import, offline: {off}")
    rep["steps"].append({"step": "import", "ok": True})
    want = X.read(xml.read_text(encoding="utf-8"))
    want["rate_fps"] = HO._fps(doc)
    arrived = natives_arrived(want, pr.call(PR._fill(PR.SEQ_DETAIL, seq=name)))
    rep["natives"] = arrived
    rep["steps"].append({"step": "native moves, speed and transitions read back", "ok": arrived["ok"], "detail": arrived["detail"]})
    if not arrived["ok"]:
        fail("the native forms did not arrive as written: " + arrived["detail"])
    out = pr.work / "exports" / f"{stamp}_motion_untouched.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    wait["s"] = export_timeout
    try:
        e = pr.call(J.export(name, str(out), str(preset)))
    finally:
        wait["s"] = timeout
    _open, _active, why = PR.read_open(pr.call(PR.OPEN))
    if why or not isinstance(e, dict) or e.get("error") or not out.is_file():
        fail(f"the export did not finish: {e}" + (f"; {why}" if why else ""))
    first = C.compare(out, master, limits_path=limits_path)
    rep["untouched"] = first
    rep["steps"].append({"step": "untouched export matches the reference", "ok": first["ok"]})
    if not first["ok"]:
        fail("the untouched export differs from the reference: " + ", ".join(c["check"] for c in first["checks"] if not c["ok"]))
    sv = pr.call(J.SAVE)
    rep["saved"] = bool(isinstance(sv, dict) and sv.get("ok"))
    rep["steps"].append({"step": "save", "ok": rep["saved"]})
    if rep["saved"] and any(c["kind"] == "video" and c.get("speed") for c in want["clips"]):
        try:  # this run's own project, saved a line above; read from disk, nothing is sent
            src_in = {e["name"]: e["src"]["in"] for e in doc.get("elements") or []
                      if e.get("aspect") == aspect and e.get("mode") == "native" and e.get("speed") and isinstance(e.get("src"), dict) and e.get("name")}
            st = speeds_stored(want, PJ.video_clips(project, name), src_in)
        except (OSError, ValueError, LookupError, EOFError) as e:
            st = {"ok": False, "detail": f"the saved project could not be read ({type(e).__name__}): the sped clips' source frames are not proven", "rows": []}
        rep["speeds_stored"] = st
        rep["steps"].append({"step": "sped clips' source frames in the saved project", "ok": st["ok"], "detail": st["detail"]})
        if not st["ok"]:
            fail("the sped clips do not play the source frames written: " + st["detail"])
    rep["ok"] = rep["saved"]
    return rep


PROJECT_NAME = re.compile(r"luigi_b7_compare_[0-9][0-9_-]*\.prproj")  # what keyed_music makes: premiere.fresh_project(work, "luigi_b7_compare")


def last_project(work: str | os.PathLike) -> Path:
    """The project the last keyed-check in `work` made, read from that run's own last_keyed_check.json. Raises
    probe.Refused unless everything about it says it is that run's: the folder is Luigi's, the record is readable, the
    name is a keyed-check name, and the project sits directly in that folder and is on disk."""
    if not PR.own_folder(work):
        raise PR.Refused(f"{work} is not one of Luigi's folders: nothing was read and nothing was sent")
    work = Path(os.path.realpath(Path(work).expanduser()))
    try:
        doc = json.loads((work / "last_keyed_check.json").read_text(encoding="utf-8"))
        named = doc.get("project") if isinstance(doc, dict) else None
    except (OSError, ValueError) as e:
        raise PR.Refused(f"no readable last_keyed_check.json in {work} ({type(e).__name__}): there is no keyed-check run here to close a project for") from e
    if not isinstance(named, str) or not named:
        raise PR.Refused(f"last_keyed_check.json in {work} names no project: that run made none")
    p = Path(named)
    if not PROJECT_NAME.fullmatch(p.name):
        raise PR.Refused(f"{p.name} is not a keyed-check project name (luigi_b7_compare_<time>.prproj)")
    if not p.is_absolute() or Path(os.path.realpath(p.parent)) != work or not PR.own_folder(p):
        raise PR.Refused(f"{p} is not directly inside {work}")
    if not p.is_file():
        raise PR.Refused(f"{p} is not on disk")
    return p


def record_path(work: str | os.PathLike, rep: dict) -> tuple[Path, str | None]:
    """Where this run's record goes, and why when not the usual place. A run that made no project never takes the
    place of a record naming a project an earlier run left open (keyed-close finds that project only through it):
    it is written beside it as last_keyed_check_no_project.json instead."""
    work = Path(work).expanduser()
    out = work / "last_keyed_check.json"
    if rep.get("project"):
        return out, None
    try:
        prev = json.loads(out.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out, None
    if isinstance(prev, dict) and prev.get("left_open"):
        return work / "last_keyed_check_no_project.json", f"the earlier record is kept: it names a project left open ({Path(str(prev['left_open'])).name})"
    return out, None


def close_project(work: str | os.PathLike, send) -> dict:
    """Close the project the last keyed-check left open, and nothing else: probe.close_exact's rules (exactly that
    one project open, and active; a fail-closed read; the guard and the close in one evaluation; it is saved first)."""
    return PR.close_exact(last_project(work), send, "the keyed-check project")


def regen_swap(pkg: str | os.PathLike, work: str | os.PathLike, elements: list[tuple[str, dict]], *, aspect: str = "9:16", timeout: float = 90,
               send=None, report: dict | None = None) -> dict:
    """B7.7's proof: the package imported into a new Luigi project (keyed_music's guards: no project open, a guarded
    project of its own, never quit, never a dialog), then each (element, changes) regenerated into a revision beside
    the package and swapped in with swap.swap, which reads every clip before and after. Saved and LEFT OPEN;
    keyed-close closes it. Refused before anything is sent unless bridge.clip.replace_media is on a recorded table."""
    from .. import regen_element as RE
    from . import swap as SW

    pkg = Path(pkg).resolve()
    rep: dict = report if report is not None else {}
    rep.update({"package": None, "steps": [], "left_open": None, "saved": None, "ok": False, "check": "regen_swap", "revisions": []})
    if not SW.proven():
        raise PR.Refused(f"no recorded Premiere proves {SW.ROW}: run the probe first. Nothing was sent")
    if not HO.verify(pkg)["ok"]:
        raise PR.Refused("the package does not verify: nothing was sent to Premiere")
    doc = json.loads((pkg / "handoff.json").read_text(encoding="utf-8"))
    rep["package"] = doc.get("package_id")
    seq_rec = next((s for s in doc["sequences"] if s["aspect"] == aspect), None)
    if not seq_rec:
        raise PR.Refused(f"the package has no {aspect} sequence")
    rn = next((k for k, v in seq_rec["roots"].items() if Path(v).expanduser().resolve() == pkg), next(iter(seq_rec["roots"])))
    pr = PR.Probe(work, timeout=timeout, send=send or (lambda code: B.jsx(code, timeout=timeout)))
    st = pr.precheck()
    rep["premiere"] = {"version": st.get("version"), "build": st.get("build")}
    pr.work.mkdir(parents=True, exist_ok=True)
    project = P.fresh_project(pr.work, "luigi_b7_compare")
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rep["project"], rep["left_open"], rep["saved"], rep["project_confirmed"] = str(project), str(project), False, False
    r = pr.call(J.new_project(str(project)))
    if not isinstance(r, dict) or not r.get("ok") or not r.get("path") or PR.norm(r["path"]) != PR.norm(project):
        raise Failed(f"newProject returned {r}: the active project is not {project.name}. Nothing more was sent", rep)
    pr.guard_path = r["path"]
    rep["project_confirmed"] = True
    xml = P.rebased_xml(pkg, seq_rec["xml"][rn]["originals"], seq_rec["roots"][rn], project.parent / "xml" / f"{stamp}_{Path(seq_rec['xml'][rn]['originals']).name}")
    if seq_rec["name"] not in (pr.call(J.import_files([str(xml)])).get("sequences") or []):
        raise Failed(f"the sequence {seq_rec['name']} did not arrive from the XML", rep)
    rep["steps"].append({"step": "new project and import", "ok": True})
    for eid, changes in elements:
        rv = RE.regenerate(pkg, eid, aspect=aspect, **changes)
        rep["revisions"].append(rv["dir"])
        s = SW.swap(pkg, rv["dir"], project=pr.guard_path, send=pr.send)
        rep["saved"] = s["saved"]
        rep["steps"].append({"step": f"regenerate and swap {eid}", "ok": s["ok"], "detail": s["detail"], "swap": s["steps"]})
        if not s["ok"]:
            raise Failed(f"the swap of {eid} did not hold: {s['detail']}", rep)
    rep["ok"] = True
    return rep

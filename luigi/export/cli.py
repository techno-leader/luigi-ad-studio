"""`luigi package verify` and `luigi premiere ...` (B3), `luigi premiere probe` and `capabilities` (B7.1), `luigi package preflight` (B7.5)."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def cmd_verify(a) -> int:
    from .handoff import verify

    r = verify(a.package, root=a.root, deep=not a.quick)
    for c in r["checks"]:
        print(("ok    " if c["ok"] else "FAIL  ") + c["check"] + (f"  ({c['detail']})" if c.get("detail") else ""))
    for w in r["warnings"]:
        print("warn  " + w)
    print("levels: " + ", ".join(f"{k} {v}" for k, v in r["levels"].items()))
    print("package OK" if r["ok"] else "package has problems")
    return 0 if r["ok"] else 1


def cmd_compare(a) -> int:
    from .adobe import compare as C

    try:
        levels = {}
        for item in a.level or []:
            k, _, v = item.partition("=")
            try:
                levels[k.strip()] = float(v)
            except ValueError:
                raise ValueError(f"--level {item}: STEM=DB, with DB a number") from None
        if levels and not a.package:
            raise ValueError("--level needs --package (the expected change is worked out from its stems)")
        if levels and a.expect_lu is not None:
            raise ValueError("give --level or --expect-lu, not both")
        exp = C.expected_change(a.package, levels) if levels else None
        r = C.compare(a.export, a.reference, limits_path=a.limits, expect_lu=exp["change_lu"] if exp else a.expect_lu)
    except ValueError as e:
        print(f"compare: {e}")
        return 2
    if exp:
        r["expected_change"] = exp
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        for c in r["checks"]:
            print(("ok    " if c["ok"] else "FAIL  ") + f"{c['check']}: {c['value']} (limit: {c['limit']})" + (f"  {c['detail']}" if c.get("detail") else ""))
        print("export matches the reference" if r["ok"] and not (exp or a.expect_lu is not None) else
              "export shows the expected change" if r["ok"] else "export differs from the reference")
    return 0 if r["ok"] else 1


def cmd_motion_check(a) -> int:
    """B7.3's live proof; the same codes, guards and run record as keyed-check."""
    return cmd_keyed_check(a, check="motion")


def cmd_keyed_check(a, check: str = "keyed") -> int:
    """0: every step held. 1: a step did not hold, or the run stopped. 2: it did not start (nothing was made)."""
    from .adobe import bridge, livecheck, probe

    if not bridge.available():
        print("Premiere with the Luigi bridge is not running here. Open Premiere Pro yourself, then run this again")
        return 2
    rep: dict = {}
    why, code = None, 1
    try:
        (livecheck.motion if check == "motion" else livecheck.keyed_music)(a.package, a.work, aspect=a.aspect, timeout=a.timeout, limits_path=a.limits, report=rep)
        code = 0 if rep.get("ok") else 1
    except (probe.Refused, ValueError, OSError) as e:
        if not rep.get("project"):
            print(f"refused: {e}")
            return 2
        why = f"could not go on: {e}"
    except livecheck.Failed as e:
        why = str(e)
    except probe.Stopped as e:
        why = f"stopped: {e}. Nothing more was sent"
    except bridge.BridgeTimeout as e:
        why = f"stopped: Premiere did not answer ({e}). It may be showing a dialog, which Luigi does not answer. Nothing more was sent"
    except (bridge.BridgeError, bridge.BridgeUnavailable) as e:
        why = f"stopped: the bridge failed ({str(e)[:200]}). Nothing more was sent"
    for s in rep.get("steps", []):
        print(("ok    " if s["ok"] else "FAIL  ") + s["step"] + (f"  ({s['detail']})" if s.get("detail") else ""))
    if why:
        rep["stopped"] = why
        print("FAIL  " + why)
    if rep.get("left_open") and rep.get("project_confirmed") is False:
        print(f"may be open in Premiere (asked for, not confirmed): {rep['left_open']}")
        print("to close it: luigi premiere keyed-close (only when it is the one project open)")
    elif rep.get("left_open"):
        print(f"left open in Premiere{'' if rep.get('saved') else ', not saved since it was made'}: {rep['left_open']}")
        print("to close it: luigi premiere keyed-close (only when it is the one project open)")
    elif not rep.get("project"):
        print("no project was made")
    try:
        out, kept = livecheck.record_path(a.work, rep)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"this run: {out}" + (f" ({kept})" if kept else ""))
    except OSError as e:
        print(f"the run's record could not be written: {e}")
    return code


def cmd_keyed_close(a) -> int:
    """Close the project the last keyed-check left open. 0: closed. 1: not closed, or not known. 2: refused."""
    from .adobe import bridge, livecheck, probe

    try:
        livecheck.last_project(a.work)  # the run's record is checked before Premiere is asked anything
        if not bridge.available():
            print("Premiere with the Luigi bridge is not running here: there is nothing to close")
            return 2
        r = livecheck.close_project(a.work, lambda code: bridge.jsx(code, timeout=a.timeout))
    except probe.Refused as e:
        print(f"refused: {e}")
        return 2
    except bridge.BridgeTimeout as e:
        print(f"Premiere did not answer ({e}). It may be showing a dialog; Luigi does not answer it and sent nothing more")
        return 1
    except (bridge.BridgeError, bridge.BridgeUnavailable) as e:  # only the first read can end here: nothing was sent that closes anything
        print(f"nothing was closed: {e}")
        return 2
    print(("closed: " if r["closed"] else "not known: " if r["closed"] is None else "not closed: ") + r["detail"])
    return 0 if r["closed"] else 1


def cmd_status(a) -> int:
    from .adobe import bridge

    if not bridge.available():
        print("Premiere with the Luigi bridge is not running here")
        return 1
    print(json.dumps(bridge.jsx(__import__("luigi.export.adobe.jsx", fromlist=["VERSION"]).VERSION), indent=1))
    return 0


def cmd_open(a) -> int:
    from .adobe import premiere as P

    r = P.open_package(a.package, a.project, aspects=a.aspect or None, root=a.root,
                       variant="conformed" if a.conformed else "originals")
    for s in r["steps"]:
        print(json.dumps(s, ensure_ascii=False)[:300])
    off = [c["name"] for s in r["inspect"]["sequences"] for c in s["video"] + s["audio"] if c.get("offline")]
    print("offline: " + (", ".join(off) if off else "none"))
    return 0 if not off else 1


def cmd_captions(a) -> int:
    from .adobe import premiere as P
    from .regen import regenerate_captions

    changes = dict(x.split("=", 1) for x in a.change)
    out = Path(a.project).expanduser().parent / "captions_regenerated"
    r = regenerate_captions(a.package, a.aspect, changes, out, Path(a.cache).expanduser(), rev=a.rev)
    print(f"regenerated: {r['srt']} and {r['layer']} ({len(r['pages'])} pages)")
    if a.seq:
        s = P.seq_of(a.seq)
        top = s["vtracks"] - 1
        print(json.dumps(P.replace_track(a.seq, "video", top, r["layer"], [(x, y) for x, y, _ in r["pages"]]))[:400])
        from .adobe import bridge, jsx

        print(json.dumps(bridge.jsx(jsx.caption_track(a.seq, str(r["srt"])))))
    return 0


def _value(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return s


def cmd_regen(a) -> int:
    """0: the clip was made (and swapped, with --swap). 1: made, but the swap did not hold. 2: refused (nothing made, or nothing sent)."""
    from . import regen_element as RE
    from .adobe import bridge, swap

    if a.swap and not a.project:
        print("refused: --swap needs --project, the .prproj that must be the active project")
        return 2
    try:
        if any("=" not in x for x in a.set + a.input):
            raise RE.Refused("--set and --input take name=value")
        r = RE.regenerate(a.package, a.element, aspect=a.aspect, set_params={k: _value(v) for k, v in (x.split("=", 1) for x in a.set)},
                          inputs=dict(x.split("=", 1) for x in a.input), cache_root=a.cache, from_package=getattr(a, "from_package", False))
    except RE.Refused as e:
        print(f"refused: {e}")
        return 2
    except KeyboardInterrupt:
        print("stopped: no revision was made")
        return 2
    except Exception as e:  # noqa: BLE001  (a render or read that failed: said plainly, no traceback; nothing was kept)
        print(f"failed: {type(e).__name__}: {str(e)[:300]}. No revision was made")
        return 2
    ch = r["changes"][0]
    print(f"revision r{r['revision']}: {Path(r['dir']) / ch['file']} (sha256 {ch['sha256'][:12]}), in place of {ch['replaces']}"
          + (f", built on r{r['builds_on']['revision']}" if r.get("builds_on") else ""))
    print("  same bytes as the package's file" if ch["same_as_package"] else
          "  a new clip" + (" (changed recipe)" if ch["recipe_changed"] else " (the same recipe; the bytes differ from the package's file: see B7_REGEN.md)"))
    if len(ch["elements"]) > 1:
        print(f"  the file also carries {', '.join(e for e in ch['elements'] if e != ch['element'])}: they change with it")
    print(f"  recorded in {Path(r['dir']) / 'revision.json'}")
    if not a.swap:
        return 0
    try:
        s = swap.run_live(a.package, r["dir"], a.project, timeout=a.timeout)
    except swap.Refused as e:
        print(f"swap refused: {e}")
        return 2
    except bridge.BridgeTimeout as e:
        print(f"swap stopped: Premiere did not answer ({e}). It may be showing a dialog, which Luigi does not answer. Nothing more was sent")
        return 1
    except (bridge.BridgeError, bridge.BridgeUnavailable) as e:
        print(f"swap stopped: the bridge failed ({str(e)[:200]}). Nothing more was sent")
        return 1
    except Exception as e:  # noqa: BLE001
        print(f"swap failed: {type(e).__name__}: {str(e)[:300]}")
        return 1
    for st in s["steps"]:
        print(("ok    " if st["ok"] else "FAIL  ") + st["step"] + (f"  ({st['detail']})" if st.get("detail") else ""))
    print(s["detail"])
    return 0 if s["ok"] else 1


def cmd_preflight(a) -> int:
    """0: the package can be opened here as it claims. 1: something it relies on is not proven or not here."""
    from .handoff import preflight

    r = preflight(a.package, app_version=a.app_version, build=a.build, os_name=a.os, need_modes=a.need_modes)
    for c in r["checks"]:
        print(("ok    " if c["ok"] else "FAIL  ") + c["check"] + ": " + c["detail"])
    for w in r["warnings"]:
        print("note  " + w)
    if r["modes"]:
        print("elements by mode: " + ", ".join(f"{k} {v}" for k, v in r["modes"].items()))
    if r["fallback"]:
        print(f"not proven on this version ({len(r['fallback'])} elements): " + ", ".join(r["fallback"][:12]) + (" ..." if len(r["fallback"]) > 12 else ""))
    if r["rendered_only"]:
        print(f"rendered only ({len(r['rendered_only'])} elements; listed in IMPORT.md): change them through Luigi, not in Premiere")
    print("preflight OK" if r["ok"] else "preflight found problems")
    return 0 if r["ok"] else 1


def cmd_probe(a) -> int:
    """0: the probe ran to the end. 1: it ran and stopped part-way, or an operation errored. 2: it did not start."""
    from .adobe import bridge, capability, probe

    if not probe.own_folder(a.work):
        print(f"refused: {a.work} is not one of Luigi's folders (a luigi_* folder directly under ~/Claude code, or one named in LUIGI_PREMIERE_OWNED). Nothing was made")
        return 2
    if not bridge.available():
        print("Premiere with the Luigi bridge is not running here. Open Premiere Pro yourself (Luigi does not launch it), then run this again")
        return 2
    pr = probe.Probe(a.work, mogrt=a.mogrt, timeout=a.timeout, allow_open_projects=a.allow_open_projects)
    try:
        doc = pr.run()
    except probe.Refused as e:
        print(f"refused: {e}")
        return 2
    except (bridge.BridgeError, bridge.BridgeUnavailable, ValueError) as e:
        print(f"the probe did not start: {e}")
        return 2
    print(capability.table(doc))
    for n in doc["notes"]:
        print("note  " + n)
    last = pr.work / "last_probe.json"
    last.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"this run: {last}")
    if doc.get("stopped"):
        print(f"the probe stopped ({doc['stopped']}): nothing is recorded" if a.record else f"the probe stopped ({doc['stopped']})")
        return 1
    if a.record:
        try:
            print(f"recorded: {capability.save(doc)}")
        except ValueError as e:
            print(f"not recorded: {e}")
            return 1
    else:
        print("not recorded in the repo (add --record)")
    rows = list(doc["operations"].values()) + [r for t in doc["templates"].values() for r in t["operations"].values()]
    return 1 if any(r["status"] == "error" for r in rows) else 0


def cmd_probe_record(a) -> int:
    """Record a finished run from its own last_probe.json, without running Premiere again. 0 recorded; 2 refused."""
    import os

    from .adobe import capability, probe

    src = Path(os.path.realpath(Path(a.source).expanduser()))  # judged by where the file really is, not by a link to it
    if src.name != "last_probe.json" or not probe.own_folder(src.parent) or not src.is_file():
        print(f"refused: {src} is not a probe run's last_probe.json in one of Luigi's folders")
        return 2
    try:
        try:
            doc = json.loads(src.read_text(encoding="utf-8"))
        except OSError as e:
            raise ValueError(f"{src.name} cannot be read ({type(e).__name__})") from e
        bad = capability.check(doc)
        if bad:
            raise ValueError("; ".join(bad))
        if a.commit:
            if doc.get("probe_commit") and not str(doc["probe_commit"]).startswith(a.commit) and not a.commit.startswith(str(doc["probe_commit"])):
                raise ValueError(f"the run says it was made at {doc['probe_commit']}, not {a.commit}")
            doc["probe_commit"] = doc.get("probe_commit") or a.commit
        print(f"recorded: {capability.save(doc)}")
    except ValueError as e:
        print(f"not recorded: {e}")
        return 2
    return 0


def cmd_probe_close(a) -> int:
    """Close the scratch project the last probe run left open. 0: closed. 1: not closed, or not known. 2: refused, nothing sent that changes anything."""
    from .adobe import bridge, probe

    if not probe.own_folder(a.work):
        print(f"refused: {a.work} is not one of Luigi's folders. Nothing was sent")
        return 2
    try:
        probe.last_scratch(a.work)  # the run's record is checked before Premiere is asked anything
        if not bridge.available():
            print("Premiere with the Luigi bridge is not running here: there is nothing to close")
            return 2
        r = probe.close_scratch(a.work, lambda code: bridge.jsx(code, timeout=a.timeout))
    except probe.Refused as e:
        print(f"refused: {e}")
        return 2
    except bridge.BridgeTimeout as e:
        print(f"Premiere did not answer ({e}). It may be showing a dialog; Luigi does not answer it and sent nothing more")
        return 1
    except (bridge.BridgeError, bridge.BridgeUnavailable) as e:  # only the first read can end here: nothing was sent that closes anything
        print(f"nothing was closed: {e}")
        return 2
    print(("closed: " if r["closed"] else "not known: " if r["closed"] is None else "not closed: ") + r["detail"])
    return 0 if r["closed"] else 1


def cmd_titles(a) -> int:
    """0: every template title is placed, filled and its reference switched off (now, or by an earlier run). 1: some
    title kept its rendered reference on, or is placed with its reference still on. 2: refused, nothing placed."""
    from .adobe import bridge as BR
    from .adobe import premiere as P

    try:
        r = P.place_titles(a.package, a.seq, a.aspect)
    except (P.NotOurs, BR.BridgeUnavailable, BR.BridgeError, OSError, ValueError, KeyError) as e:
        print(f"refused, nothing placed: {e}")
        return 2
    for t in r["titles"]:
        print(json.dumps(t, ensure_ascii=False)[:400])
        if t.get("already"):
            print(f"  {t.get('id')}: {t.get('reference_why') or 'already placed'}")
    if not r["titles"]:
        print("this package has no template titles for that aspect")
    on = [t.get("id") for t in r["titles"] if not t.get("reference_off")]
    if on:
        print("the rendered reference is still on for: " + ", ".join(str(x) for x in on))
    return 0 if not on else 1


def cmd_title_build(a) -> int:
    """Build an approved style's title template in the running After Effects (needs LUIGI_AE=1, After Effects open, and
    its scripting setting on). 0 built; 1 ran and did not build; 2 refused (nothing sent)."""
    from .adobe import capability as C
    from .adobe import titles as TT

    w, h = (int(x) for x in a.size.lower().split("x"))
    work = Path(a.work).expanduser()
    r = TT.build(a.style, w=w, h=h, fps=a.fps, work=work, timeout=a.timeout)
    for op, row in r["rows"].items():
        print(f"{row['status']:<13} {op}: {row.get('detail', '')}")
    if r["refused"]:
        print("refused, nothing sent to After Effects: " + r["why"])
        return 2
    if a.record and r["result"]:
        doc = C.record("aftereffects", r["result"].get("app"), r["result"].get("build"), r["rows"], bridge="applescript-extendscript")
        print(f"recorded: {C.save(doc)}")
    print(("built: " + json.dumps(r["record"])) if r["ok"] else "not built: " + r["why"])
    return 0 if r["ok"] else 1


def cmd_capabilities(a) -> int:
    """0 when every file in the folder is a valid table (or there is none); 1 when one is not believed."""
    from .adobe import capability

    tables, bad = capability.all_tables(), capability.invalid_tables()
    if not tables:
        print("no app version has been probed yet: every element stays a rendered layer (run `luigi premiere probe --record` with Premiere open)")
    for doc in tables:
        print(capability.table(doc))
    for name, why in bad:
        print(f"not believed: {name}: {'; '.join(why)}. Nothing in it counts as tested")
    return 1 if bad else 0


def cmd_changes(a) -> int:
    """The change list between two packages, by element id (reads two manifests)."""
    from . import changes as CH

    rep = CH.of_packages(a.old, a.new)
    print(json.dumps(rep, indent=1, ensure_ascii=False) if a.json else CH.text(rep), end="" if not a.json else "\n")
    return 0


def cmd_reexport(a) -> int:
    """0: the new sequences were added and every sequence already there is as it was. 1: a step failed or something
    existing changed. 2: refused before anything was sent."""
    from .adobe import reexport as RX

    work = Path(a.work).expanduser()
    if a.plan_only:
        names = list(a.existing or [])
    else:
        active, names = RX.existing_names()
        if (active or "").replace("\\", "/") != str(Path(a.project).expanduser()).replace("\\", "/"):
            print(f"refused: the active Premiere project is {active}, not {a.project}. Make the editor's project the active one; Luigi opens nothing of theirs")
            return 2
    p = RX.plan(a.package, names, str(Path(a.project).expanduser()), work / Path(a.package).resolve().name, aspects=a.aspect or None, root=a.root,
                variant="conformed" if a.conformed else "originals")
    bad = RX.check(p, names)
    if bad:
        print("refused: " + "; ".join(bad))
        return 2
    files = RX.prepare(p, a.previous)
    print(f"adds {', '.join(p['adds'])}; {len(p['steps'])} steps; XML copies in {Path(p['work']) / 'xml'}")
    if files.get("changes"):
        print("change list: {changes} ({c[added]} added, {c[removed]} removed, {c[changed]} changed, {c[unchanged]} unchanged)".format(changes=files["changes"], c=files["counts"]))
    if a.plan_only:
        print(json.dumps(p["steps"], indent=1, ensure_ascii=False))
        return 0
    from .adobe import bridge as B

    try:
        rep = RX.apply(p)
    except RX.Refused as e:
        print(f"refused: {e}")
        return 2
    except (B.BridgeError, B.BridgeUnavailable) as e:   # a guard that threw on a read (the active project changed), or no answer
        print(f"stopped: {str(e)[:300]}. The active project may have changed or Premiere did not answer: nothing more was sent and nothing was saved. "
              "Check the project in Premiere before running again")
        return 1
    for st in rep["steps"]:
        print(("ok    " if st["ok"] else "FAIL  ") + st["op"] + " " + (st.get("sequence") or Path(st.get("media") or "").name))
    u = rep["untouched"]
    print(f"existing sequences untouched: {u['checked'] - len(u['changed']) - len(u['gone'])} of {u['checked']}" + (f"; CHANGED {u['changed']}; GONE {u['gone']}" if u["changed"] or u["gone"] else ""))
    print(f"existing project items untouched (colour space, proxy): {u['items_checked'] - len(u['items_changed'])} of {u['items_checked']}"
          + (f"; CHANGED {u['items_changed']}" if u["items_changed"] else ""))
    print(rep["note"])
    return 0 if rep["ok"] else 1


def cmd_return(a) -> int:
    """0: read and reported (a proposal opened when there was something to carry). 1: the sequence or package could
    not be read. Premiere is only read."""
    from .adobe import returns as RT

    store = None
    if not a.no_project:
        from ..cli import _ws
        from ..project.store import Store

        store = Store(_ws(a).root)
    try:
        rep = RT.run(a.package, a.sequence, work=a.work, srt=a.srt, store=store, propose_it=not a.dry_run)
    except (LookupError, OSError, ValueError) as e:
        print(f"not read: {e}")
        return 1
    print("\n".join(RT.lines(rep)))
    return 0


def add_parser(sub) -> None:
    pk = sub.add_parser("package", help="the editable Premiere package (handoff.json)")
    ps = pk.add_subparsers(dest="sub", required=True)
    v = ps.add_parser("verify", help="check a package where it sits now: files, media paths, handles, audio layouts, fonts")
    v.add_argument("package")
    v.add_argument("--root", help="check only this machine root's XML (mac, win, ...)")
    v.add_argument("--quick", action="store_true", help="compare sizes, not sha256")
    v.set_defaults(fn=cmd_verify)
    pf = ps.add_parser("preflight", help="before opening: is this Premiere version on the tested list for what the package relies on, fonts, After Effects, media")
    pf.add_argument("package")
    pf.add_argument("--app-version", help="the Premiere Pro version to check against (default: the one installed here)")
    pf.add_argument("--build")
    pf.add_argument("--os", choices=("mac", "win"))
    pf.add_argument("--need-modes", action="store_true", help="fail on a luigi.handoff/1 package (it states no modes, so no native-graphics claim can be checked)")
    pf.set_defaults(fn=cmd_preflight)
    ch = ps.add_parser("changes", help="the change list between two packages, by element id (reads two manifests)")
    ch.add_argument("old")
    ch.add_argument("new")
    ch.add_argument("--json", action="store_true")
    ch.set_defaults(fn=cmd_changes)

    rg = ps.add_parser("regen", help="make one rendered element again from its recipe, as a new revision beside the package; --swap puts it in the open Premiere project")
    rg.add_argument("package")
    rg.add_argument("--element", required=True, help="the element's id in handoff.json")
    rg.add_argument("--aspect", help="when the element is in more than one aspect")
    rg.add_argument("--set", action="append", default=[], metavar="PATH=JSON", help="change one recipe parameter (a.b.0.c=value, the value as JSON, else as text): a new clip")
    rg.add_argument("--input", action="append", default=[], metavar="SLOT=FILE", help="a recipe input from another file (a motion layer's motion file, which the package does not carry)")
    rg.add_argument("--cache", help="where the type capability caches (default: a local temp folder, removed after)")
    rg.add_argument("--from-package", action="store_true", help="start from the package's recipe, not from the latest revision of this element")
    rg.add_argument("--swap", action="store_true", help="then swap the new clip into the open Premiere project (needs bridge.clip.replace_media on a recorded table)")
    rg.add_argument("--project", help="with --swap: the .prproj that must be the active project")
    rg.add_argument("--timeout", type=float, default=60)
    rg.set_defaults(fn=cmd_regen)
    pr = sub.add_parser("premiere", help="Premiere Pro through the Luigi bridge")
    pp = pr.add_subparsers(dest="sub", required=True)
    pp.add_parser("status", help="is Premiere with the bridge running, and what it has open").set_defaults(fn=cmd_status)
    o = pp.add_parser("open", help="a new Premiere project with the package's sequences, caption tracks and proxies")
    o.add_argument("package")
    o.add_argument("--project", required=True, help="where to save the .prproj (Luigi only replaces projects it made)")
    o.add_argument("--aspect", action="append", help="only this aspect (repeatable)")
    o.add_argument("--root", help="machine root of the XML to use (default: the one naming this folder)")
    o.add_argument("--conformed", action="store_true", help="open the cut on the conformed copies instead of the originals")
    o.set_defaults(fn=cmd_open)
    pb = pp.add_parser("probe", help="run every operation B7 relies on in the open Premiere, in a scratch project, and write what it did")
    pb.add_argument("--work", default="~/Claude code/luigi_b7_work/probe", help="scratch folder (a luigi_* folder directly under ~/Claude code, or inside one)")
    pb.add_argument("--allow-open-projects", action="store_true",
                    help="start even though Premiere has projects open (they are never saved or closed by the probe). Not for use until Ravindra says so")
    pb.add_argument("--mogrt", help="the template to place (default: Adobe's bundled Basic Title.mogrt)")
    pb.add_argument("--timeout", type=float, default=90, help="seconds to wait for Premiere on each call before stopping")
    pb.add_argument("--record", action="store_true", help="merge the result into the repo's tested-capabilities table (refused when the probe stopped part-way)")
    pb.set_defaults(fn=cmd_probe)
    pr_ = pp.add_parser("probe-record", help="record a finished probe run from its last_probe.json (Premiere is not touched)")
    pr_.add_argument("source", help="the run's last_probe.json, in the probe's work folder")
    pr_.add_argument("--commit", help="the commit the run was made at, when the run's own record does not say")
    pr_.set_defaults(fn=cmd_probe_record)
    pc = pp.add_parser("probe-close", help="close the scratch project the last probe run left open: only that project, only when it is the one project open")
    pc.add_argument("--work", default="~/Claude code/luigi_b7_work/probe", help="the probe's scratch folder, holding its last_probe.json")
    pc.add_argument("--timeout", type=float, default=60)
    pc.set_defaults(fn=cmd_probe_close)
    pp.add_parser("capabilities", help="the tested-capabilities tables recorded in this checkout").set_defaults(fn=cmd_capabilities)
    cm = pp.add_parser("compare", help="an export from Premiere against Luigi's reference master: layout, colour, loudness, A/V offset (reads two files; Premiere is not touched)")
    cm.add_argument("export")
    cm.add_argument("reference")
    cm.add_argument("--package", help="the package, for --level")
    cm.add_argument("--level", action="append", metavar="STEM=DB", help="a level change made on purpose (dialogue, music or sfx): the loudness must move by what the stems say it should")
    cm.add_argument("--expect-lu", type=float, help="a loudness change made on purpose, given directly")
    cm.add_argument("--limits", help="another limits file (default: the one shipped)")
    cm.add_argument("--json", action="store_true")
    cm.set_defaults(fn=cmd_compare)
    kc = pp.add_parser("keyed-check", help="B7.4's proof in the open Premiere: a keyed-music package imported into a new Luigi project, its level keys "
                                           "read back, exported and compared, the music lowered 6 dB and compared again. Needs Premiere with no project open")
    kc.add_argument("package")
    kc.add_argument("--work", default="~/Claude code/luigi_b7_work/compare", help="where the project and the exports go (a luigi_* folder under ~/Claude code)")
    kc.add_argument("--aspect", default="9:16")
    kc.add_argument("--timeout", type=float, default=90, help="seconds to wait for Premiere on each call (an export waits longer) before stopping")
    kc.add_argument("--limits", help="another compare limits file")
    kc.set_defaults(fn=cmd_keyed_check)
    mc = pp.add_parser("motion-check", help="B7.3's proof in the open Premiere: a package with native moves, speed or transitions imported into a new Luigi "
                                            "project, those read back against its XML, exported and compared with the master. Needs Premiere with no project open")
    mc.add_argument("package")
    mc.add_argument("--work", default="~/Claude code/luigi_b7_work/compare", help="where the project and the exports go (a luigi_* folder under ~/Claude code)")
    mc.add_argument("--aspect", default="9:16")
    mc.add_argument("--timeout", type=float, default=90, help="seconds to wait for Premiere on each call (an export waits longer) before stopping")
    mc.add_argument("--limits", help="another compare limits file")
    mc.set_defaults(fn=cmd_motion_check)
    kx = pp.add_parser("keyed-close", help="close the project the last keyed-check or motion-check left open: only that project, only when it is the one project open")
    kx.add_argument("--work", default="~/Claude code/luigi_b7_work/compare", help="the keyed-check's folder, holding its last_keyed_check.json")
    kx.add_argument("--timeout", type=float, default=60)
    kx.set_defaults(fn=cmd_keyed_close)
    tl = pp.add_parser("titles", help="B7.2: place each template title of a package in the open Luigi project, fill it from its plan, and switch the rendered reference off")
    tl.add_argument("package")
    tl.add_argument("--seq", required=True, help="the sequence the package's XML made")
    tl.add_argument("--aspect", default="9:16")
    tl.set_defaults(fn=cmd_titles)
    tb = pp.add_parser("title-build", help="B7.2: build an approved title style's template (.aep and .mogrt) in the running After Effects (LUIGI_AE=1; "
                                           "its scripting setting must be on; Luigi does not launch or quit After Effects)")
    tb.add_argument("--style", required=True, help="a style id in luigi/export/adobe/title_styles.json")
    tb.add_argument("--size", default="1080x1920", help="the frame the template is built at (the sequence it goes into)")
    tb.add_argument("--fps", type=float, default=30)
    tb.add_argument("--work", required=True, help="a scratch folder for the script and its result file (After Effects writes the result there)")
    tb.add_argument("--timeout", type=float, default=300)
    tb.add_argument("--record", action="store_true", help="record the run's After Effects rows in an aftereffects table")
    tb.set_defaults(fn=cmd_title_build)
    c = pp.add_parser("captions", help="change caption words: Luigi regenerates the SRT and the styled pages and puts them back")
    c.add_argument("package")
    c.add_argument("--aspect", required=True)
    c.add_argument("--change", action="append", required=True, metavar="OLD=NEW")
    c.add_argument("--project", required=True)
    c.add_argument("--seq", help="the Premiere sequence to update (else only the files are made)")
    c.add_argument("--rev", type=int, default=1)
    c.add_argument("--cache", default="~/Claude code/luigi_cache")
    c.set_defaults(fn=cmd_captions)

    rx = pp.add_parser("reexport", help="add a newer package's sequences to the editor's open project, beside the old ones (adds only; saves nothing), "
                                         "and write the change list")
    rx.add_argument("package", help="the new package")
    rx.add_argument("--previous", help="the package whose sequences the project already holds: for the change list")
    rx.add_argument("--project", required=True, help="the editor's .prproj; it must be the active project in Premiere")
    rx.add_argument("--work", default="~/Claude code/luigi_b7_work/reexport", help="Luigi's folder for the XML copies and the change list")
    rx.add_argument("--aspect", action="append")
    rx.add_argument("--root")
    rx.add_argument("--conformed", action="store_true")
    rx.add_argument("--plan-only", action="store_true", help="write the XML copies and the change list and print the steps; send nothing to Premiere")
    rx.add_argument("--existing", action="append", help="with --plan-only: a sequence name the project holds (repeatable)")
    rx.set_defaults(fn=cmd_reexport)

    rt = pp.add_parser("return", help="read cuts, title text, levels (and captions from an exported SRT) from a sequence and open them as a "
                                       "proposed change in the review app; what cannot be carried is listed")
    rt.add_argument("package", help="the package the sequence came from")
    rt.add_argument("--sequence", required=True, help="the Premiere sequence to read")
    rt.add_argument("--srt", help="captions exported from that sequence in Premiere (File > Export > Captions, SRT)")
    rt.add_argument("--work", default="~/Claude code/luigi_b7_work/return", help="where the return report goes")
    rt.add_argument("--dry-run", action="store_true", help="read and report, propose nothing")
    rt.add_argument("--no-project", action="store_true", help="no project store: report what was found only")
    rt.set_defaults(fn=cmd_return)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(0)

"""The tested-capabilities table (B7.1): what Luigi has actually run in one Adobe app, version, build and operating
system.

One JSON file per app, version, build and OS in `capabilities/` beside this module, written by `luigi premiere probe
--record` from real runs (probe.py). Nothing in a file is typed by hand and none is shipped for a version that was
not probed.

    tested("xml.speed", app="premiere", version="27.0.1", build="7", os="mac")      -> True only on a recorded pass
    tested("mogrt.text.write", ..., template="<sha256 of the .mogrt>")               -> per template

The rule the package build follows (B7 plan, section 3): an element is written as native or as a template only when
every operation it relies on is a recorded pass for the target app, version, build and OS (and, for a template
operation, for that very template file). Everything else fails closed: no file, another version or build, a file
that does not parse, a file whose contents name another version than its file name, or any status but "pass" all
mean the element stays a rendered layer. A newer patch version is not assumed to behave like the one before it.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

SCHEMA = "luigi.adobe.capabilities/2"
DIR = Path(__file__).parent / "capabilities"

# pass           ran in the app and did what was asked, read back from the app
# unverified     the call reported success, and the app gives a script no way to read the result back
# fail           ran, and the app did not do it (wrong value, nothing changed, a null where an object was due)
# error          the script threw, or the app did not answer (it may be showing a dialog: Luigi never answers one)
# not_run        skipped, with the reason (an earlier step failed, or something it needs is not on this machine)
# not_available  no call for it in Adobe's references; not probed
STATUSES = ("pass", "unverified", "fail", "error", "not_run", "not_available")
OBSERVED = ("pass", "unverified", "fail", "error")   # the app was asked: such a row is never replaced by "not_run"

# id -> what the operation is, in the words the docs table uses. The ids are what later code asks `tested()` about.
OPERATIONS = {
    "project.new_save_reopen": "Create a project, save it, close it and open it again",
    "project.new_leaves_others_open": "Creating a project leaves the other open projects open and untouched",
    "xml.import": "Import an FCP7 XML: sequence size, clips at their times, media online",
    "xml.keyframes.scale": "FCP7 XML keyframes on Scale arrive as native Motion keyframes with their values",
    "xml.keyframes.level": "FCP7 XML keyframes on the audio level arrive as native Volume keyframes with their values",
    "xml.keyframes.level.in_point": "FCP7 XML level keyframes on a clip that starts inside its file arrive at the same frames of the file",
    "xml.transition.dissolve": "An FCP7 XML cross dissolve arrives as a native transition",
    "xml.speed": "An FCP7 XML constant speed change arrives as native clip speed",
    "xml.speed.0_5": "Luigi's writer's speed 0.5 arrives at that speed, the same length on the timeline, starting at the written source frame and playing half as many",
    "xml.speed.2": "Luigi's writer's speed 2 arrives at that speed, the same length on the timeline, starting at the written source frame and playing twice as many",
    "xml.speed.0_4": "Luigi's writer's speed 0.4 arrives at that speed, the same length on the timeline, starting at the written source frame and playing 0.4 as many",
    "xml.keyframes.position": "FCP7 XML keyframes on Basic Motion's center arrive as native Position keyframes at the place mapping.json's encoding means",
    "xml.keyframes.rotation": "FCP7 XML keyframes on Basic Motion's rotation arrive as native Rotation keyframes, turning the way mapping.json says",
    "xml.keyframes.opacity": "FCP7 XML keyframes on the Opacity filter arrive as native Opacity keyframes with their values",
    "xml.keyframes.bezier": "FCP7 XML keys with bezier handles (mapping.json's form) arrive so the value between them follows the bezier, not a straight line",
    "xml.transition.dip_black": "An FCP7 XML Dip to Black arrives as a native transition",
    "xml.transition.dip_white": "An FCP7 XML Dip to White arrives as a native transition",
    "bridge.clip.replace_media": "One project item's media replaced through the bridge (Replace Footage): its clips play the new file at the same times, and no other clip in the project changes",
    "xml.audio.stereo.single_clip": "A stereo file as one FCP7 XML clip on one track, with no channel element, plays in stereo",
    "xml.audio.stereo.sourcetrack_only": "A stereo file as one FCP7 XML clip that carries <sourcetrack> plays in stereo",
    "xml.audio.stereo.track_type_only": "A stereo file as one FCP7 XML clip on a track marked premiereTrackType plays in stereo",
    "xml.audio.stereo.track_pair": "A stereo file as two linked FCP7 XML clips (channel 1 and 2) on a stereo track pair plays in stereo",
    "xml.audio.stereo.mono_pair_panned": "A stereo file as two linked FCP7 XML clips (channel 1 and 2) on two tracks panned hard left and right plays in stereo",
    "xml.audio.stereo.premiere_form": "The FCP7 XML Premiere itself writes for a stereo clip imports back in stereo",
    "xml.audio.stereo.track_pair.level_keys": "FCP7 XML level keyframes arrive on both clips of a stereo track pair",
    "xml.audio.stereo.mono_pair_panned.level_keys": "FCP7 XML level keyframes arrive on both clips of a hard-panned pair",
    "xml.audio.stereo.writer": "Luigi's FCP7 XML writer places a two-channel file so it plays in stereo, at the clip's level on both sides",
    "xml.audio.stereo.writer.level_keys": "level keys on both clipitems of the writer's stereo pair arrive (one stereo clip back is also right)",
    "xml.audio.stereo.writer.mono_file": "Luigi's FCP7 XML writer places a one-channel file so it plays on both sides at its own level",
    "keyframes.motion.scale": "Add and read keyframes on Motion > Scale by script",
    "keyframes.motion.position": "Add and read keyframes on Motion > Position by script",
    "keyframes.opacity": "Add and read keyframes on Opacity by script",
    "keyframes.volume.level": "Add and read keyframes on Volume > Level by script",
    "caption.track.create": "Make a native caption track from an SRT",
    "mogrt.place": "Place a Motion Graphics template (.mogrt) on a track at a time",
    "mogrt.params.list": "List the controls a placed template exposes",
    "mogrt.text.read": "Read a placed template's text",
    "mogrt.text.write": "Set a placed template's text and read the new text back",
    "mogrt.text.write_twice": "Set the text a second time and read it back (a reported fault after one write)",
    "mogrt.text.write_unicode": "Set text in accented Latin and in Devanagari and read it back",
    "mogrt.text.survives_reopen": "The text last set by script is still there after save, close and reopen",
    "mogrt.param.number.write": "Set a numeric control of a placed template",
    "mogrt.param.colour.write": "Set a colour control of a placed template",
    "mogrt.param.point.write": "Set a point control (a position) of a placed template and read it back",
    "mogrt.duration.set": "Set a placed template clip's end so it runs the frames asked, and read its length back",
    "mogrt.text.font.write": "Set the font of a placed template's text by script and read it back",
    "clip.disable": "Switch a clip off by script and read it back as off (the rendered title kept beside its template)",
    "id.clip_name": "A Luigi id in a clip's name survives save and reopen",
    "id.node_id": "A clip's own node id is the same after save and reopen",
    "id.sequence_marker": "A Luigi id in a sequence marker's comment survives save and reopen",
    "id.project_metadata": "A Luigi id in a project item's metadata survives save and reopen",
    "aecomp.import": "Import an After Effects comp by Dynamic Link",
    "caption.text.edit": "Change a caption's text by script",
    "caption.track.read": "Read a caption track's words and times by script",
    "read.clip.times": "Read each clip's times, source range, name, media and on/off back by script after a trim and a move (the script `luigi premiere return` uses)",
    "read.clip.components": "List each clip's components (Motion, Opacity, Volume and any effect) and read Motion and Opacity by that script",
    "read.volume.level": "Read a clip's Volume Level back by that script after a change by script",
    "text.native.create": "Create or edit a native Premiere text graphic (not a template) by script",
    "lumetri.lut.apply": "Apply a LUT to a clip through Lumetri by script",
    # After Effects (B7.2, PR 5): what the title template builder relies on, recorded in an aftereffects table
    "ae.script.run": "Run a Luigi script in After Effects with no click and get its result file back",
    "ae.template.build": "Build a title comp from a style's data: text, pill, controls and expressions, with no error",
    "ae.font.resolve": "The text layer's font is the style's own PostScript name when read back (not a substitute)",
    "ae.template.controls": "Add the style's controls to the Essential Graphics panel and count them back",
    "ae.project.save": "Save the comp's project (.aep) where Luigi asks, judged by the file on disk",
    "ae.mogrt.export": "Export the comp as a Motion Graphics template (.mogrt), judged by the file on disk",
    "ae.template.font_editable": "Let the editor change the font of an exposed text by script",
}
TEMPLATE_OPS = tuple(op for op in OPERATIONS if op.startswith("mogrt."))  # recorded per template file, never per app alone
AE_OPS = tuple(op for op in OPERATIONS if op.startswith("ae."))            # recorded in an aftereffects table only


def app_of(op: str) -> str:
    """The app whose table holds an operation's row."""
    return "aftereffects" if op in AE_OPS else "premiere"


def ops_for(app: str) -> list[str]:
    """The operations one app's table holds (a template's own rows included for Premiere)."""
    return [op for op in OPERATIONS if app_of(op) == app]

# What Adobe's references have no call for (read 11 Dec 2026). Recorded so the table is complete; never probed.
NOT_AVAILABLE = {
    "caption.text.edit": "no caption text or timing edit in the ExtendScript guide or the UXP 27.0 reference",
    "text.native.create": "no call to create or edit a native text graphic in either reference",
    "caption.track.read": "no read of a caption track's items in the ExtendScript guide; UXP 27.0 lists caption tracks but the bridge is CEP (decision 2)",
    "lumetri.lut.apply": "no supported call to add an effect to a clip in the ExtendScript guide (only the unsupported QE interface)",
    "ae.template.font_editable": "no script call in the After Effects scripting guide turns on font editing for an exposed text (a per-control setting in the "
                                 "Essential Graphics panel): a person sets it once per template, or the font stays fixed",
}


def os_name() -> str:
    return "win" if sys.platform == "win32" else "mac" if sys.platform == "darwin" else sys.platform


def os_version() -> str:
    return platform.mac_ver()[0] if sys.platform == "darwin" else platform.version()


def luigi_version() -> str | None:
    """The installed package's version, from its metadata (no subprocess, no git)."""
    from importlib import metadata

    try:
        return metadata.version("luigi-video-studio")
    except metadata.PackageNotFoundError:
        return None


def source_commit(start: str | Path | None = None) -> str | None:
    """The commit this code is checked out at, read from the .git files (no subprocess); None when the package is
    installed without a checkout. It goes into a recorded table: the package version alone does not say which code ran."""
    try:
        here = Path(start) if start else Path(__file__).resolve()
        dot = next((d / ".git" for d in [here, *here.parents] if (d / ".git").exists()), None)
        if dot is None:
            return None
        if dot.is_file():  # a worktree: "gitdir: <path>"
            dot = Path(dot.read_text(encoding="utf-8").split(":", 1)[1].strip())
        head = (dot / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head[:40] if re.fullmatch(r"[0-9a-f]{40}", head) else None
        ref = head.split(":", 1)[1].strip()
        common = dot / (dot / "commondir").read_text(encoding="utf-8").strip() if (dot / "commondir").is_file() else dot
        for base in (dot, common):
            if (base / ref).is_file():
                sha = (base / ref).read_text(encoding="utf-8").strip()
                return sha if re.fullmatch(r"[0-9a-f]{40}", sha) else None
        for line in (common / "packed-refs").read_text(encoding="utf-8").splitlines() if (common / "packed-refs").is_file() else []:
            if line.endswith(" " + ref) and re.fullmatch(r"[0-9a-f]{40}", line.split(" ", 1)[0]):
                return line.split(" ", 1)[0]
    except (OSError, IndexError, ValueError):
        pass
    return None


_HOME_RE = re.compile(r"(?:/Users|/home|[A-Za-z]:[\\/]+Users)[\\/]")   # a user's home, on any machine
# A local path, as far as the quote that closes it or the end of the text (a folder name may hold spaces):
#   a POSIX path of two or more names under a known root ("/tmp/x", not a bare "/tmp" or "/data" in a sentence);
#   any other POSIX path only when it ends in a file name with a known file extension, so a control's name
#     ("/Motion/Scale", "/Text/Font.size") and an API route ("/v1/api/2.0") are left alone;
#   ~/..., ~name/..., ./..., ../..., $HOME/..., ${HOME}/..., %USERPROFILE%\...; a drive letter; a UNC share;
#   a URL with a path in any scheme but http and https (file://, smb://, afp://: a share or a local file).
# The first folder name starts right after the slash, so text written with spaced slashes ("a / b / c") is not a
# path. Web addresses (http://, https://) are set aside first and never touched.
_REST = r"[^'\"\n]*"
_ROOTS = "Users|home|Volumes|private|tmp|var|opt|usr|etc|Applications|Library|System|mnt|media|srv|root|net|data"
_EXTS = ("prproj|mogrt|aep|aepx|json|xml|fcpxml|otio|mov|mp4|m4v|mxf|wav|aif|aiff|mp3|m4a|srt|vtt|png|jpg|jpeg|tif|tiff|psd|ai|gif|webp|txt|log|md|csv|"
         "jsx|jsxbin|js|py|sh|cube|epr|plist|app|zip|html|pdf|ttf|otf|ttc|sparseimage|dmg")
_ABS_RE = re.compile(
    r"(?:^|(?<=[\s'\"(\[=:,]))(?:"
    r"(?!https?://)[A-Za-z][0-9A-Za-z+.-]*://[^\s'\"/]*/" + _REST +
    r"|(?:~[0-9A-Za-z._-]*|\.{1,2}|\$\{?[A-Za-z_]+\}?|%[A-Za-z_]+%)[\\/]" + _REST +
    r"|[A-Za-z]:[\\/]" + _REST +
    r"|(?:\\\\|//)[^\s'\"\\/]+[\\/]" + _REST +
    r"|/(?:" + _ROOTS + r")/[^\s'\"/]" + _REST +
    r"|/[^\s'\"\\/][^'\"\n\\/]*(?:/[^'\"\n/]*)*?/[^'\"\n/]*\.(?:" + _EXTS + r")(?![0-9A-Za-z])"
    r")", re.I)
_URL_RE = re.compile(r"(?<![0-9A-Za-z+.-])https?://[^\s'\"]+", re.I)
_HOME_ONLY_RE = re.compile(r"(?:[A-Za-z][0-9A-Za-z+.-]*://[^/]*)?(?:/Users|/home|[A-Za-z]:[\\/]+Users)[\\/]+[^\\/]+[\\/]*", re.I)  # the last name is the user's
_LONG_RE = re.compile(r"\\\\\?\\(UNC\\)?")  # the Windows long-path prefix, taken off first: \\?\C:\x reads as C:\x, \\?\UNC\s\x as \\s\x


def _short(text: str) -> str:
    return _LONG_RE.sub(lambda m: "\\\\" if m.group(1) else "", text)


def _parts(text: str) -> list[tuple[bool, str]]:
    """The text cut into (is a web address, piece): web addresses are never read as paths."""
    out, at = [], 0
    for m in _URL_RE.finditer(text):
        out += [(False, text[at:m.start()]), (True, m.group(0))]
        at = m.end()
    return out + [(False, text[at:])]


def _local_names() -> list[str]:
    import getpass
    out = []
    for get in (lambda: str(Path.home()), lambda: Path.home().name, getpass.getuser):
        try:
            v = get()
        except (OSError, KeyError, RuntimeError):  # no home or no user name: nothing to look for
            continue
        if v and len(v) >= 3 and v not in out:
            out.append(v)
    return out


def _names_re() -> re.Pattern | None:
    names = [re.escape(n) for n in _local_names()]
    return re.compile(r"(?<![0-9A-Za-z_])(?:" + "|".join(names) + r")(?![0-9A-Za-z_])", re.I) if names else None


def _has_path(text: str) -> bool:
    return any(not url and (_HOME_RE.search(t) or _ABS_RE.search(t)) for url, t in _parts(_short(text)))


def _has_local(text: str) -> bool:
    """Does this text name a local path or this machine's user (as a whole word)?"""
    n = _names_re()
    return _has_path(text) or bool(n and n.search(text))


def _scrub(s: str) -> str:
    def one(t: str) -> str:
        t = _ABS_RE.sub(lambda m: "<home>" if _HOME_ONLY_RE.fullmatch(m.group(0)) else "<path>/" + re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1], t)
        return _HOME_RE.sub("<home>/", t)
    s = "".join(t if url else one(t) for url, t in _parts(_short(s)))
    n = _names_re()
    return n.sub("<user>", s) if n else s


def _strings(v, keys: bool = True):
    """Every string in a JSON value, dict keys included."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)
    elif isinstance(v, dict):
        for k, x in v.items():
            if keys:
                yield str(k)
            yield from _strings(x)


def public(doc: dict) -> dict:
    """The document as it may go into the repo: a recorded table is package data and ships with every install, so
    it carries nothing about the machine it was made on. Only free text is touched: a row's `detail` and a
    template's `name` have a path cut down to its file name, and notes that name a local path or the user are
    dropped (they stay in the run's own last_probe.json). Structural values (statuses, the key, ids, times) are
    never rewritten; `save` refuses a document that still holds a path anywhere else."""
    def rows(ops):
        if not isinstance(ops, dict):
            return ops
        return {op: ({**r, "detail": _scrub(r["detail"])} if isinstance(r, dict) and isinstance(r.get("detail"), str) else r) for op, r in ops.items()}
    out = dict(doc)
    out["operations"] = rows(doc.get("operations"))
    tpl = doc.get("templates")
    if isinstance(tpl, dict):
        out["templates"] = {sha: ({**t, "operations": rows(t.get("operations")), **({"name": _scrub(t["name"])} if isinstance(t.get("name"), str) else {})}
                                  if isinstance(t, dict) else t) for sha, t in tpl.items()}
    out["notes"] = [n for n in (doc.get("notes") or []) if isinstance(n, str) and not _has_local(n)]
    return out


_WORDS = {"mac", "win", "premiere", "aftereffects", "probe", "reference", "docs", "pass", "unverified", "fail", "error", "not_run", "not_available",
          "cep-extendscript", "uxp"}


_FIELDS = {"schema", "app", "version", "build", "os", "os_version", "bridge", "probed_at", "probe_commit", "luigi", "notes", "operations", "templates",
           "status", "detail", "source", "name", "stopped"}


def leaks(doc) -> list[str]:
    """Strings left in a document (values and keys) that hold a local path or this machine's user name, wherever
    they sit: what `save` will not write."""
    n = _names_re()

    def values(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, (list, dict)):
            for x in (v.values() if isinstance(v, dict) else v):
                yield from values(x)
    # the user's name as a whole word in any value, unless the value is exactly one of the table's own words (a user
    # may be called "mac" or "pass": the os and a status are not their name)
    def keys(v):
        if isinstance(v, dict):
            for k, x in v.items():
                yield str(k)
                yield from keys(x)
        elif isinstance(v, list):
            for x in v:
                yield from keys(x)
    named = [s for s in values(doc) if n.search(s) and s not in _WORDS and s not in OPERATIONS] if n else []
    named += [k for k in keys(doc) if n.search(k) and k not in _FIELDS and k not in OPERATIONS] if n else []
    return [s[:80] for s in _strings(doc) if _has_path(s)] + [s[:80] for s in named]


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _key(doc: dict) -> tuple:
    return (doc.get("app"), doc.get("version"), doc.get("build"), doc.get("os"))


def file_name(app: str, version: str, build: str | None, os: str) -> str:
    """The file for one key. Several keys can share a sanitised name ("27.0.1 (Beta)", "27.0.1_Beta_"); that is why
    `load` compares the key written inside the file with the key asked for, and `save` never writes over a file
    that holds another key."""
    def part(s):
        return re.sub(r"[^0-9A-Za-z.]+", "_", str(s))
    return f"{part(app)}-{part(version)}-b{part(build) if build not in (None, '') else 'none'}-{part(os)}.json"


def record(app: str, version: str, build: str | None, results: dict[str, dict], *, bridge: str = "cep-extendscript",
           notes: list[str] | None = None, os: str | None = None, template: dict | None = None, stopped: str | None = None,
           commit: str | None = None) -> dict:
    """The capabilities document for one probe run. `results` maps operation id to {"status", "detail", ...}.
    Template operations (mogrt.*) go under `templates[<sha256 of the file>]`, and need `template` = {"sha256", "name"}."""
    if not version or str(version) in ("None", "null", "undefined"):
        raise ValueError("the app did not report its version: nothing is recorded for an unknown version")
    if not app:
        raise ValueError("no app")
    ops, tops = {}, {}
    now = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    for op, why in NOT_AVAILABLE.items():
        if app_of(op) == str(app):
            ops[op] = {"status": "not_available", "detail": why, "source": "reference"}
    for op, r in results.items():
        if op not in OPERATIONS:
            raise ValueError(f"unknown operation {op}")
        if app_of(op) != str(app):
            raise ValueError(f"{op} is recorded in a {app_of(op)} table, not a {app} one")
        if r.get("status") not in STATUSES:
            raise ValueError(f"{op}: status {r.get('status')!r} is not one of {STATUSES}")
        (tops if op in TEMPLATE_OPS else ops)[op] = {"source": "probe", "probed_at": now, **r}  # each row says when it was seen
    doc = {"schema": SCHEMA, "app": str(app), "version": str(version), "build": None if build in (None, "") else str(build),
           "os": os or os_name(), "os_version": os_version(), "bridge": bridge,
           "probed_at": now, "luigi_version": luigi_version(), "probe_commit": commit or source_commit(),
           "stopped": stopped, "operations": {k: ops[k] for k in OPERATIONS if k in ops}, "templates": {}, "notes": list(notes or [])}
    if tops:
        if not template or not re.fullmatch(r"[0-9a-f]{64}", str(template.get("sha256", ""))):
            raise ValueError("template operations need the template file's sha256")
        doc["templates"][template["sha256"]] = {"name": template.get("name"), "operations": {k: tops[k] for k in OPERATIONS if k in tops}}
    return doc


def check(doc) -> list[str]:
    """Problems with a capabilities document (empty when it is well formed). Never raises, whatever it is given."""
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    out = []
    if doc.get("schema") != SCHEMA:
        out.append(f"schema is {doc.get('schema')!r}, not {SCHEMA}")
    for k in ("app", "version", "os", "probed_at"):
        if not isinstance(doc.get(k), str) or not doc.get(k) or doc.get(k) in ("None", "null", "undefined"):
            out.append(f"no {k}")
    if "build" not in doc or (doc["build"] is not None and (not isinstance(doc["build"], str) or not doc["build"])):
        out.append("no build (it must be there: text, or null when the app reported none)")
    if not isinstance(doc.get("bridge"), str) or not doc.get("bridge"):
        out.append("no bridge")
    if doc.get("probe_commit") is not None and not (isinstance(doc["probe_commit"], str) and re.fullmatch(r"[0-9a-f]{7,40}", doc["probe_commit"])):
        out.append("probe_commit is not a commit id")

    def rows(ops, where, allowed):
        if not isinstance(ops, dict):
            out.append(f"{where}: operations is not an object")
            return
        for op, r in ops.items():
            if op not in allowed:
                out.append(f"{where}: {op} does not belong here")
            if not isinstance(r, dict) or r.get("status") not in STATUSES:
                out.append(f"{where}: {op}: bad status")
            elif r["status"] in OBSERVED and r.get("source") != "probe":
                out.append(f"{where}: {op}: a {r['status']} must come from a probe run")
            elif r["status"] in OBSERVED and (not isinstance(r.get("probed_at"), str) or not r.get("probed_at")):
                out.append(f"{where}: {op}: a {r['status']} with no probed_at")

    late = _future(doc)
    if late:  # a time ahead of the clock would win every later merge; a table that holds one is not believed either
        out.append(f"probed_at is later than now ({', '.join(late[:4])})")
    rows(doc.get("operations"), "operations", [op for op in ops_for(str(doc.get("app"))) if op not in TEMPLATE_OPS])
    tpl = doc.get("templates", {})
    if not isinstance(tpl, dict):
        out.append("templates is not an object")
    else:
        for sha, t in tpl.items():
            if not re.fullmatch(r"[0-9a-f]{64}", str(sha)) or not isinstance(t, dict):
                out.append(f"template {str(sha)[:12]}: not keyed by a sha256")
            else:
                rows(t.get("operations"), f"template {sha[:12]}", TEMPLATE_OPS)
    return out


def _read(p: Path) -> tuple[dict | None, list[str]]:
    """A file's document and what is wrong with it. A file that cannot be read or parsed is a problem, never a crash."""
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return None, [f"cannot be read as JSON ({type(e).__name__})"]
    bad = check(doc)
    if not bad and p.name != file_name(*_key(doc)):
        bad.append(f"is named for another app, version, build or OS than it records ({doc.get('app')} {doc.get('version')} build {doc.get('build')} on {doc.get('os')})")
    return (doc if not bad else None), bad


def load(app: str, version: str, build: str | None, os: str | None = None, folder: str | Path | None = None) -> dict | None:
    """The recorded table for exactly this app, version, build and OS, or None. No nearest-version fallback, and a
    file is believed only when the key written inside it is the key asked for."""
    os = os or os_name()
    build = None if build in (None, "") else str(build)
    p = (Path(folder) if folder else DIR) / file_name(app, version, build, os)
    if not p.is_file():
        return None
    doc, _bad = _read(p)
    if doc is None or _key(doc) != (str(app), str(version), build, os):
        return None
    return doc


def all_tables(folder: str | Path | None = None) -> list[dict]:
    return [d for d, _ in _scan(folder) if d is not None]


def invalid_tables(folder: str | Path | None = None) -> list[tuple[str, list[str]]]:
    """Files in the folder that are not believed, with why: shown by `luigi premiere capabilities`."""
    return [(name, bad) for (d, (name, bad)) in _scan(folder) if d is None]


def _scan(folder):
    folder = Path(folder) if folder else DIR
    out = []
    for p in sorted(folder.glob("*.json")) if folder.is_dir() else []:
        doc, bad = _read(p)
        out.append((doc, (p.name, bad)))
    return out


def tested(op: str, *, app: str, version: str, build: str | None, os: str | None = None, template: str | None = None,
           folder: str | Path | None = None) -> bool:
    """True only when `op` is a recorded pass for exactly this app, version, build and OS; and, for a template
    operation, for the template file with this sha256."""
    if op not in OPERATIONS:
        raise ValueError(f"unknown operation {op}")
    doc = load(app, version, build, os, folder)
    if not doc:
        return False
    if op in TEMPLATE_OPS:
        rows = ((doc.get("templates") or {}).get(template or "") or {}).get("operations") or {}
    else:
        rows = doc.get("operations") or {}
    return (rows.get(op) or {}).get("status") == "pass"


def untested(ops: list[str], **key) -> list[str]:
    """Which of `ops` are not a recorded pass: an element that relies on any of them stays a rendered layer."""
    return [op for op in ops if not tested(op, **key)]


_TEMPLATE_CHAIN = {  # each template operation and the one it was probed directly on top of
    "mogrt.params.list": "mogrt.place", "mogrt.text.read": "mogrt.params.list", "mogrt.param.number.write": "mogrt.params.list",
    "mogrt.param.colour.write": "mogrt.params.list", "mogrt.text.write": "mogrt.text.read", "mogrt.text.write_twice": "mogrt.text.write",
    "mogrt.text.write_unicode": "mogrt.text.write", "mogrt.text.survives_reopen": "mogrt.text.write",
    "mogrt.param.point.write": "mogrt.params.list", "mogrt.duration.set": "mogrt.place", "mogrt.text.font.write": "mogrt.text.write",
}
_AE_CHAIN = {  # each After Effects operation and the one it runs on top of
    "ae.template.build": "ae.script.run", "ae.font.resolve": "ae.template.build", "ae.template.controls": "ae.template.build",
    "ae.project.save": "ae.template.controls", "ae.mogrt.export": "ae.project.save",
}


def requires(op: str) -> list[str]:
    """Every operation `op` was probed on top of, all the way down: when one of them later fails, what was seen of
    `op` before no longer stands. (A template operation's prerequisites are the ones for the same template.)"""
    if op.startswith("project.") or op in NOT_AVAILABLE:
        return []
    if op in AE_OPS:
        need, at = [], op
        while at in _AE_CHAIN:
            at = _AE_CHAIN[at]
            need.append(at)
        return list(reversed(need))
    if op == "xml.import":
        return []  # the project is made before it; a run where that fails is stopped, and a stopped run is never recorded
    need = ["xml.import"]
    chain, at = [], op
    while at in _TEMPLATE_CHAIN:
        at = _TEMPLATE_CHAIN[at]
        chain.append(at)
    need += reversed(chain)
    if op.startswith("id.") or op.endswith(".survives_reopen"):
        need.append("project.new_save_reopen")
    return need


def _when(r: dict | None) -> _dt.datetime:
    """A row's time, always with a time zone so any two can be compared: a time written without one is taken as
    this machine's local time, and a row with no readable time is older than any run."""
    try:
        t = _dt.datetime.fromisoformat((r or {}).get("probed_at") or "")
    except (TypeError, ValueError):
        return _dt.datetime.min.replace(tzinfo=_dt.UTC)
    return t if t.tzinfo else t.astimezone()


def _future(doc: dict, slack_s: int = 300) -> list[str]:
    """Where a document carries a probed_at later than now (five minutes of clock difference allowed)."""
    limit = _dt.datetime.now(_dt.UTC) + _dt.timedelta(seconds=slack_s)
    out = ["the run" for _ in [0] if doc.get("probed_at") and _when(doc) > limit]
    groups = [doc.get("operations")] + [t.get("operations") for t in (doc.get("templates") or {}).values() if isinstance(t, dict)]
    for ops in groups:
        out += [op for op, r in (ops if isinstance(ops, dict) else {}).items() if isinstance(r, dict) and r.get("probed_at") and _when(r) > limit]
    return out


def _merge_rows(old: dict, new: dict) -> dict:
    out = dict(old)
    for op, r in new.items():
        was = old.get(op)
        if was and was.get("status") in OBSERVED and r.get("status") not in OBSERVED:
            continue  # "not run this time" never replaces what the app was seen to do
        if was and was.get("source") == "probe" and _when(r) < _when(was):
            continue  # an older run laid over a newer table (probe-record of an old file) never replaces what was seen since
        out[op] = r
    return {k: out[k] for k in OPERATIONS if k in out}


def _drop_stale(rows: dict, base: dict) -> dict:
    """A pass (or unverified) seen before one of its prerequisites failed in a newer run is no longer a pass: it
    becomes not_run, saying why. `base` holds the rows the prerequisites are looked up in besides `rows` itself."""
    out = {}
    for op, r in rows.items():
        out[op] = r
        if r.get("status") not in ("pass", "unverified"):
            continue
        for need in requires(op):
            n = rows.get(need) or base.get(need)
            if n and n.get("status") in ("fail", "error") and _when(n) > _when(r):
                out[op] = {"status": "not_run", "source": "probe", "probed_at": n.get("probed_at"),
                           "detail": f"stale: was {r['status']} on {str(r.get('probed_at'))[:10]}; {need} has since been seen to {n['status']}"}
                break
    return out


def merge(old: dict, new: dict) -> dict:
    """`new` laid over `old` (same key), row by row: a later observation replaces an earlier one, a row not run this
    time keeps what was recorded, each template keeps its own rows, and an earlier pass does not outlive a newer
    failure of something it was probed on top of."""
    out = dict(new if _when(new) >= _when(old) else old)  # the header (when, which commit, which OS build) is the newer run's
    ops = _drop_stale(_merge_rows(old.get("operations") or {}, new.get("operations") or {}), {})
    out["operations"] = ops
    tpl = {k: dict(v) for k, v in (old.get("templates") or {}).items()}
    for sha, t in (new.get("templates") or {}).items():
        was = tpl.get(sha) or {}
        tpl[sha] = {"name": t.get("name") or was.get("name"), "operations": _merge_rows(was.get("operations") or {}, t.get("operations") or {})}
    out["templates"] = {sha: {**t, "operations": _drop_stale(t.get("operations") or {}, ops)} for sha, t in tpl.items()}
    out["notes"] = list(out.get("notes") or [])
    return out


def save(doc: dict, folder: str | Path | None = None) -> Path:
    """Record a run in the table for its key, merged into what is there. Refuses a run that stopped part-way, a
    malformed document, and writing over a file that holds another key or cannot be read."""
    bad = check(doc)
    if bad:
        raise ValueError("; ".join(bad))
    if doc.get("stopped"):
        raise ValueError(f"the probe stopped ({doc['stopped']}): a run that did not finish is not recorded")
    folder = Path(folder) if folder else DIR
    p = folder / file_name(*_key(doc))
    if p.is_file():
        old, why = _read(p)
        if old is None:
            raise ValueError(f"{p.name} is already there and is not a valid table ({'; '.join(why)}): move it away first")
        if _key(old) != _key(doc):
            raise ValueError(f"{p.name} holds {old.get('app')} {old.get('version')} build {old.get('build')}, not this run's {doc.get('version')} build {doc.get('build')}")
        doc = merge(old, doc)
    doc = public(doc)  # nothing of this machine goes into the repo: not from this run, and not from what was there before
    bad = check(doc) + [f"a local path is still in the table: {x}" for x in leaks(doc)]
    if bad:  # checked again on exactly what is about to be written
        raise ValueError("not written: " + "; ".join(bad))
    folder.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def table(doc: dict) -> str:
    """The table as Markdown, for the docs and the terminal. Reads every field defensively: it must not raise."""
    head = f"{str(doc.get('app') or '?').title()} {doc.get('version') or '?'}" + (f" (build {doc['build']})" if doc.get("build") else " (build not reported)") + \
        f" on {doc.get('os') or '?'} {doc.get('os_version') or ''}".rstrip() + f", through {doc.get('bridge') or '?'}, probed {str(doc.get('probed_at') or '?')[:10]}"
    if doc.get("probe_commit"):
        head += f", by the probe at commit {str(doc['probe_commit'])[:7]}"
    if doc.get("stopped"):
        head += f". STOPPED: {doc['stopped']}"

    def rows(ops):
        out = ["| Operation | Result | Detail |", "|---|---|---|"]
        for op, r in (ops if isinstance(ops, dict) else {}).items():
            r = r if isinstance(r, dict) else {"status": "?", "detail": f"not a row: {str(r)[:60]}"}
            detail = str(r.get("detail") or "").replace("|", "/").replace("\n", " ")
            out.append(f"| {OPERATIONS.get(op, op)} (`{op}`) | {str(r.get('status') or '?').replace('_', ' ')} | {detail} |")
        return "\n".join(out)

    text = head + "\n\n" + rows(doc.get("operations")) + "\n"
    tpl = doc.get("templates")
    for sha, t in (tpl if isinstance(tpl, dict) else {}).items():
        t = t if isinstance(t, dict) else {}
        text += f"\nTemplate {t.get('name') or '?'} (sha256 {str(sha)[:12]})\n\n" + rows(t.get("operations")) + "\n"
    return text

"""Title templates (B7.2, PR 5): a title in an approved style goes to Premiere as a Motion Graphics template an editor
changes in Premiere's own panel, with the rendered title beside it, switched off, as the reference.

Three parts, none of which runs After Effects or Premiere by itself:

    builder     `builder_jsx(style)`: the After Effects script that makes one comp from a style's data (text, pill,
                controls, entrance), saves its project (.aep) and exports its template (.mogrt). aftereffects.py runs
                it, only where After Effects scripting is allowed (decision 3 of the B7 plan)
    store       the built templates, one folder per style and frame size: <store>/<style>/<w>x<h>/<style>.mogrt, .aep
                and build.json (the sha256 of each, the style's data hash, the After Effects version). A template is
                used only while its style's data is unchanged since it was built
    fill plan   `fill_plan(...)`: per title, where the template goes (track, first frame, length), what each control
                is set to (text, text colour, pill colour, size, position; the font only where the table proves it),
                and which rendered clip is switched off once the template is placed and filled. `place_jsx(plan)` is
                the Premiere script that carries it out through the bridge

Which styles get a template is data (title_styles.json, decision 6). A title is placed as a template only when every
row it relies on is a recorded pass in a Premiere table, for the very template file (`unproven`); otherwise it stays
the rendered layer it always was, and the package says why. The rows are the same pattern as keyed music (PR 3).
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from fractions import Fraction
from pathlib import Path

from . import capability as C
from . import jsx as J

STYLES_FILE = Path(__file__).parent / "title_styles.json"
BUILDER = "luigi.title-template/1"   # the builder's own version: a template built by another builder is rebuilt
# The type engine's defaults for a title (luigi/edit/caps/typeset.py: Renderer.title and Type.check): a title that
# leaves a field out is drawn with these, so it matches a style on them
TITLE_DEFAULTS = {"style": "pill", "font": "body_bold", "size": 60}
KINDS = ("text", "colour", "number", "point")
ROW_OF_KIND = {"colour": "mogrt.param.colour.write", "number": "mogrt.param.number.write", "point": "mogrt.param.point.write"}
POINT_UNITS = ("fraction", "pixels")   # how a template's point control reads in Premiere: recorded by the probe, per template
CONTROL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]{0,39}")   # a control name goes into After Effects expressions and Premiere lookups


def type_params(tp: dict | None = None) -> dict:
    """The job's type parameters as the type engine reads them: its defaults with the job's own on top."""
    from ...edit.caps import typeset as TS

    return dict(TS.Type.defaults, **(tp or {}))


# ---------------------------------------------------------------- styles (data)
def styles(path: str | os.PathLike | None = None) -> dict:
    doc = json.loads(Path(path or STYLES_FILE).read_text(encoding="utf-8"))
    bad = check_styles(doc)
    if bad:
        raise ValueError("title styles: " + "; ".join(bad))
    return doc


def check_styles(doc) -> list[str]:
    """What is wrong with a styles document (empty when it is well formed). Never raises."""
    if not isinstance(doc, dict) or not isinstance(doc.get("styles"), dict):
        return ["not an object with styles"]
    out = []
    for sid, st in doc["styles"].items():
        if not re.fullmatch(r"[a-z0-9_]{1,40}", str(sid)):
            out.append(f"{sid}: a style id is 1 to 40 of a-z, 0-9 and _")
        if not isinstance(st, dict):
            out.append(f"{sid}: not an object")
            continue
        lk, ctl, m = st.get("look"), st.get("controls"), st.get("matches")
        if not isinstance(m, dict) or not m:
            out.append(f"{sid}: matches names the title fields it is chosen on")
        if not isinstance(lk, dict) or not all(isinstance(lk.get(k), str) and lk.get(k) for k in ("family", "postscript", "font_file", "text_colour", "fill")):
            out.append(f"{sid}: look needs family, postscript, font_file, text_colour and fill")
        elif not all(re.fullmatch(r"#[0-9A-Fa-f]{6}", lk[k]) for k in ("text_colour", "fill")):
            out.append(f"{sid}: colours are #RRGGBB")
        if isinstance(lk, dict) and not (isinstance(lk.get("size"), (int, float)) and 8 <= lk["size"] <= 400):
            out.append(f"{sid}: look.size is px on a 1080-wide frame, 8 to 400")
        if isinstance(lk, dict) and not (isinstance(lk.get("stroke"), int) and 0 <= lk["stroke"] <= 40):
            out.append(f"{sid}: look.stroke is the type engine's stroke in px on a 1080-wide frame, 0 to 40 (it sets the pill's height)")
        if not isinstance(ctl, dict) or "text" not in ctl:
            out.append(f"{sid}: controls must expose the text")
        else:
            for k, c in ctl.items():
                if not isinstance(c, dict) or c.get("kind") not in KINDS or not isinstance(c.get("name"), str) or not c["name"].strip():
                    out.append(f"{sid}: control {k} needs a name and a kind ({', '.join(KINDS)})")
                elif not CONTROL_NAME.fullmatch(c["name"]):
                    out.append(f"{sid}: control {k}'s name {c['name']!r} is 1 to 40 of letters, digits, space, _ and -, starting with a letter or digit")
            names = [c.get("name") for c in ctl.values() if isinstance(c, dict)]
            if len(set(names)) != len(names):
                out.append(f"{sid}: two controls share a name (Premiere finds a control by its name)")
    chosen = (doc.get("decision") or {}).get("chosen", [])
    out += [f"decision names {c}, which is not a style" for c in chosen if c not in doc["styles"]]
    return out


def style_sha(style: dict) -> str:
    """The hash of a style's data: a template built from other data is not this style's template."""
    return hashlib.sha256(json.dumps(style, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def style_for(title: dict, doc: dict | None = None) -> str | None:
    """The approved style a title is drawn in, or None (it stays rendered). A field the title leaves out is the type
    engine's default. A title with a field the style does not cover is still that style: colour, size and place are
    controls the fill plan sets."""
    doc = doc or styles()
    for sid, st in doc["styles"].items():
        if st.get("approved") and all(title.get(k, TITLE_DEFAULTS.get(k)) == v for k, v in st["matches"].items()):
            return sid
    return None


def uncovered(style: dict, text: str) -> list[str]:
    """The characters of `text` the style's font has no glyph for (Montserrat has no Hebrew, Arabic or Devanagari):
    the template would draw them in a substitute font, so such a title stays rendered."""
    from ...edit.text import fonts as F
    from ...media.typekit import builtin_dir

    have = F.cmap(str(builtin_dir() / style["look"]["font_file"]))
    return sorted({ch for ch in str(text) if not ch.isspace() and ord(ch) not in have})


def unfit(title: dict, style: dict, tp: dict | None = None) -> str | None:
    """Why this title, drawn with the job's type parameters, is not what the style's template draws; None when it is.
    The template carries the style's stroke (which sets the pill's height) and shadow; the job's colours, size and place
    are controls the fill plan sets. A text the style's font does not cover stays rendered."""
    p, lk = type_params(tp), style["look"]
    miss = uncovered(style, title.get("text", ""))
    if miss:
        return f"the {lk['family']} font has no glyph for {''.join(miss[:12])!r}: the template would substitute another font"
    if int(p.get("stroke", lk["stroke"])) != int(lk["stroke"]):
        return f"the job's type stroke is {p.get('stroke')}, the template's is {lk['stroke']} (it sets the pill's height)"
    want = float((lk.get("shadow") or {}).get("opacity", 0.0))
    if abs(float(p.get("shadow", want)) - want) > 1e-6:
        return f"the job's title shadow is {p.get('shadow')}, the template's is {want}"
    return None


# ---------------------------------------------------------------- the store of built templates
def store_dir() -> Path:
    """Where built templates live: LUIGI_TITLE_TEMPLATES, else beside this module (package data, like the tables)."""
    env = os.environ.get("LUIGI_TITLE_TEMPLATES")
    return Path(env).expanduser() if env else Path(__file__).parent / "title_templates"


def _sha(p: Path) -> str:
    return C.sha256_file(p)


def build_dir(style_id: str, w: int, h: int, store: str | os.PathLike | None = None) -> Path:
    """One build per style and frame size: 9:16, 4:5 and 1:1, and each width, have their own template."""
    return Path(store or store_dir()) / style_id / f"{int(w)}x{int(h)}"


def built(style_id: str, style: dict, w: int, h: int, store: str | os.PathLike | None = None) -> tuple[dict | None, str]:
    """(the build record, "") for a style's template at this frame size that is built, intact and made from the
    style's current data; else (None, why). The record: {"style", "style_sha256", "builder", "mogrt", "aep",
    "mogrt_sha256", "aep_sha256", "aftereffects", "size", "fps"}; `mogrt` and `aep` are absolute paths here."""
    d = build_dir(style_id, w, h, store)
    f = d / "build.json"
    if not f.is_file():
        return None, f"no template is built for {style_id} at {int(w)}x{int(h)} (After Effects has not run the builder for it)"
    try:
        rec = json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, f"the build record of {style_id} cannot be read"
    if not isinstance(rec, dict) or rec.get("builder") != BUILDER:
        return None, f"the template of {style_id} was built by another builder ({rec.get('builder') if isinstance(rec, dict) else '?'}); build it again"
    if rec.get("style_sha256") != style_sha(style):
        return None, f"the style {style_id} has changed since its template was built; build it again"
    if list(rec.get("size") or []) != [int(w), int(h)]:
        return None, f"the {style_id} build in {d.name} says it is {rec.get('size')}; build it again"
    out = dict(rec)
    for k in ("mogrt", "aep"):
        p = d / str(rec.get(k) or "")
        if not rec.get(k) or not p.is_file():
            return None, f"the {k} of {style_id} is not in the store"
        if _sha(p) != rec.get(f"{k}_sha256"):
            return None, f"the {k} of {style_id} is not the file that was built (its sha256 differs)"
        out[k] = str(p)
    return out, ""


def store_digest(store: str | os.PathLike | None = None) -> str:
    """A hash over the styles data, the licences table (it decides whether a font travels), and every build in the
    store, its record and its template's bytes: part of deliver's cache key when templates are asked, so a new build,
    a template changed in place, a changed style or licence makes a new package."""
    from ...edit import licences as L

    h = hashlib.sha256(STYLES_FILE.read_bytes())
    lic = Path(getattr(L, "PATH", Path(L.__file__).parent / "licences.json"))
    h.update(lic.read_bytes() if lic.is_file() else b"")
    d = Path(store or store_dir())
    for f in sorted(d.glob("*/*/build.json")) if d.is_dir() else []:
        h.update(f.parent.relative_to(d).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
        for g in sorted(f.parent.glob("*.mogrt")):
            h.update(g.name.encode() + b"\0" + g.read_bytes() + b"\0")
    return h.hexdigest()[:20]


def font_for_template(template_sha: str, store: str | os.PathLike | None = None) -> str | None:
    """The PostScript name of the style a built template was made from (found by the template's sha256 in the store):
    what the probe sets when it proves the font row on that template."""
    d = Path(store or store_dir())
    doc = styles()
    for f in sorted(d.glob("*/*/build.json")) if d.is_dir() else []:
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        st = doc["styles"].get(rec.get("style")) if isinstance(rec, dict) else None
        if st and rec.get("mogrt_sha256") == template_sha:
            return st["look"]["postscript"]
    return None


# ---------------------------------------------------------------- the rows a template title relies on
def rows(style: dict, text: str, font: bool = False) -> tuple[list[str], list[str]]:
    """(Premiere rows, template rows) a title placed as this style's template relies on. The reference clip arrives
    by the XML and is switched off by script; the template is placed, its length set, its text and every exposed
    control set, and the text must survive a reopen. Text beyond ASCII needs the unicode row. The font only when
    the fill plan sets it."""
    kinds = sorted({c["kind"] for c in style["controls"].values() if c["kind"] != "text"})
    tpl = ["mogrt.place", "mogrt.params.list", "mogrt.duration.set", "mogrt.text.write", "mogrt.text.survives_reopen"]
    tpl += ["mogrt.text.write_unicode"] if any(ord(ch) > 127 for ch in text) else []
    tpl += [ROW_OF_KIND[k] for k in kinds]
    tpl += ["mogrt.text.font.write"] if font else []
    return ["xml.import", "clip.disable"], tpl


def unproven(premiere_rows: list[str], template_rows: list[str], template_sha: str, folder: str | os.PathLike | None = None) -> list[str]:
    """The rows no recorded Premiere table holds as a pass together, the template rows for this very template file:
    [] when one table proves them all, else what the best table lacks (every row when there is none). Preflight
    still checks the Premiere a package opens on."""
    best = list(premiere_rows) + list(template_rows)
    for doc in C.all_tables(folder):
        if doc.get("app") != "premiere":
            continue
        ops = doc.get("operations") or {}
        tops = (((doc.get("templates") or {}).get(template_sha) or {}).get("operations")) or {}
        miss = [r for r in premiere_rows if (ops.get(r) or {}).get("status") != "pass"] + \
               [r for r in template_rows if (tops.get(r) or {}).get("status") != "pass"
                or (r == "mogrt.param.point.write" and (tops.get(r) or {}).get("unit") not in POINT_UNITS)]  # a point with no unit is not proven
        if len(miss) < len(best):
            best = miss
    return best


def _trow(doc: dict, template_sha: str, op: str) -> dict:
    return (((doc.get("templates") or {}).get(template_sha) or {}).get("operations") or {}).get(op) or {}


def font_proven(template_sha: str, font: str, folder: str | os.PathLike | None = None) -> bool:
    """Is setting this template's font to `font` (the style's own PostScript name) by script a recorded pass in some
    Premiere table? A pass with another font does not count."""
    return any(_trow(d, template_sha, "mogrt.text.font.write").get("status") == "pass" and _trow(d, template_sha, "mogrt.text.font.write").get("font") == font
               for d in C.all_tables(folder) if d.get("app") == "premiere")


def point_unit(template_sha: str, folder: str | os.PathLike | None = None) -> str | None:
    """How this template's point control reads in Premiere, as the probe recorded it with its pass: "fraction" (of the
    frame) or "pixels"; None when no table records it (the point row is then unproven)."""
    for d in C.all_tables(folder):
        r = _trow(d, template_sha, "mogrt.param.point.write") if d.get("app") == "premiere" else {}
        if r.get("status") == "pass" and r.get("unit") in POINT_UNITS:
            return r["unit"]
    return None


# ---------------------------------------------------------------- geometry: where the rendered title sits
def metrics(style: dict, k: float = 1.0, size: float | None = None) -> dict:
    """The type engine's measures of a style's font, from the bundled file: what the template is built to and the
    fill plan places by. At size S on a frame k times 1080 wide, the engine's face is round(S*k) px with a stroke of
    round(stroke*k) px; its pill is the text's advance plus twice the stroke and twice the pad wide, and the height
    of 'ÉHgjy' (drawn with that stroke) plus twice the pad high. The stroke does not grow with the size and hinting
    steps the glyph box unevenly, so the template's pill height comes from `pill_heights`, not from one ratio.
    `baseline` is where the text's baseline sits below the pill's centre, as a share of the face size."""
    from PIL import Image, ImageDraw, ImageFont

    from ...media.typekit import builtin_dir

    lk = style["look"]
    size = max(8, round(float(size if size is not None else lk["size"]) * k))
    sw = max(0, round(int(lk.get("stroke", 7)) * k))
    f = ImageFont.truetype(str(builtin_dir() / lk["font_file"]), size)
    if lk.get("weight"):
        try:
            vals = []
            for a in f.get_variation_axes():
                nm = a.get("name")
                nm = (nm.decode() if isinstance(nm, bytes) else str(nm)).lower()
                vals.append(max(a["minimum"], min(a["maximum"], lk["weight"])) if nm in ("weight", "wght") else a["default"])
            f.set_variation_by_axes(vals)
        except OSError:
            pass  # a static font: keep it
    d = ImageDraw.Draw(Image.new("L", (1, 1)))
    bb = d.textbbox((0, 0), "ÉHgjy", font=f, stroke_width=sw)
    g = d.textbbox((0, 0), "ÉHgjy", font=f)
    asc, _desc = f.getmetrics()
    top, height = bb[1], bb[3] - bb[1]
    return {"size": size, "stroke": sw, "height": height, "top": top, "ascent": asc, "height_ratio": height / size,
            "glyph_ratio": (g[3] - g[1]) / size, "baseline": (asc - top - height / 2) / size}


def size_range(style: dict) -> tuple[int, int]:
    """The whole sizes the Size control spans (its min and max in the style's data; the look's size alone without one)."""
    c = next((c for c in style["controls"].values() if c.get("from") == "size"), None) or {}
    base = int(round(float(style["look"]["size"])))
    return int(c.get("min", base)), int(c.get("max", base))


def pill_heights(style: dict, k: float) -> list[float]:
    """The type engine's pill height for every whole size in the Size control's range, on a frame k times 1080 wide,
    measured as the engine measures it (Face: the glyph box of 'ÉHgjy' at round(size*k) px with the stroke, plus twice
    the pad). Hinting makes the glyph box step unevenly, so the builder carries this table and the template's pill
    looks its height up by size, instead of scaling one ratio."""
    return list(_heights(json.dumps(style, sort_keys=True), float(k)))


@functools.lru_cache(maxsize=32)
def _heights(style_json: str, k: float) -> tuple[float, ...]:
    style = json.loads(style_json)
    lo, hi = size_range(style)
    pady = float(style["look"].get("pad", [40, 22])[1]) * k
    return tuple(round(metrics(style, k, size)["height"] + 2 * pady, 3) for size in range(lo, hi + 1))


def pill_height(style: dict, k: float, size: float) -> float:
    """The template's pill height at a size (px on a 1080-wide frame, rounded to a whole size and kept inside the Size
    control's range) on a frame k times 1080 wide: the builder's own lookup."""
    lo, hi = size_range(style)
    return pill_heights(style, k)[min(max(int(round(float(size))), lo), hi) - lo]


def placed_centre(title: dict, style: dict, w: int, h: int, placement: str, type_params: dict | None = None) -> dict:
    """The centre of the rendered title's pill in frame pixels, its width and height, and the size it was drawn at,
    computed as the type engine places it (Renderer.title_extent): the title's own x and y (fractions of the safe
    zone, after the engine moved it clear of faces), its size and font. A title with no y sits at the middle."""
    from ...edit.caps import typeset as TS

    r = TS.Renderer(globals()["type_params"](type_params), w, h, TS.scaled_rect(placement, w, h))
    ti = dict(TITLE_DEFAULTS, **{k: v for k, v in title.items() if k in ("text", "size", "font", "style", "x", "y")})
    x0, y0, x1, y1 = r.title_extent(ti, float(ti.get("y", 0.5)))
    return {"centre": [round((x0 + x1) / 2, 2), round((y0 + y1) / 2, 2)], "box": [round(x1 - x0, 2), round(y1 - y0, 2)], "size": int(ti["size"])}


# ---------------------------------------------------------------- the fill plan
def argb(hexcol: str) -> list[int]:
    """#RRGGBB as Premiere's colour setter takes it: [alpha, red, green, blue], 0 to 255."""
    s = hexcol.lstrip("#")
    return [255] + [int(s[i:i + 2], 16) for i in (0, 2, 4)]


def values(title: dict, style: dict, placed: dict, w: int, h: int, tp: dict | None = None, unit: str = "fraction") -> dict:
    """Each control's value for one title, from the title's own definition (what the rendered reference was drawn
    with), falling back to the job's type parameters as the engine reads them (`type_params`): a pill's text is the
    title's colour else box_text, its fill the title's fill else highlight. A point is in the unit the probe recorded
    for the template."""
    if unit not in POINT_UNITS:
        raise ValueError(f"a point control's unit is one of {POINT_UNITS}, not {unit!r}")
    p, lk, out = type_params(tp), style["look"], {}
    for key, c in style["controls"].items():
        src = c.get("from", key)
        if c["kind"] == "text":
            out[key] = str(title.get("text", ""))
        elif src == "colour":
            out[key] = argb(str(title.get("colour", p["box_text"] if title.get("style", "pill") == "pill" else p["colour"])))
        elif src == "fill":
            out[key] = argb(str(title.get("fill", p["highlight"])))
        elif src == "size":
            out[key] = float(placed.get("size", title.get("size", lk["size"])))
        elif src == "placed centre":
            out[key] = [round(placed["centre"][0] / w, 6), round(placed["centre"][1] / h, 6)] if unit == "fraction" else [float(x) for x in placed["centre"]]
        else:
            raise ValueError(f"control {key}: no rule for a value from {src!r}")
    return out


def fill_plan(title: dict, *, title_id: str, style_id: str, style: dict, template: dict, w: int, h: int, fps, tl_in: int, tl_out: int,
              placed: dict, reference: dict, track: int, font: bool, tp: dict | None = None, unit: str = "fraction") -> dict:
    """What Premiere is asked to do for one title, in order: place the template at the title's first frame on the
    title templates track, set its end so it runs the title's frames, set every control, set the font where the
    table proves it, then switch the rendered reference off. Every step is read back; a step that does not read back
    leaves the reference on and the template in place, and says so.

    `template`: {"mogrt": its path in the package, "sha256"}. `reference`: the rendered clip, {"name", "track",
    "start"}. A position is in the unit the probe recorded for the template's point control (`unit`: a fraction of the
    frame, or pixels); the pixels are kept beside it. Colours come from the job's type parameters (`tp`)."""
    v = values(title, style, placed, w, h, tp, unit)
    sets = [{"control": c["name"], "kind": c["kind"], "value": v[k], **({"pixels": placed["centre"], "unit": unit} if c["kind"] == "point" else {})}
            for k, c in style["controls"].items()]
    lk = style["look"]
    return {"id": title_id, "style": style_id, "template": dict(template), "track": track,
            "place": {"at": int(tl_in), "frames": int(tl_out - tl_in), "fps": float(rate(fps)), "rate": str(rate(fps))},
            "set": sets,
            "font": {"family": lk["family"], "postscript": lk["postscript"]} if font else None,
            "font_note": None if font else "the font is the template's own; setting it by script is not a recorded pass for this template",
            "reference": {**reference, "switch_off": True},
            "size": [w, h]}


# ---------------------------------------------------------------- After Effects: the builder script
def _js(v) -> str:
    return J.lit(v)


def builder_jsx(style_id: str, style: dict, *, w: int, h: int, fps: float, seconds: float, out_dir: str, result: str) -> str:
    """The After Effects ExtendScript that builds one style's template from its data, then writes a result file.

    It refuses (and writes why) when After Effects has a project with a file or any item open: the builder works only
    in an empty untitled project, never in one it did not make. It makes one comp named after the style at the given
    frame size and rate: a Controls null carrying the exposed controls (expression controls named as the style's
    controls), a pill (shape layer) and the text (point text, centred). Expressions tie the text's size, colour and
    place and the pill's size, colour and place to the controls, and draw the entrance. The pill is sized from the
    text's own width each frame, so new words keep their pill. It saves the project as <style>.aep, exports
    <style>.mogrt into `out_dir`, judges both by the files on disk, closes its own project without a prompt and
    never quits After Effects. Every value is from the style's data or the font file's measures."""
    lk, ctl = style["look"], style["controls"]
    k = w / 1080.0
    m = metrics(style, k)  # the stroke is the style's (look.stroke), at this width
    padx, pady = (float(lk.get("pad", [40, 22])[0]) * k, float(lk.get("pad", [40, 22])[1]) * k)
    en = lk.get("enter") or {}
    sh = lk.get("shadow") or {}
    names = {key: c["name"] for key, c in ctl.items()}
    base = float(lk["size"])
    cfg = {
        "style": style_id, "comp": style_id, "w": int(w), "h": int(h), "fps": float(fps), "seconds": float(seconds),
        "out": out_dir, "result": result, "aep": f"{out_dir}/{style_id}.aep", "mogrt": f"{out_dir}/{style_id}.mogrt",
        "font": lk["postscript"], "size_px": round(base * k, 3), "base": base, "k": k,
        "text_colour": [int(lk["text_colour"][i:i + 2], 16) / 255 for i in (1, 3, 5)],
        "fill": [int(lk["fill"][i:i + 2], 16) / 255 for i in (1, 3, 5)],
        "padx": round(padx + m["stroke"], 3), "pady": round(pady + m["stroke"], 3), "glyph_ratio": round(m["glyph_ratio"], 5), "baseline": round(m["baseline"], 5),
        "heights": pill_heights(style, k), "size_min": size_range(style)[0],
        "enter_s": float(en.get("seconds", 0.0)), "scale_from": float(en.get("scale_from", 1.0)), "opacity_from": float(en.get("opacity_from", 1.0)),
        "shadow_opacity": round(float(sh.get("opacity", 0.0)) * 255), "shadow_soft": round(float(sh.get("blur", 0.0)) * 2 * k, 2),
        "shadow_drop": round(float(sh.get("drop", 0.0)) * k, 2),
        "names": names, "kinds": {key: c["kind"] for key, c in ctl.items()},
        "defaults": {"size": base, "position": [0.5, 0.5]},
    }
    return "var CFG = " + json.dumps(cfg, ensure_ascii=True) + ";\n" + _BUILDER  # ASCII: U+2028 and the like cannot break the script


# The script proper. Kept as one text so a test can read every call it makes. The expressions read the controls by
# name: an expression control's own name is the style's control name, and the Essential Graphics name is the same.
_BUILDER = r"""
(function(){
var R = {ok:false, steps:{}, errors:[], app:null, build:null};
function put(k,v){R.steps[k]=v;}
function write(){var f=new File(CFG.result);f.encoding='UTF-8';if(f.open('w')){f.write(_json(R));f.close();}}
function _json(v){var t=typeof v;if(v===null||v===undefined)return 'null';if(t==='number'||t==='boolean')return String(v);
 if(t==='string')return '"'+v.replace(/\\/g,'\\\\').replace(/"/g,'\\"').replace(/[\x00-\x1f\u2028\u2029]/g,function(c){return '\\u'+('0000'+c.charCodeAt(0).toString(16)).slice(-4);})+'"';
 if(v instanceof Array){var a=[];for(var i=0;i<v.length;i++)a.push(_json(v[i]));return '['+a.join(',')+']';}
 var o=[];for(var k in v){if(v.hasOwnProperty(k))o.push(_json(k)+':'+_json(v[k]));}return '{'+o.join(',')+'}';}
try{
 R.app=app.version;try{R.build=app.buildNumber;}catch(e0){}
 put('script',true);
 if(app.project && (app.project.file!==null || app.project.numItems>0)){
  R.errors.push('After Effects has a project open ('+(app.project.file?app.project.file.name:'untitled, with items')+'): the builder works only in an empty untitled project and touches no other');
  write();return;}
 if(!app.project){app.newProject();}
 var comp=app.project.items.addComp(CFG.comp,CFG.w,CFG.h,1,CFG.seconds,CFG.fps);
 var N=CFG.names;
 // the controls
 var ctl=comp.layers.addNull(CFG.seconds);ctl.name='Controls';ctl.enabled=false;
 var fx=ctl.property('ADBE Effect Parade');
 function addCtl(match,name){var e=fx.addProperty(match);e.name=name;return e;}
 var cSize=N.size?addCtl('ADBE Slider Control',N.size):null;
 if(cSize)cSize.property(1).setValue(CFG.defaults.size);
 var cTxt=N.text_colour?addCtl('ADBE Color Control',N.text_colour):null;
 if(cTxt)cTxt.property(1).setValue(CFG.text_colour);
 var cFill=N.fill?addCtl('ADBE Color Control',N.fill):null;
 if(cFill)cFill.property(1).setValue(CFG.fill);
 var cPos=N.position?addCtl('ADBE Point Control',N.position):null;
 if(cPos)cPos.property(1).setValue([CFG.w*CFG.defaults.position[0],CFG.h*CFG.defaults.position[1]]);
 var C="thisComp.layer('Controls')";
 var SIZE=cSize?C+".effect('"+N.size+"')(1)/"+CFG.base:'1';
 var POS=cPos?C+".effect('"+N.position+"')(1)":'['+CFG.w/2+','+CFG.h/2+']';
 var ENTER="var x=Math.min(Math.max((time-inPoint)/"+Math.max(CFG.enter_s,1e-6)+",0),1);var e=1-Math.pow(1-x,3);";
 // the text: point text centred on its own baseline, Montserrat (or the style's font) by PostScript name
 var tl=comp.layers.addText('Title');tl.name='Title text';
 var td=tl.property('ADBE Text Properties').property('ADBE Text Document');var doc=td.value;
 doc.resetCharStyle();doc.font=CFG.font;doc.fontSize=CFG.size_px;doc.applyFill=true;doc.fillColor=CFG.text_colour;doc.applyStroke=false;
 doc.justification=ParagraphJustification.CENTER_JUSTIFY;doc.tracking=0;td.setValue(doc);
 var got=td.value.font;put('font',got);var sub=null;try{var fo=td.value.fontObject;if(fo)sub=(fo.isSubstitute===true);}catch(e3){}
 put('font_substitute',sub);R.font_ok=(got===CFG.font)&&sub!==true;
 if(cTxt){var fl=tl.property('ADBE Effect Parade').addProperty('ADBE Fill');fl.property('ADBE Fill-0002').expression=C+".effect('"+N.text_colour+"')(1)";}
 tl.property('ADBE Transform Group').property('ADBE Position').expression=
  "var p="+POS+";var s="+SIZE+";[p[0],p[1]+"+CFG.baseline+"*"+CFG.size_px+"*s]";
 tl.property('ADBE Transform Group').property('ADBE Scale').expression=
  ENTER+"var s=("+CFG.scale_from+"+(1-"+CFG.scale_from+")*e)*("+SIZE+")*100;[s,s]";
 tl.property('ADBE Transform Group').property('ADBE Opacity').expression=ENTER+"("+CFG.opacity_from+"+(1-"+CFG.opacity_from+")*e)*100";
 // the pill: a rounded rectangle as wide as the text plus its pads, as high as the face plus its pads
 var pl=comp.layers.addShape();pl.name='Pill';pl.moveAfter(tl);
 var g=pl.property('ADBE Root Vectors Group').addProperty('ADBE Vector Group');g.name='Pill';
 var gv=g.property('ADBE Vectors Group');var rc=gv.addProperty('ADBE Vector Shape - Rect');
 var SZ="var t=thisComp.layer('Title text');var r=t.sourceRectAtTime(time,false);var s="+SIZE+";"+
  "var H=["+CFG.heights.join(',')+"];var i=Math.min(Math.max(Math.round(s*"+CFG.base+")-"+CFG.size_min+",0),H.length-1);"+
  "var w=r.width*s+2*"+CFG.padx+";var h=H[i];";
 rc.property('ADBE Vector Rect Size').expression=SZ+"[w,h]";
 rc.property('ADBE Vector Rect Roundness').expression=SZ+"h/2";
 var fi=gv.addProperty('ADBE Vector Graphic - Fill');
 if(cFill)fi.property('ADBE Vector Fill Color').expression=C+".effect('"+N.fill+"')(1)";else fi.property('ADBE Vector Fill Color').setValue(CFG.fill);
 pl.property('ADBE Transform Group').property('ADBE Anchor Point').setValue([0,0]);
 pl.property('ADBE Transform Group').property('ADBE Position').expression=POS;
 pl.property('ADBE Transform Group').property('ADBE Scale').expression=ENTER+"var s=("+CFG.scale_from+"+(1-"+CFG.scale_from+")*e)*100;[s,s]";
 pl.property('ADBE Transform Group').property('ADBE Opacity').expression=ENTER+"("+CFG.opacity_from+"+(1-"+CFG.opacity_from+")*e)*100";
 if(CFG.shadow_opacity>0){var ds=pl.property('ADBE Effect Parade').addProperty('ADBE Drop Shadow');
  ds.property('ADBE Drop Shadow-0002').setValue(CFG.shadow_opacity);ds.property('ADBE Drop Shadow-0003').setValue(180);
  ds.property('ADBE Drop Shadow-0004').setValue(CFG.shadow_drop);ds.property('ADBE Drop Shadow-0005').setValue(CFG.shadow_soft);}
 put('build',true);
 // the Essential Graphics controls: the text first, then each expression control under the style's own name
 var added=0,want=0;
 function expose(prop,name){want++;if(prop&&prop.canAddToMotionGraphicsTemplate(comp)){prop.addToMotionGraphicsTemplateAs(comp,name);added++;}}
 comp.motionGraphicsTemplateName=CFG.style;
 expose(td,N.text);
 if(cTxt)expose(cTxt.property(1),N.text_colour);
 if(cFill)expose(cFill.property(1),N.fill);
 if(cSize)expose(cSize.property(1),N.size);
 if(cPos)expose(cPos.property(1),N.position);
 var count=null;try{count=comp.motionGraphicsTemplateControllerCount;}catch(e1){}
 put('controls',{added:added,wanted:want,count:count});
 // save and export, each judged by its file
 var aep=new File(CFG.aep);if(aep.exists)aep.remove();app.project.save(aep);put('aep',new File(CFG.aep).exists);
 var mg=new File(CFG.mogrt);if(mg.exists)mg.remove();var ret=null;try{ret=comp.exportAsMotionGraphicsTemplate(true,CFG.out);}catch(e2){R.errors.push('export: '+String(e2));}
 put('mogrt',new File(CFG.mogrt).exists);put('export_returned',ret);
 app.project.close(CloseOptions.DO_NOT_SAVE_CHANGES);
 R.ok=R.steps.aep&&R.steps.mogrt&&added===want&&R.font_ok;
}catch(e){R.errors.push(String(e)+(e.line?' (line '+e.line+')':''));}
write();
})();
"""


# ---------------------------------------------------------------- Premiere: placing and filling
_PLACE = r"""
function _ctl(k,name){var cs=[];try{var mg=k.getMGTComponent();if(mg)cs.push(mg);}catch(e){}
 for(var i=0;i<k.components.numItems;i++)cs.push(k.components[i]);
 for(var c=0;c<cs.length;c++){for(var p=0;p<cs[c].properties.numItems;p++){if(cs[c].properties[p].displayName===name)return cs[c].properties[p];}}return null;}
function _at(tr,start){for(var c=0;c<tr.clips.numItems;c++){if(String(tr.clips[c].start.ticks)===String(start))return tr.clips[c];}return null;}
function _over(tr,a,b){var o=[];for(var c=0;c<tr.clips.numItems;c++){var x=tr.clips[c];if(Number(x.start.ticks)<b&&Number(x.end.ticks)>a)o.push(x);}return o;}
var _TEV=/"textEditValue"\s*:\s*"((?:[^"\\]|\\.)*)"/;
var _FEV=/"fontEditValue"\s*:\s*\[\s*"((?:[^"\\]|\\.)*)"/;
var _ESC={'n':'\n','r':'\r','t':'\t','b':'\b','f':'\f'};
function _unq(t){return t.replace(/\\(u[0-9a-fA-F]{4}|[\s\S])/g,function(a,e){if(e.length===5)return String.fromCharCode(parseInt(e.substring(1),16));
 return _ESC.hasOwnProperty(e)?_ESC[e]:e;});}
function _words(v){var t=String(v);var m=t.match(_TEV);return m?_unq(m[1]):t;}
function _withWords(v,w){var t=String(v);if(t.match(_TEV))return t.replace(_TEV,function(){return '"textEditValue":'+_q(w);});return w;}
var P=@plan@;var s=_seq(@seq@);var out={id:P.id,placed:false,already:false,steps:[],error:null,reference_off:false};
try{
 if(!s)throw new Error('no sequence '+@seq@);
 var at=@at@,end=@end@,name='title template: '+P.id;
 if(P.track>=s.videoTracks.numTracks)throw new Error('the sequence has no video track '+(P.track+1)+' (the title templates track): nothing placed');
 var tr=s.videoTracks[P.track],busy=_over(tr,at,end);
 if(busy.length){var mine=(busy.length===1&&busy[0].name===name&&String(busy[0].start.ticks)===String(at));
  if(!mine)throw new Error('the title templates track is not empty over this title\'s frames ('+busy[0].name+'): nothing placed');
  out.already=true;out.placed=true;var r0=_at(s.videoTracks[P.reference.track],@refat@);
  out.reference_off=!!r0&&r0.name===P.reference.name&&r0.disabled===true;
  out.reference_why=out.reference_off?'already placed by an earlier run, which switched the reference off: nothing changed':
   (r0&&r0.name===P.reference.name?'already placed by an earlier run, and the rendered reference is still on (a step did not read back then): nothing changed now':
    'already placed by an earlier run; the rendered reference is not where the plan says: nothing changed');
  throw {already:true};}
 var before=tr.clips.numItems;
 s.importMGT(@mogrt@,String(at),P.track,0);var k=_at(tr,at);
 out.placed=!!k&&tr.clips.numItems===before+1;if(!k)throw new Error('the template did not arrive on track '+(P.track+1));
 k.name=name;
 k.end=_t(end);out.frames=Math.round((Number(k.end.ticks)-Number(k.start.ticks))/@tick@);
 out.steps.push({step:'length',ok:out.frames===P.place.frames,got:out.frames});
 for(var i=0;i<P.set.length;i++){var c=P.set[i];var pr=_ctl(k,c.control);var st={step:c.control,ok:false};
  if(!pr){st.why='no control of that name';out.steps.push(st);continue;}
  try{
   if(c.kind==='text'){pr.setValue(_withWords(pr.getValue(),c.value),true);st.got=_words(pr.getValue());st.ok=(st.got===c.value);}
   else if(c.kind==='colour'){var v=c.value;pr.setColorValue(v[0],v[1],v[2],v[3],true);var g=pr.getColorValue();st.got=g;
    st.ok=!!g&&Math.abs(g[1]-v[1])<=2&&Math.abs(g[2]-v[2])<=2&&Math.abs(g[3]-v[3])<=2;}
   else if(c.kind==='number'){pr.setValue(c.value,true);st.got=pr.getValue();st.ok=Math.abs(Number(st.got)-c.value)<1e-3;}
   else{pr.setValue(c.value,true);var r=pr.getValue();st.got=r;var tol=(c.unit==='pixels')?0.5:1e-3;
    st.ok=!!r&&Math.abs(r[0]-c.value[0])<tol&&Math.abs(r[1]-c.value[1])<tol;}
  }catch(e2){st.error=String(e2);}
  out.steps.push(st);}
 if(P.font){var tp=_ctl(k,P.set[0].control);var fv=tp?String(tp.getValue()):'';
  if(fv.match(_FEV)){tp.setValue(fv.replace(_FEV,function(){return '"fontEditValue":['+_q(P.font.postscript);}),true);
   var m2=String(tp.getValue()).match(_FEV);out.steps.push({step:'font',ok:!!m2&&_unq(m2[1])===P.font.postscript});}
  else out.steps.push({step:'font',ok:false,why:'the text does not carry a font this template lets a script set'});}
 var all=true;for(var j=0;j<out.steps.length;j++)if(!out.steps[j].ok)all=false;
 if(all){var ref=_at(s.videoTracks[P.reference.track],@refat@);
  if(ref&&ref.name===P.reference.name){ref.disabled=true;out.reference_off=(ref.disabled===true);}
  else out.reference_why='the rendered reference is not where the plan says';}
 else out.reference_why='a step did not read back: the rendered reference stays on';
}catch(e){if(!(e&&e.already===true))out.error=String(e);}
_j(out);"""


def rate(fps) -> Fraction:
    """A frame rate as an exact fraction: "30000/1001", a Fraction, or a number (29.97 and 23.976 are read as the
    NTSC rates 30000/1001 and 24000/1001)."""
    if isinstance(fps, Fraction):
        return fps
    if isinstance(fps, str) and "/" in fps:
        return Fraction(fps)
    f = float(fps)
    if f <= 0:
        raise ValueError(f"a frame rate is above 0, not {fps!r}")
    n = round(f * 1.001)
    if abs(f - round(f)) > 1e-6 and abs(Fraction(n * 1000, 1001) - Fraction(f).limit_denominator(100000)) < Fraction(1, 1000):
        return Fraction(n * 1000, 1001)
    return Fraction(f).limit_denominator(1001)


def ticks(frame: int, fps) -> int:
    """Premiere ticks at a frame: exact for whole and NTSC rates (ticks per frame is a whole number for both)."""
    return round(Fraction(int(frame)) * J.TICKS / rate(fps))


def place_jsx(plan: dict, seq: str, mogrt: str, fps) -> str:
    """The Premiere script (through the bridge) that carries out one title's fill plan in the named sequence: check the
    title templates track is there and empty over the title's frames (a second run finds its own clip and changes
    nothing), place the template, set its length, set each control and read it back, set the font only when the plan
    asks, and switch the rendered reference off only when every step read back. It answers what happened at each
    step. The plan goes in as ASCII JSON, so no character in a title can end the script's string early."""
    r = rate(fps)
    at, n = int(plan["place"]["at"]), int(plan["place"]["frames"])
    vals = {"plan": json.dumps(plan, ensure_ascii=True), "seq": J.lit(seq), "mogrt": J.lit(mogrt), "at": str(ticks(at, r)), "end": str(ticks(at + n, r)),
            "refat": str(ticks(int(plan["reference"]["start"]), r)), "tick": repr(float(Fraction(J.TICKS) / r))}
    return J.SHIM + re.sub(r"@([a-z]+)@", lambda m: vals[m.group(1)], _PLACE)


# ---------------------------------------------------------------- building a style's template (After Effects)
TEMPLATE_SECONDS = 30.0   # the comp's length: longer than any title; the fill plan sets each placed clip's own end


def ae_rows(res: dict | None, refused: str | None = None) -> dict[str, dict]:
    """The aftereffects table rows one builder run shows, from its result file. Every row is judged on what the
    script read back or found on disk, never on a call's return value."""
    if refused:
        return {op: {"status": "not_run", "detail": refused} for op in C.AE_OPS if op not in C.NOT_AVAILABLE}
    if not isinstance(res, dict):
        return {"ae.script.run": {"status": "error", "detail": "no result file came back"}} | \
               {op: {"status": "not_run", "detail": "the script did not run"} for op in C.AE_OPS if op not in C.NOT_AVAILABLE and op != "ae.script.run"}
    st, err = res.get("steps") or {}, "; ".join(str(e) for e in res.get("errors") or [])[:300]
    out = {"ae.script.run": {"status": "pass" if st.get("script") else "fail", "detail": f"After Effects {res.get('app')} build {res.get('build')} ran the script"}}
    if not st.get("build"):
        out["ae.template.build"] = {"status": "error" if err else "fail", "detail": err or "the comp was not built"}
        for op in ("ae.font.resolve", "ae.template.controls", "ae.project.save", "ae.mogrt.export"):
            out[op] = {"status": "not_run", "detail": "the comp was not built"}
        return out
    out["ae.template.build"] = {"status": "pass", "detail": "comp, text, pill, controls and expressions made with no error"}
    out["ae.font.resolve"] = {"status": "pass" if res.get("font_ok") else "fail",
                              "detail": f"the text's font reads back as {st.get('font')!r}" + (" (a substitute: the font is not installed)" if st.get("font_substitute") is True else "")}
    c = st.get("controls") or {}
    ok = c.get("added") == c.get("wanted") and c.get("count") in (None, c.get("wanted"))
    out["ae.template.controls"] = {"status": "pass" if ok else "fail", "detail": f"{c.get('added')} of {c.get('wanted')} controls added; the comp counts {c.get('count')}"}
    out["ae.project.save"] = {"status": "pass" if st.get("aep") else "fail", "detail": "the .aep is on disk" if st.get("aep") else "no .aep on disk after save"}
    out["ae.mogrt.export"] = {"status": "pass" if st.get("mogrt") else "fail",
                              "detail": ("the .mogrt is on disk" if st.get("mogrt") else "no .mogrt on disk after the export") + f" (the export returned {st.get('export_returned')!r})"}
    return out


def build(style_id: str, *, w: int, h: int, fps: float, work: str | os.PathLike, store: str | os.PathLike | None = None, timeout: float = 300,
          env: dict | None = None) -> dict:
    """Run the builder for one approved style in the running After Effects (aftereffects.run: refuses unless
    scripting is allowed, After Effects is open and LUIGI_AE=1), and when both files came back write the store's
    build record. Returns {"ok", "result", "rows", "record", "why"}. Nothing is recorded in a table here: the caller
    (`luigi premiere title-templates build --record`) does that with the rows."""
    from . import aftereffects as AE

    doc = styles()
    st = doc["styles"].get(style_id)
    if not st or not st.get("approved"):
        raise ValueError(f"{style_id} is not an approved title style (title_styles.json)")
    out_dir = build_dir(style_id, w, h, store)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = Path(work) / f"{style_id}_{int(w)}x{int(h)}_result.json"
    jsx = builder_jsx(style_id, st, w=w, h=h, fps=fps, seconds=TEMPLATE_SECONDS, out_dir=out_dir.as_posix(), result=result.as_posix())
    try:
        res = AE.run(jsx, work, f"build_{style_id}", result, timeout=timeout, env=env)
    except AE.Refused as e:
        return {"ok": False, "refused": True, "result": None, "rows": ae_rows(None, str(e)), "record": None, "why": str(e)}
    except TimeoutError as e:
        return {"ok": False, "refused": False, "result": None, "rows": ae_rows(None), "record": None, "why": str(e)}
    rows_ = ae_rows(res)
    if not res.get("ok"):
        return {"ok": False, "refused": False, "result": res, "rows": rows_, "record": None, "why": "; ".join(res.get("errors") or []) or "a step did not read back"}
    rec = {"style": style_id, "style_sha256": style_sha(st), "builder": BUILDER, "mogrt": f"{style_id}.mogrt", "aep": f"{style_id}.aep",
           "mogrt_sha256": _sha(out_dir / f"{style_id}.mogrt"), "aep_sha256": _sha(out_dir / f"{style_id}.aep"),
           "aftereffects": {"version": res.get("app"), "build": res.get("build")}, "size": [int(w), int(h)], "fps": float(fps)}
    (out_dir / "build.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return {"ok": True, "refused": False, "result": res, "rows": rows_, "record": rec, "why": ""}

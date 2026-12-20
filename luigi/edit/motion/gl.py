"""GL Transitions host: runs MIT-licensed GL Transitions (GLSL) on two full-resolution plates, on the GPU.

moderngl (MIT) opens a headless OpenGL 3.3 context (on the Mac: OpenGL 4.1 over Metal, Apple GPU). Each transition is
the original gl-transitions GLSL (author header kept, licence in glsl/LICENSE.gl-transitions) wrapped in the standard
host: getFromColor / getToColor sample the two plates, `progress` runs 0..1 and `ratio` is width / height. Luigi
drives progress with the motion spec's eases, so the transition keeps the film's register.

Only transitions listed in PORTED are loaded, each checked against the licence registry (licences.json,
"gl-transitions/<Name>"). Shadertoy code and anything not MIT (or BSD) stays out.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..contract import CapabilityError

GLSL = Path(__file__).with_name("glsl")
# name -> (what it is for in Luigi, the P8 technique it serves)
PORTED = {"WhipPan": ("a fast pan streaking both plates with motion blur", "whip_pan"),
          "CrossZoom": ("a crossfade through a strong zoom blur", "zoom_through / smear_flash"),
          "Swirl": ("a twirl that peaks mid-way and untwists into the next plate", "twirl_glitch"),
          # P8.2
          "GlitchDisplace": ("blocks of the image displaced in a glitch that flashes into the next plate", "twirl_glitch"),
          "InkBleed": ("the next plate blooms over the last like ink drops in water", "twirl_glitch"),
          "DirectionalWarp": ("a diagonal wipe with a warped, smeared edge", "smear_flash"),
          "LightStreaks": ("highlights flare into lens streaks and smear, then shrink back into the next plate", "smear_flash")}

VERT = """#version 330
in vec2 pos; out vec2 uv;
void main() { uv = pos * 0.5 + 0.5; gl_Position = vec4(pos, 0.0, 1.0); }
"""
FRAG = """#version 330
uniform sampler2D from_tex; uniform sampler2D to_tex; uniform float progress; uniform float ratio;
in vec2 uv; out vec4 frag;
vec4 getFromColor(vec2 p) { return texture(from_tex, p); }
vec4 getToColor(vec2 p) { return texture(to_tex, p); }
%s
void main() { frag = transition(uv); }
"""
UNIFORM_RX = re.compile(r"^uniform\s+(float|vec2|vec3|vec4|int|bool)\s+(\w+)\s*;\s*//\s*=\s*(.+)$", re.M)


def source(name: str) -> str:
    if name not in PORTED:
        raise CapabilityError(f"transition: GL transition {name!r} is not ported (ported: {', '.join(PORTED)})")
    return (GLSL / f"{name}.glsl").read_text(encoding="utf-8")


def defaults(name: str) -> dict:
    """The transition's own parameter defaults, from its `uniform ... // = value` lines."""
    out = {}
    for typ, n, v in UNIFORM_RX.findall(source(name)):
        v = v.strip()
        if typ == "float":
            out[n] = float(v)
        elif typ in ("int",):
            out[n] = int(v)
        elif typ == "bool":
            out[n] = v == "true"
        else:
            out[n] = [float(x) for x in re.findall(r"-?\d+\.?\d*", v.split("(", 1)[-1])]
    return out


def header(name: str) -> dict:
    s = source(name)
    author = re.search(r"//\s*Author:\s*(.+)", s)
    lic = re.search(r"//\s*License:\s*(.+)", s)
    return {"author": author[1].strip() if author else "", "licence": lic[1].strip() if lic else ""}


@lru_cache(maxsize=1)
def context():
    try:
        import moderngl
    except ImportError as e:
        raise CapabilityError("transition: moderngl is not installed (pip install moderngl; MIT)") from e
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as e:  # noqa: BLE001
        raise CapabilityError(f"transition: no OpenGL 3.3 context on this machine ({e})") from e


class Host:
    """One transition at one size. render(a, b, progress) -> (h, w, 3) uint8. Plates are (h, w, 3) uint8 RGB."""

    def __init__(self, name: str, w: int, h: int, params: dict | None = None):
        lic = header(name)["licence"]
        if lic not in ("MIT", "BSD-2-Clause", "BSD-3-Clause"):
            raise CapabilityError(f"transition: {name} is {lic or 'unlicensed'}; only MIT or BSD transitions are hosted")
        ctx = context()
        self.ctx, self.w, self.h, self.name = ctx, w, h, name
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG % source(name))
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.vertex_array(self.prog, [(self.vbo, "2f", "pos")])
        self.tex = [ctx.texture((w, h), 3), ctx.texture((w, h), 3)]
        for t in self.tex:
            t.filter = (ctx.LINEAR, ctx.LINEAR)
            t.repeat_x = t.repeat_y = False
        self.fbo = ctx.simple_framebuffer((w, h), components=4)
        p = {**defaults(name), **(params or {})}
        unknown = set(p) - set(defaults(name))
        if unknown:
            raise CapabilityError(f"transition: {name} has no parameter(s) {', '.join(sorted(unknown))} (has {', '.join(defaults(name)) or 'none'})")
        p.update({"from_tex": 0, "to_tex": 1, "ratio": w / h})
        for k, v in p.items():
            if k in self.prog:  # the GLSL compiler drops uniforms a transition does not read
                self.prog[k].value = tuple(v) if isinstance(v, list) else v

    def render(self, a: np.ndarray, b: np.ndarray, progress: float) -> np.ndarray:
        for t, img in zip(self.tex, (a, b), strict=True):
            t.write(np.ascontiguousarray(np.flipud(np.asarray(img, np.uint8)[..., :3])).tobytes())  # GL rows start at the bottom
        self.tex[0].use(0)
        self.tex[1].use(1)
        if "progress" in self.prog:
            self.prog["progress"].value = float(min(max(progress, 0.0), 1.0))
        self.fbo.use()
        self.fbo.clear(0, 0, 0, 1)
        self.vao.render(mode=self.ctx.TRIANGLE_STRIP)
        out = np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(self.h, self.w, 3)
        return np.flipud(out).copy()

    def release(self) -> None:
        for o in (self.vao, self.vbo, self.fbo, *self.tex, self.prog):
            o.release()

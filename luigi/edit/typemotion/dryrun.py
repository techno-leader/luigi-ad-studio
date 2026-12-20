"""A type motion effect laid out with no pixels written: the words it would put on screen, as drawn (B6.5, fifth review).

`run(params)` builds the scene exactly as the capability does (luigi/edit/caps/typemotion.py execute: the same
defaults, check, context, font library and Scene), then paints each element once on a small canvas at the last frame
of its life, so the strings it draws while it plays (a counter's or bar's final value, a checkout's total and typed
code) are recorded too. Text is recorded by luigi/edit/typemotion/capture.py; nothing is written to disk. The frame
size changes where words wrap, never which words are drawn.

Returns {"said": [(element index, text)], "laid": [...], "uncaptured": [...], "errors": [...]}; raises
CapabilityError when the effect would not render at all (the same error the render would give), unknown
parameters included (`Capability.validate` runs first, as in the render).
"""
from __future__ import annotations

import copy

from ..contract import CapabilityError
from . import capture

W_DRY = 540


def _blank(W: int, H: int):
    from .scene import sk

    s = sk()
    surf = s.Surface(W, H)
    surf.getCanvas().clear(s.ColorTRANSPARENT)
    return surf.makeImageSnapshot()


def run(params: dict, width: int = W_DRY) -> dict:
    from ..caps.motion import context
    from ..motion import spec as S
    from ..registry import all_caps
    from ..screentext import render_params
    from ..text.fonts import Library
    from . import scene as SC

    cap = all_caps()["typemotion"]
    p = cap.validate(render_params(copy.deepcopy(params)))      # as the render does: unknown parameters refused, defaults merged, checked
    W = int(width)
    H = int(round(W * 16 / 9 / 2)) * 2
    fps = float(p.get("fps") or 30.0)
    T = float(p.get("duration") or 0) or 5.0
    ctx = SC.Ctx(W, H, fps, T, S.register_of({"register": p["register"]}), context({}, fps, T), Library(p.get("fonts") or None))
    ctx.fill = _blank(W, H)                 # type as image reads a fill; a blank one lays out the same words
    with capture.recording() as rec:
        scene = SC.Scene(p["elements"], ctx, p["register"])
        surf = SC.sk().Surface(W, H)
        c = surf.getCanvas()
        for e in scene.els:
            t_out = min(float(getattr(e, "t_out", T)), T)
            t = max(float(getattr(e, "t_in", 0.0)), t_out - 1.0 / fps)
            ctx.frame_t = t
            capture.at(getattr(e, "index", None))
            try:
                e.draw(c, t)
            except CapabilityError:
                raise
            except Exception as x:          # noqa: BLE001 - a paint that needs a picture this dry run does not have
                rec.errors.append((getattr(e, "index", None), f"{type(x).__name__}: {x}"[:200]))
    return {"said": list(rec.said), "laid": list(rec.laid), "uncaptured": capture.uncaptured(rec), "errors": list(rec.errors)}

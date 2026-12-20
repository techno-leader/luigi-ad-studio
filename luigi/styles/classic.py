"""Styles carried over from the first studio's films (each proven on a delivered ad):

- native: TikTok-native text boxes and verified-review cards over real footage (the default safe choice)
- luxe: dark low-key macro with gold gallery labels and slow fades
- manifesto: condensed caps that slam on the beat over fast cuts and a punchy grade
"""
from __future__ import annotations

from ..media import looks
from ..media import typekit as T
from .base import Ctx, Style


class Native(Style):
    name = "native"
    title = "Native social"
    description = "TikTok-native caption boxes, review cards and quick cuts; reads as a creator post."
    grade = "warm"
    default_cut = "cut"
    music_prompt = "Light modern lo-fi instrumental, soft keys and a relaxed beat, 90 bpm, no vocals"

    def type_hook(self, im, item, t, ctx):
        T.native_box(im, item["text"], item["at"], item.get("until", 1e9), t, item.get("y", 760), size=item.get("size", 56))

    type_line = type_hook


class Luxe(Style):
    name = "luxe"
    title = "Dark luxe macro"
    description = "Low-key macro of textures and ingredients, gold gallery labels, slow fades and a drone."
    grade = "luxe"
    default_cut = "dip_black"
    default_cut_d = 0.6
    still_guidance = (", extreme macro, low-key luxury lighting, deep black background, single warm rim light, rich texture, photorealistic, "
                     "vertical 9:16 frame filled edge to edge, no text, no logo, no watermark")
    move_guidance = " Very slow, luxurious movement; the product and its label stay exactly as they are."
    music_prompt = "Dark warm ambient drone, slow evolving low pads, soft shimmer, sparse and intimate, no drums, no vocals"

    def setup(self, tl, ctx: Ctx) -> None:
        super().setup(tl, ctx)
        tl.post(looks.vignette(0.45))
        tl.post(looks.grain(6.0))

    def type_hook(self, im, item, t, ctx):
        a, b = item["at"], item.get("until", 1e9)
        alpha = T.window(t, a, b, 0.6, 0.4)
        if alpha <= 0:
            return
        y = item.get("y", 1060)
        T.band(im, y - 150, y + 170, alpha, 0.6)
        T.text_block(im, item["text"], "display_italic", item.get("size", 76), (217, 165, 74), y, a=alpha)
        if item.get("who"):
            lay = T.spaced(item["who"].upper(), T.font("body", 40, 500), ctx.col("paper"), 7)
            T.paste(im, T.fade(lay, alpha * 0.92), T.CX - lay.width / 2, y + 70, shadow=True, blur=10, sa=120)

    type_quote = type_hook
    type_line = type_hook


class Manifesto(Style):
    name = "manifesto"
    title = "Manifesto slam"
    description = "Big condensed caps slam on the beat over fast cuts; a bold, confident stance."
    grade = "pop"
    default_cut = "flash"
    default_cut_d = 0.16
    music_prompt = "Confident modern percussive anthem instrumental, big punchy drums and claps, bold bass hits, 120 bpm, no vocals"

    def setup(self, tl, ctx: Ctx) -> None:
        super().setup(tl, ctx)
        tl.post(looks.vignette(0.3))

    def type_hook(self, im, item, t, ctx):
        T.slam(im, item["text"], item["at"], item.get("until", 1e9), t, cy=item.get("y", 760), size=item.get("size", 260), col=ctx.col("light"))

    type_line = type_hook

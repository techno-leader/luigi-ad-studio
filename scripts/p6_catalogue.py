"""P6 gate: media and data for the capability catalogue page.

Reuses the P1 to P5 gate packs on OneDrive wherever they already show a capability. Where none does (probe, ingest,
beats, faces, flow, tags) it runs the capability locally on a golden clip or the P5 master (free, cached) and draws a
still from its output. Videos are cut to at most 8 s and re-encoded small for the web page; stills become JPEGs.

    PYTHONPATH=. .venv/bin/python scripts/p6_catalogue.py [out_dir]

Writes <out_dir>/media/*, <out_dir>/catalogue.json and <out_dir>/index.html (the page, published as an Artifact with media/) (the reference entries from luigi.edit.reference plus demos).
Nothing here is paid: cleanplate's demos are the P2 Bria run and the 24 Nov LTX live test, both already on OneDrive.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from luigi.edit import golden, run
from luigi.edit import reference as R
from luigi.media import ffmpeg
from luigi.safety import media_arg

OD = Path.home() / "Library/CloudStorage/OneDrive-TransformativeVenturesPvt.Ltd"
P = {k: OD / f"Luigi_Editing_Engine_{v}" for k, v in
     {"P1": "P1_19Nov26", "P2": "P2_19Nov26", "P3": "P3_20Nov26", "P4": "P4_20Nov26", "P5": "P5_20Nov26/v2_24Nov26", "P8": "P8_25Nov26/round1", "P82": "P8_25Nov26/p8_2_round1"}.items()}
OUT = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else Path.home() / "Claude code/luigi_p6_catalogue"
MEDIA = OUT / "media"
CACHE = OUT / "cache"
INK, PAPER = (20, 20, 20), (250, 249, 246)


def font(size: int):
    for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(f).is_file():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def still(src: Path, name: str, long: int = 1400) -> str:
    im = Image.open(src).convert("RGB")
    s = min(1.0, long / max(im.size))
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    dst = MEDIA / f"{name}.jpg"
    im.save(dst, quality=84)
    return dst.name


def video(src: Path, name: str, seconds: float = 8.0, long: int = 960, audio: bool = False, start: float = 0.0) -> str:
    dst = MEDIA / f"{name}.mp4"
    if not dst.exists():
        vf = f"scale='if(gte(iw,ih),min({long},iw),-2)':'if(gte(iw,ih),-2,min({long},ih))',fps=30,format=yuv420p"
        args = ["-y", "-loglevel", "error", "-ss", f"{start}", "-t", f"{seconds}", "-i", media_arg(src), "-vf", vf,
                "-c:v", "libx264", "-preset", "slow", "-crf", "28", "-movflags", "+faststart"]
        args += ["-c:a", "aac", "-b:a", "128k"] if audio else ["-an"]
        ffmpeg.run(args + [media_arg(dst)])
    return dst.name


def frame(src: Path, t: float) -> Image.Image:
    tmp = CACHE / f"frame_{abs(hash((str(src), t)))}.png"
    if not tmp.exists():
        ffmpeg.frame_at(src, t, tmp)
    return Image.open(tmp).convert("RGB")


def label(im: Image.Image, text: str, size: int = 34) -> Image.Image:
    d = ImageDraw.Draw(im)
    f = font(size)
    box = d.textbbox((0, 0), text, font=f)
    d.rectangle((0, 0, box[2] + 28, box[3] + 22), fill=(0, 0, 0))
    d.text((14, 10), text, font=f, fill=(255, 255, 255))
    return im


def side(a: Image.Image, b: Image.Image, gap: int = 12) -> Image.Image:
    h = min(a.height, b.height)
    a = a.resize((round(a.width * h / a.height), h))
    b = b.resize((round(b.width * h / b.height), h))
    out = Image.new("RGB", (a.width + b.width + gap, h), (16, 16, 16))
    out.paste(a, (0, 0))
    out.paste(b, (a.width + gap, 0))
    return out


def still_from(im: Image.Image, name: str, long: int = 1400) -> str:
    s = min(1.0, long / max(im.size))
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    dst = MEDIA / f"{name}.jpg"
    im.save(dst, quality=84)
    return dst.name


def raw_luma(src: Path, t: float) -> np.ndarray:
    """The Y plane exactly as coded (no range conversion), so full and tv range show as they are."""
    raw = CACHE / f"y_{abs(hash((str(src), t)))}.gray"
    ffmpeg.run(["-y", "-loglevel", "error", "-ss", f"{t}", "-i", media_arg(src), "-frames:v", "1", "-vf", "extractplanes=y",
                "-f", "rawvideo", "-pix_fmt", "gray", media_arg(raw)])
    return np.frombuffer(raw.read_bytes(), np.uint8)


def luma_hist(y: np.ndarray, title: str) -> Image.Image:
    h = np.bincount(y.ravel(), minlength=256).astype(float)
    h = h / h.max()
    W, H = 768, 300
    c = Image.new("RGB", (W, H), (24, 24, 24))
    d = ImageDraw.Draw(c)
    for x in (16, 235):
        d.line([(x * 3, 40), (x * 3, H - 30)], fill=(200, 60, 60), width=2)
    for i, v in enumerate(h):
        d.rectangle((i * 3, H - 30 - v * (H - 80), i * 3 + 2, H - 30), fill=(230, 230, 230))
    d.text((10, 8), title, font=font(24), fill=(255, 255, 255))
    d.text((16 * 3 + 4, H - 26), "16", font=font(18), fill=(200, 60, 60))
    d.text((235 * 3 - 34, H - 26), "235", font=font(18), fill=(200, 60, 60))
    return c


def flow_rgb(f: np.ndarray) -> Image.Image:
    dx, dy = f[0].astype(np.float32), f[1].astype(np.float32)
    mag = np.hypot(dx, dy)
    ang = (np.degrees(np.arctan2(dy, dx)) + 360) % 360
    v = np.sqrt(np.clip(mag / max(np.percentile(mag, 99.5), 1e-3), 0, 1))
    hsv = np.stack([ang / 360 * 255, np.full_like(v, 220), v * 255], -1).astype(np.uint8)
    return Image.fromarray(hsv, "HSV").convert("RGB")


# ------------------------------------------------------------------ demos per capability
def demos() -> dict[str, list[dict]]:
    ava = golden.path("ava_hair_bottle")
    master = P["P5"] / "01_masters/solaaya_p5_9x16_h264.mp4"
    a_ava = json.loads((P["P1"] / "ava_hair_bottle/analysis.json").read_text())
    a_bea = json.loads((P["P1"] / "bea_closet_bottle/analysis.json").read_text())
    D: dict[str, list[dict]] = {}

    # probe: the clip and its facts (shown as data on the page)
    pr = run("probe", {"src": ava}, cache_root=CACHE)
    D["probe"] = [{"type": "image", "src": still_from(frame(ava, 2.5), "probe_ava", 900), "caption": "Golden clip ava_hair_bottle"},
                  {"type": "data", "caption": "probe metrics", "data": {k: pr.metrics.get(k) for k in
                   ("width", "height", "fps", "duration", "codec", "pix_fmt", "range", "primaries", "transfer", "hdr", "rotation", "has_audio")}}]

    # ingest: full range source to tv range proxy (ava is yuvj420p, full range)
    ing = run("ingest", {"src": ava}, cache_root=CACHE)
    before = raw_luma(ava, 2.5)
    after = raw_luma(Path(ing.files["proxy"]), 2.5)
    D["ingest"] = [{"type": "image", "src": still_from(side(luma_hist(before, f"source Y as coded: {before.min()}..{before.max()} (full range)"), luma_hist(after, f"proxy Y as coded: {after.min()}..{after.max()} (tv range)")), "ingest_levels"),
                    "caption": f"ava: transform {ing.metrics.get('transform')} ({ing.metrics.get('reason', 'full to tv range')}); proxy luma {ing.metrics.get('levels', {}).get('ymin_min')}..{ing.metrics.get('levels', {}).get('ymax_max')}"}]

    # transcript and shots: the P1 timeline rows
    tl = Image.open(P["P1"] / "bea_closet_bottle/timeline.png").convert("RGB")
    D["transcript"] = [{"type": "image", "src": still_from(tl.crop((0, 0, tl.width, 372)), "transcript_bea"), "caption": "bea_closet_bottle: frames, shots and the aligned words (P1 timeline)"},
                       {"type": "words", "caption": "First words with times (s)", "data": [[w["word"], round(w["start"], 2), round(w["end"], 2)] for w in a_bea["transcript"]["words"][:15]]}]
    ta = Image.open(P["P1"] / "application_split/timeline.png").convert("RGB")
    D["shots"] = [{"type": "image", "src": still_from(ta.crop((0, 0, ta.width, 296)), "shots_application"), "caption": "application_split: three cuts found by TransNetV2 (red marks)"}]

    # beats: on the P5 master, which carries the 100 bpm placeholder bed
    bt = run("beats", {"src": master}, cache_root=CACHE)
    bj = json.loads(Path(bt.files["beats"]).read_text())
    wav = CACHE / "master22k.wav"
    if not wav.exists():
        ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(master), "-ac", "1", "-ar", "22050", media_arg(wav)])
    import wave
    with wave.open(str(wav)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        sr = w.getframerate()
    W, H = 1400, 300
    c = Image.new("RGB", (W, H), (24, 24, 24))
    d = ImageDraw.Draw(c)
    dur = len(x) / sr
    env = np.abs(x[: len(x) // W * W]).reshape(W, -1).max(1)
    for i, v in enumerate(env):
        d.line([(i, H / 2 - v * 110), (i, H / 2 + v * 110)], fill=(120, 140, 160))
    for b in bj["beats"]:
        d.line([(b / dur * W, 30), (b / dur * W, H - 30)], fill=(255, 216, 77), width=1)
    for b in bj["downbeats"]:
        d.line([(b / dur * W, 20), (b / dur * W, H - 20)], fill=(255, 90, 90), width=3)
    d.text((12, 6), f"beats (yellow), downbeats (red): {len(bj['beats'])} beats, {bj['bpm']} bpm, {bj['beats_per_bar']} per bar", font=font(22), fill=(255, 255, 255))
    D["beats"] = [{"type": "image", "src": still_from(c, "beats_master"), "caption": "P5 master (11.4 s): Beat This! on the mix, run for this catalogue"}]

    # faces: boxes, landmarks and the skin mask on one frame
    fc = run("faces", {"src": ava}, cache_root=CACHE)
    fj = json.loads(Path(fc.files["faces"]).read_text())
    fr = fj["frames"][len(fj["frames"]) // 2]
    im = frame(ava, fr["t"])
    sk = np.load(fc.files["skin"])
    skin = np.unpackbits(sk["skin"], axis=-1)[len(fj["frames"]) // 2] if "skin" in sk else None
    ov = im.copy()
    if skin is not None:
        m = Image.fromarray((skin[:, : skin.shape[1]] * 255).astype(np.uint8)).resize(im.size)
        tint = Image.new("RGB", im.size, (255, 80, 160))
        ov = Image.composite(Image.blend(im, tint, 0.45), im, m)
    d = ImageDraw.Draw(ov)
    W_, H_ = im.size
    for f in fr["faces"]:
        x0, y0, bw, bh = f["box"]
        d.rectangle((x0 * W_, y0 * H_, (x0 + bw) * W_, (y0 + bh) * H_), outline=(0, 255, 120), width=6)
        for lx, ly in f.get("landmarks", []):
            d.ellipse((lx * W_ - 9, ly * H_ - 9, lx * W_ + 9, ly * H_ + 9), fill=(0, 255, 120))
    D["faces"] = [{"type": "image", "src": still_from(side(label(im, "frame"), label(ov, "face, landmarks, skin mask")), "faces_ava"),
                   "caption": f"ava: face on {fc.metrics.get('face_share', 0):.0%} of frames, skin share {fc.metrics.get('skin_share')}"}]

    # flow: the field as colour (hue = direction, brightness = speed) on the fastest pair
    bea = golden.path("bea_closet_bottle")
    fl = run("flow", {"src": bea}, cache_root=CACHE)
    z = np.load(fl.files["flow"])
    k = int(np.argmax(z["mean"])) if "mean" in z else len(z["flow"]) // 2
    fs = json.loads(Path(fl.files["summary"]).read_text())
    t = fs["times"][k] if "times" in fs else k / 60
    im = frame(bea, t)
    D["flow"] = [{"type": "image", "src": still_from(side(label(im, f"frame at {t:.2f} s"), label(flow_rgb(z["flow"][k]).resize(im.size), "flow: hue = direction, light = speed")), "flow_bea"),
                  "caption": f"bea, the garment toss: RAFT large; motion mean {fl.metrics.get('motion_mean')}, peak {fl.metrics.get('motion_peak')}, camera share {fl.metrics.get('camera_share')}"}]

    # saliency, tags, analyse: P1 pack
    D["saliency"] = [{"type": "image", "src": still(P["P1"] / "bea_closet_bottle/saliency_strip.jpg", "saliency_bea"), "caption": "bea: the focus point per frame (faces lead)"}]
    D["tags"] = [{"type": "image", "src": still_from(frame(ava, 2.5), "tags_ava", 700), "caption": "ava_hair_bottle"},
                 {"type": "data", "caption": "tags.json (Qwen3-VL-2B, local)", "data": {k: a_ava["tags"][k] for k in ("summary", "tags", "shot_type", "camera", "lighting", "setting")}}]
    D["analyse"] = [{"type": "image", "src": still(P["P1"] / "bea_closet_bottle/timeline.png", "analyse_bea"), "caption": "analyse timeline.png: frames, shots, beats, words, motion and focus on one axis"}]

    # P2
    D["matte"] = [{"type": "video", "src": video(P["P2"] / "ava_matte_1.0_qc_overlay_matte_grey.mp4", "matte_ava_qc", 5, 1200), "caption": "ava, prompts woman + bottle: overlay | matte | over grey (matte 1.0)"},
                  {"type": "image", "src": still(P["P2"] / "strip_old_vs_new.jpg", "matte_old_vs_new"), "caption": "matte 0.2 (P0, top) against 1.0 (bottom): the held jar no longer cut out"}]
    D["cleanplate"] = [{"type": "image", "src": still(P["P2"] / "fal_tests/ava_bria_strip.jpg", "cleanplate_bria_strip"), "caption": "Bria (the default engine): source above, clean plate below, the woman and both bottles removed. Run live in P2, USD 0.69; passes the removal check"},
                       {"type": "video", "src": video(P["P2"] / "fal_tests/ava_bria_cleanplate_0-4.9s.mp4", "cleanplate_bria", 4.9, 720), "caption": "Bria clean plate, 4.9 s"},
                       {"type": "image", "src": still(P["P2"] / "fal_tests/ltx_live_24Nov26/ava_ltx_strip.jpg", "cleanplate_ltx_failed_strip"), "caption": "Same input with LTX 2.3 (opt-in since 1.2): it painted a different woman into the mask. The `remove: person` check flags it (score 0.88 on 4 of 4 frames)"}]

    # P3
    D["track"] = [{"type": "video", "src": video(P["P3"] / "01_label_insert/label_insert_plate_vs_comp.mp4", "track_label_insert", 8, 1200), "caption": "Planar track + mesh pin: a new label follows the turning bottle (plate | comp)"},
                  {"type": "video", "src": video(P["P3"] / "04_extras/stabilise_before_after.mp4", "track_stabilise", 6, 1200), "caption": "mode stabilise: before | after"},
                  {"type": "video", "src": video(P["P3"] / "04_extras/tracked_callout.mp4", "track_callout", 6, 720), "caption": "mode points: tracked callout"}]
    D["depth"] = [{"type": "video", "src": video(P["P3"] / "03_text_behind_subject/depth.mp4", "depth_ava", 3, 720), "caption": "Depth Anything V2 Small, temporally aligned (white = near)"},
                  {"type": "image", "src": still(P["P3"] / "03_text_behind_subject/depth_strip.jpg", "depth_strip"), "caption": "frame | depth"}]
    D["lift"] = [{"type": "video", "src": video(P["P3"] / "02_subject_lift/lift_ava_push.mp4", "lift_ava_push", 3, 720), "caption": "push: subject over a LaMa-filled background"},
                 {"type": "image", "src": still(P["P3"] / "02_subject_lift/lift_ava_push_strip.jpg", "lift_strip"), "caption": "frame, subject, filled background, then the move"},
                 {"type": "video", "src": video(P["P3"] / "02_subject_lift/lift_kling_orbit.mp4", "lift_kling_orbit", 3, 720), "caption": "orbit on an AI shot"}]
    D["composite"] = [{"type": "video", "src": video(P["P3"] / "03_text_behind_subject/text_behind_plate_vs_comp.mp4", "composite_text_behind", 3, 1200), "caption": "Text behind the subject (matte holdout + depth plane), grain and sharpness matched: plate | comp"}]

    # P4
    c4 = P["P4"] / "01_colour_match"
    D["colour"] = [{"type": "video", "src": video(c4 / "A_ava_matched_to_bea/compare.mp4", "colour_match", 5, 1200), "caption": "Shot match (neutral): ava matched to bea, before | hero | after"},
                   {"type": "image", "src": still(c4 / "look_reference/ava_hair_bottle_to_teal_orange/before_reference_after.jpg", "colour_look"), "caption": "method look: before | reference | after, skin protected"},
                   {"type": "image", "src": still(c4 / "mixed_light/lena_window_dusk_auto/before_oneLUT_multiLUT_mask.jpg", "colour_mixed"), "caption": "colour 1.1 mixed light: before | one LUT | one LUT per light region | region matte"}]
    D["time"] = [{"type": "video", "src": video(P["P4"] / "02_speed_ramp/ramp_rife.mp4", "time_ramp", 7.2, 720), "caption": "Speed ramp on the beat with RIFE 4.25 in-betweens and a freeze hold"},
                 {"type": "image", "src": still(P["P4"] / "02_speed_ramp/curve.png", "time_curve"), "caption": "curve.png: speed and source time over output time, beats and holds"},
                 {"type": "video", "src": video(P["P4"] / "03_reframe/working_cut_16x9_to_9x16/source_with_crop_beside_result.mp4", "time_reframe", 8, 1200), "caption": "Reframe 16:9 to 9:16: the source with the virtual camera's crop, beside the result"}]

    # P5
    D["type"] = [{"type": "image", "src": still(P["P5"] / "03_type/9x16_strip.jpg", "type_strip_916"), "caption": "Karaoke captions, all_916 safe zone, word highlight (P5 ad, 9:16)"},
                 {"type": "image", "src": still(P["P5"] / "03_type/4x5_strip.jpg", "type_strip_45"), "caption": "Same words laid out for meta_feed_45 (4:5)"}]
    D["sound"] = [{"type": "image", "src": still(P["P5"] / "04_sound/mix.png", "sound_mix"), "caption": "mix.png: dialogue, ducked music bed, SFX at the cuts; master -14.1 LUFS, -1.6 dBTP"},
                  {"type": "video", "src": video(master, "sound_master", 11.4, 540, audio=True), "caption": "Listen: the P5 master (sound on)"}]
    D["deliver"] = [{"type": "video", "src": video(master, "deliver_916", 11.4, 960, audio=True), "caption": "9:16 master from the EDL (three events, one cutaway), 38 checks passed"},
                    {"type": "video", "src": video(P["P5"] / "01_masters/solaaya_p5_4x5_h264.mp4", "deliver_45", 11.4, 960, audio=True), "caption": "4:5 master from the same EDL"},
                    {"type": "image", "src": still(P["P5"] / "01_masters/solaaya_p5_strip_9x16.jpg", "deliver_strip"), "caption": "Frame strip of the 9:16 master"}]
    # P8.1, from the motion gate pack (round 1)
    it = P["P8"] / "items"
    D["motion"] = [{"type": "video", "src": video(it / "p8_register_9x16/p8_register_9x16_B.mp4", "motion_register", 3.2, 960, audio=True),
                    "caption": "A HyperFrames layer from the motion spec (standard register: word stagger, wind-up, overshoot; pill on beat 4), composited over the packshot"},
                   {"type": "image", "src": still(it / "p8_register_9x16/p8_register_9x16_sheet.jpg", "motion_register_sheet"), "caption": "Calm, standard and bouncy registers, same spec"}]
    D["transition"] = [{"type": "video", "src": video(it / "p8_squircle_shape/p8_squircle_shape_B_9x16.mp4", "transition_squircle", 3.6, 960, audio=True),
                        "caption": "Squircle matte (out): the frame shrinks into a card on beat 3, holds, leaves upward"},
                       {"type": "image", "src": still(it / "p8_gl_transitions/p8_gl_transitions_sheet.jpg", "transition_gl_sheet"), "caption": "GL Transitions host: WhipPan, CrossZoom, Swirl (MIT) at 1440 x 2560 on the GPU"}]
    D["cutplan"] = [{"type": "video", "src": video(it / "p8_stutter_9x16/p8_stutter_9x16_A.mp4", "cutplan_stutter", 3.0, 960, audio=True),
                     "caption": "Stutter hook: six shots in 1.2 s under one held caption, then the hero"},
                    {"type": "image", "src": still(it / "p8_rhythm/p8_rhythm_A_timeline.png", "cutplan_timeline"), "caption": "Cut planner: cuts before (grey) and after (orange) snapping to the beats"}]
    # P8.2, from the transitions gate pack (round 1)
    i2 = P["P82"] / "items"
    D["transition"] = [{"type": "video", "src": video(i2 / "p82_fg_found_9x16/p82_fg_found_9x16_B.mp4", "transition_foreground", 2.6, 960),
                        "caption": "P8.2 foreground wipe, found: the hands rising to the lens carry the cut to the packshot (SAM 2.1 matte, feathered, motion-blurred edge)"},
                       *D["transition"],
                       {"type": "image", "src": still(i2 / "p82_mask_wipes_4x5/p82_mask_wipes_4x5_sheet.jpg", "transition_mask_sheet"),
                        "caption": "P8.2 mask wipes: brand stripes, a squircle opening from the bottle, an ink luma wipe"}]
    D["cutplan"].append({"type": "image", "src": still(i2 / "p82_match_9x16/p82_match_finder_sheet.jpg", "cutplan_match"),
                         "caption": "P8.2 match-cut finder: each candidate's last and first frame, subjects ringed, style and score"})
    D["split"] = [{"type": "video", "src": video(i2 / "p82_split_9x16/p82_split_9x16_C.mp4", "split_grid", 4.0, 960, audio=True),
                   "caption": "2 x 2 collage: panels slide in staggered and swap on each beat, rounded corners, fixed borders"},
                  {"type": "image", "src": still(i2 / "p82_split_9x16/p82_split_9x16_sheet.jpg", "split_sheet"),
                   "caption": "Before and after split, claim panel with a live panel on the beat, and the grid"}]
    return D


def main() -> int:
    MEDIA.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    D = demos()
    cat = R.catalogue()
    missing = [e["name"] for e in cat if not D.get(e["name"])]
    if missing:
        print("no demo for: " + ", ".join(missing), file=sys.stderr)
        return 1
    for e in cat:
        e["demos"] = D[e["name"]]
    data = json.dumps(cat, indent=1, default=str)
    (OUT / "catalogue.json").write_text(data, encoding="utf-8")
    page = (Path(__file__).with_name("p6_catalogue_page.html")).read_text(encoding="utf-8")
    (OUT / "index.html").write_text(page.replace("/*CATALOGUE*/", data.replace("</", "<\\/")), encoding="utf-8")
    size = sum(p.stat().st_size for p in MEDIA.iterdir())
    print(f"{len(cat)} capabilities, {len(list(MEDIA.iterdir()))} media files, {size / 1e6:.1f} MB -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

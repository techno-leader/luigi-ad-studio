"""The engine reference: what Luigi (Claude) reads to pick and call a capability.

Most of it is generated from the registry, so it cannot drift: name, version, summary, input slots, every default
parameter, backends in router order, and the models each call would use with their licence status from
licences.json. NOTES below adds what the code cannot say about itself: when to use a capability, an example call,
its outputs, the QC checks and their thresholds, the runtime measured on the Mac, cost and known limits.

    luigi edit reference            write docs/ENGINE_REFERENCE.md
    luigi edit reference --check    exit 1 if the file is out of date (tests run this too)

Adding a capability means adding its NOTES entry; tests/test_edit_reference.py fails until every registered
capability is documented and the example call validates.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import licences as L
from .registry import all_caps


def _example_sku() -> str:
    """An example SKU from the model registry (data), so the reference names no product of its own."""
    from .product import models as MR

    return next(iter(MR.entries()), "")


def _example_ingredient() -> str:
    """An example ingredient model from the registry (an entry whose brand is "ingredient")."""
    from .product import models as MR

    return next((k for k, v in MR.entries().items() if str(v.get("brand", "")).lower() == "ingredient"), "")


DOC = Path(__file__).resolve().parents[2] / "docs" / "ENGINE_REFERENCE.md"

# Each entry: use (when to pick it), example (inputs and params of a typical call; it must validate), variants
# (other params whose models are listed too), outputs (file key -> what it is), metrics (the ones worth reading),
# qc (what makes qc.ok false, or a note, with thresholds), runtime (Mac mini M5 Pro, measured in the gate packs),
# cost, limits.
NOTES: dict[str, dict] = {
    "probe": {
        "phase": "P1",
        "use": "First look at any clip: size, rate, duration, codec, colour tags, HDR, rotation, audio. Free and instant.",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"probe": "probe.json, the same facts as the metrics"},
        "metrics": "width, height, fps, duration, codec, pix_fmt, range (tv or pc), matrix, primaries, transfer, hdr, rotation, has_audio, vertical",
        "qc": ["ok is false when there is no video stream",
               "note when the transfer is HDR (needs ingest's transform before a grade) or rotation metadata is set"],
        "runtime": "under 1 s",
        "cost": "free",
        "limits": ["reads container tags only; an untagged clip is assumed Rec.709 tv range"],
    },
    "ingest": {
        "phase": "P1",
        "use": "Normalise a clip from any phone into Rec.709 SDR tv range (H.264 proxy, analysis frames, 16 and 22 kHz audio). Every analysis capability runs it for you; call it directly to get the proxy.",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"proxy": "proxy.mp4, H.264 tagged bt709 tv range", "frames": "frames/, JPEG analysis frames at frames_fps",
                    "audio16k": "speech audio (when the clip has sound)", "audio22k": "music audio", "ingest": "ingest.json: probe, transform, frame times",
                    "lut": "the Apple Log to Rec.709 .cube (apple_log only)"},
        "metrics": "transform and why, proxy luma levels (ymin, yavg, ymax), legal-range check",
        "qc": ["ok is false when the proxy's luma falls outside tv range 16..235 (wrong transform)",
               "note when Apple Log is inferred from BT.2020 primaries (confirm on a frame)"],
        "runtime": "1.4 to 2.5 s for a 5 s 1080x1920 clip",
        "cost": "free",
        "limits": ["transform auto picks none, range, hlg, pq or apple_log from probe's tags; force it with `transform` when tags lie"],
    },
    "transcript": {
        "phase": "P1",
        "use": "Words with start and end times, for cutting on words, captions (type) and the mix's speech regions (sound).",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"transcript": "transcript.json: language, speech, aligned, text, words [{word, start, end, score, aligned}], segments",
                    "stats": "worker timings", "log": "worker log"},
        "metrics": "words, wpm, aligned_share, low_score_words, language, device, peak_gpu_mb",
        "qc": ["ok is false when English words are aligned but under 80% of them aligned",
               "note when the silence guard finds no speech, or speech-level audio gives no words (music or noise)"],
        "runtime": "about 5 s for 5 s of speech on MPS (fp16); under 0.1 s when there is no speech",
        "cost": "free",
        "limits": ["no diarisation (one speaker assumed)", "only English gets wav2vec2 forced alignment; other languages keep Whisper's word times"],
    },
    "shots": {
        "phase": "P1",
        "use": "Find hard cuts and gradual transitions in a clip (to respect them, split footage, or reset a reframe camera).",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"shots": "shots.json: cuts [{frame, time, p}], shots [{start, end, start_s, end_s}], transitions", "probs": "shots.npz, per-frame probabilities"},
        "metrics": "shots, cuts, transitions, mean shot length",
        "qc": ["always ok; a cut needs p >= threshold (0.5) and shots are at least min_shot_frames (6) long"],
        "runtime": "2 to 3 s for a 5 s clip",
        "cost": "free",
        "limits": ["fast whip pans can read as cuts; raise threshold if so"],
    },
    "beats": {
        "phase": "P1",
        "use": "Beats, downbeats and bpm of a clip's music, so cuts and speed ramps land on the beat (time, sound use it).",
        "example": {"inputs": {"src": "music_video.mp4"}, "params": {}},
        "outputs": {"beats": "beats.json: beats [s], downbeats [s], bpm, beats_per_bar, music", "log": "worker log"},
        "metrics": "beats, downbeats, bpm, interval_cv (steadiness), music",
        "qc": ["always ok; note when the clip has no audio"],
        "runtime": "1 to 4.5 s for a 5 s clip",
        "cost": "free",
        "limits": ["takes a video container; an audio-only file must be wrapped first (sound does this itself)", "speech-only clips return music false and no beats"],
    },
    "detect": {
        "phase": "B6",
        "use": "Boxes for short noun phrases (a bottle, a jar, subtitles) on frames sampled a few times a second: keeps captions off the product, and finds text burned into a take.",
        "example": {"inputs": {"src": "take.mov"}, "params": {"phrases": ["bottle"], "fps": 2.0}},
        "outputs": {"detect": "detect.json: per sampled frame, boxes in source pixels with score and phrase"},
        "metrics": "frames, frames_with_boxes",
        "qc": ["always ok; a phrase that finds nothing gives frames with no boxes"],
        "runtime": "about 0.5 s a sampled frame per phrase on Apple silicon (MPS)",
        "cost": "free (local Grounding DINO)",
        "limits": ["boxes, not masks", "a phrase the model does not know well (text, label) gives loose boxes: callers filter by shape and repetition"],
    },
    "faces": {
        "phase": "P1",
        "use": "Faces, five landmarks and the main face's track per analysis frame, plus a face-seeded skin mask (colour, time and saliency use it).",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"faces": "faces.json: per frame faces with normalised boxes, landmarks, scores, skin share", "skin": "skin.npz, bit-packed skin masks"},
        "metrics": "face_frames, face_share, max_faces, main_face_area, main_face_centre, skin_share",
        "qc": ["always ok; a face needs score >= 0.7; notes when no face is found or the skin model was never seeded"],
        "runtime": "0.4 to 0.6 s for a 5 s clip (CPU)",
        "cost": "free",
        "limits": ["the skin mask is a grading guide, not a matte", "profile and heavily occluded faces are missed"],
    },
    "flow": {
        "phase": "P1",
        "use": "Optical flow between frames and motion per frame (camera against subject). Used for pacing, saliency, matte's temporal filter.",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"flow": "flow.npz: flow float16 (N-1, 2, h, w), mag, mean, p95, camera, residual", "summary": "flow.json: times and per-pair statistics"},
        "metrics": "motion_mean, motion_peak (share of frame width per second), camera_share",
        "qc": ["always ok"],
        "runtime": "15 to 25 s for 5 s at 60 fps (512 px long side), 2.2 GB GPU peak",
        "cost": "free",
        "limits": ["fields are at a quarter of the analysis size (field_scale 0.25)"],
    },
    "saliency": {
        "phase": "P1",
        "use": "One focus point per frame (where the eye goes), for eye-trace scoring of cuts and as a reframe fallback.",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"saliency": "saliency.json: per frame t, x, y (0..1), confidence, leading cue", "maps": "saliency.npz", "strip": "strip.jpg, frames with the focus point"},
        "metrics": "travel_per_s, confidence_mean, lead_share per cue",
        "qc": ["always ok"],
        "runtime": "about 0.1 s once faces and flow are cached (they run first if not)",
        "cost": "free",
        "limits": ["a fusion of faces 0.45, motion 0.25, contrast 0.20, centre 0.10; no saliency network (licences)",
                   "the contrast cue fires on frame edges and thin text; time's own interest map is better for product framing"],
    },
    "tags": {
        "phase": "P1",
        "use": "A one-line description and search tags for the footage registry.",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "variants": [{"model": "qwen3-vl-4b"}],
        "outputs": {"tags": "tags.json: summary, tags, subjects, products, setting, shot_type, camera, lighting, people, actions, text_on_screen, raw"},
        "metrics": "parsed, tags, summary, peak_gpu_mb",
        "qc": ["ok is false when the model's reply is not JSON (raw text kept)"],
        "runtime": "8 to 14 s a clip, 4.7 GB GPU peak (2B model)",
        "cost": "free",
        "limits": ["product names are read off the label and can be misspelt (one letter dropped from a name)", "6 frames only: fine for a shot, thin for a long clip"],
    },
    "analyse": {
        "phase": "P1",
        "use": "All of P1 in one call: ingest, transcript, shots, beats, faces, flow, saliency, tags. Each part is cached on its own.",
        "example": {"inputs": {"src": "take.mov"}, "params": {}},
        "outputs": {"analysis": "analysis.json: clip facts, every part's result, file paths, timings per part", "timeline": "timeline.png: frames, shots, beats, words, motion, focus on one axis"},
        "metrics": "per-part summaries and timings",
        "qc": ["ok is false when any part failed (the rest still run and are reported)"],
        "runtime": "about 45 s for a 5 s 60 fps clip cold (flow 20 s and tags 12 s are most of it); seconds when cached",
        "cost": "free",
        "limits": ["`parts` and `params` (per part) narrow it; a failed part is reported, not retried"],
    },
    "matte": {
        "phase": "P2",
        "use": "An alpha matte of the subjects from a text prompt, box or points: cut-outs, text behind subject, holdouts, the mask cleanplate needs.",
        "example": {"inputs": {"src": "take.mov"}, "params": {"objects": [{"prompt": "woman"}, {"prompt": "bottle", "frame": 120}], "start": 6.0, "end": 11.0}},
        "variants": [{"tracker": "sam3"}, {"tracker": "edgetam", "matting": "vitmatte-small", "flow": "raft_small"}, {"matting": "birefnet"}],
        "outputs": {"cutout": "cutout.mov, ProRes 4444 straight alpha with unmultiplied foreground colour", "mask": "mask.mp4, the hard mask (cleanplate's input)",
                    "mattes": "alpha PNG per frame", "fg": "foreground colour per frame", "strip": "strip.jpg", "qc_sheet": "qc_sheet.jpg (overlay, matte, over grey, edge zoom, chatter)",
                    "qc_video": "qc.mp4 (overlay | matte | over grey)", "stats": "per-frame stats"},
        "metrics": "coverage, edge change, chatter_mean (motion-compensated boil), low_confidence_frames, reprompts, timings, peak_mb; P7: absent_runs (frames the subject was out of frame), picture_cuts, empty_frames_all and coverage_jumps_all (before the presence rule)",
        "qc": ["ok is false when a frame has no subject, coverage jumps over 50% between frames (lost or swapped object), or frames were never tracked",
               "P7 (1.1) `presence` may_leave (default): a subject may enter and leave the frame. An empty run passes when the frame next to it shows the subject at a frame edge as a sliver (<= 2% of the frame) or at the end of a real shrink (<= 10% and under 0.9 of the frame before); an empty run may also begin or end on a picture cut, and a coverage jump on a cut passes (the shot changed); a subject that vanishes from the middle of the frame mid-shot, or half the frame vanishing at once, still fails. `presence` always is the 1.0 rule",
               "information: low-confidence frames, re-prompts, new instances and out-of-frame runs (look in qc.mp4)"],
        "runtime": "5.5 to 9.5 min for 5 s at 30 to 60 fps on MPS (SAM 2.1 large + ViTMatte base), 6.5 to 10.7 GB peak; EdgeTAM proxy about 3.5 min",
        "cost": "free locally; fal SAM 3.1 USD 0.01 per 16 frames (about USD 0.10 for 150 frames)",
        "router": "auto: local-cuda, else local-mps, else local-cpu; fal only when named (`--backend fal`) or there is no ML environment. tracker auto = SAM 2.1 locally, SAM 3.1 on fal",
        "limits": ["SAM 2.1 follows one instance per prompt: use tracker sam3 when a prompt means several (both hands, split screens)",
                   "SAM 3 local needs its gated weights; SAM 3.1 local needs CUDA (laptop)",
                   "objects entering mid-shot need a `frame` where they are clearly visible",
                   "non-commercial matting models (MatAnyone 2 and others) are refused unless --mode rd"],
    },
    "cleanplate": {
        "phase": "P2",
        "use": "Remove an object from a shot given its mask video (white = remove), for example to put a new product or type where a person was. Pass `remove` so QC checks the object is really gone.",
        "example": {"inputs": {"src": "take.mp4", "mask": "mask.mp4"}, "params": {"remove": "person"}},
        "variants": [{"engine": "ltx", "prompt": "an empty sofa"}],
        "outputs": {"cleanplate": "cleanplate.mp4 at the source size and rate", "mask_sent": "the grown mask as sent", "strip": "strip.jpg, source over clean plate", "response": "fal's response"},
        "metrics": "engine, frames_in, seconds_in, seconds_out, change_outside_mask, seed; with `remove`: removal_checked, still_there (best detection score inside the mask), frames_still_there, frames_checked",
        "qc": ["ok is false when the plate's length differs from the input by over 0.25 s, or the picture outside the mask changed by over 0.06 (comp only the masked area back)",
               "with `remove`: ok is false when Grounding DINO finds that phrase on the plate with score >= 0.35 and at least half its box inside the mask (the engine put the object, or a new one like it, back). On ava it flags the LTX plate (0.88 on 4 of 4 frames) and passes the Bria one",
               "without the ML environment the removal check is skipped and the metrics say so"],
        "runtime": "hosted: bria about a minute plus fal's queue; ltx 246 s for 4.9 s; the removal check adds a few seconds locally",
        "cost": "bria (default): USD 0.14 a second (USD 0.69 for 4.9 s). ltx (opt-in): USD 0.0024075 per generated megapixel, about USD 0.27 for 5 s of 9:16 at 720p. Reserved on the ledger first; a ledger is required. The removal check is local and free",
        "router": "fal only (FAL_KEY) for the engine; the removal check runs Grounding DINO in the local ML environment",
        "limits": ["bria takes clips under 5 s and is sent at 30 fps; ltx sends 720p at 24 fps, at most 6 s",
                   "ltx is opt-in: on its first live run (ava, 24 Nov 2026) it painted a different woman into the person-shaped mask instead of the empty hallway; untested on small objects",
                   "where nothing real was ever visible the engine invents background (fine behind type, not a record of the room)",
                   "engine void is refused: fal retired it (HTTP 410)"],
    },
    "track": {
        "phase": "P3",
        "use": "Planar track and corner pin (a new label on a moving bottle), point tracks with callouts, or stabilise.",
        "example": {"inputs": {"src": "take.mov", "graphic": "label.png"},
                    "params": {"start": 3, "end": 5, "frame": 0, "quad": [[410, 880], [720, 895], [705, 1360], [390, 1345]], "strips": 3, "rows": 2}},
        "outputs": {"pinned": "pinned.mov, the graphic corner-pinned, ProRes 4444 straight alpha, motion blurred (planar with graphic)",
                    "preview": "preview.mp4, pin or callouts over the shot", "callout": "callout.mov (points)", "stabilised": "stabilised.mp4 and compare.mp4 (stabilise)",
                    "track": "track.npz", "summary": "track.json", "qc_video": "qc.mp4 with the track and its confidence", "strip": "strip.jpg"},
        "metrics": "per-frame confidence, low_confidence_frames, ECC fit, corner jitter",
        "qc": ["ok is false when over 10% of frames track with low confidence"],
        "runtime": "60 frames: 17 s planar with ECC on a 3 x 2 grid, plus 14 s for the motion-blurred mesh pin (CPU)",
        "cost": "free",
        "limits": ["read the reference quad on a zoomed full-panel view; a few pixels off shows",
                   "no long-occlusion point tracker (CoTracker 3 is non-commercial)"],
    },
    "depth": {
        "phase": "P3",
        "use": "Depth per frame for composite's depth planes (text behind part of the scene), a far-to-near layer split, or a depth push in lift.",
        "example": {"inputs": {"src": "take.mov"}, "params": {"end": 2.5}},
        "outputs": {"depth": "depth.npz: disparity float16 (n, h, w), 0 far, 1 near", "depth_video": "depth.mp4, grey luma matte", "strip": "strip.jpg",
                    "layers": "layers/ L1 far .. Ln near RGBA", "layers_sheet": "layers.jpg", "parallax": "parallax.mp4 (when parallax is set)", "summary": "depth.json"},
        "metrics": "flicker before and after the temporal filter, layer thresholds and shares, peak_gpu_mb",
        "qc": ["ok is false when depth flickers over 0.03 mean change per frame (raise temporal, or check for cuts)"],
        "runtime": "75 frames in 7 s on MPS, 2.2 GB peak",
        "cost": "free",
        "limits": ["Depth Anything V2 Small only (Base and Large are non-commercial)", "relative depth, not metric",
                   "for the photo-widget move use lift, not the depth-band parallax"],
    },
    "lift": {
        "phase": "P3",
        "use": "Subject lift for a 2.5D move like a phone photo widget: matte alpha over a LaMa-filled background, then push, orbit or pan.",
        "example": {"inputs": {"src": "take.mov", "matte": "cutout.mov"}, "params": {"move": "push", "seconds": 3}},
        "outputs": {"lift": "lift.mp4", "subject": "subject.png, straight RGBA", "background": "background.png, filled", "fill_mask": "fill_mask.png",
                    "strip": "strip.jpg", "qc_sheet": "qc_sheet.jpg (fill outlined, edge zooms)"},
        "metrics": "filled_share, inpaint_s, overscan, move start and end, subject_share",
        "qc": ["always ok; note when the fill covers over 60% of the frame (look at the filled background)"],
        "runtime": "LaMa 1.2 to 2.8 s (4.8 GB peak); a 3 s move 40 to 55 s on MPS",
        "cost": "free",
        "limits": ["one frame, not a moving shot", "the matte must be made from the same start (or set matte_frame)"],
    },
    "composite": {
        "phase": "P3",
        "use": "Stack layers over a plate: videos with alpha, stills or text, behind the subject (holdout) or a depth plane, with light wrap, relight, levels, grain and sharpness matched.",
        "example": {"inputs": {"plate": "take.mov", "holdout": "cutout.mov", "depth": "depth.npz"},
                    "params": {"end": 2.5, "layers": [{"text": "GLOW", "font": "condensed", "size": 560, "y": 520, "behind": True, "grain": True, "sharpness": True}]}},
        "outputs": {"master": "the comp, H.264 (and ProRes 422 HQ with master true)", "strip": "strip.jpg", "qc_sheet": "qc_sheet.jpg", "qc_video": "qc.mp4, plate against comp"},
        "metrics": "per layer grain, edge sigma and relight figures; plate_grain, plate_edge_sigma",
        "qc": ["ok is false when the depth input has fewer frames than the comp (the last depth frame is held)"],
        "runtime": "0.6 to 1.1 s a frame at 1080x1920; about 4 s a frame with relight and levels",
        "cost": "free",
        "limits": ["make the matte, pin and depth with the same start, end and fps as the comp so they line up",
                   "edge softening only matches soft or AI plates (phone plates measure crisper than a clean edge)"],
    },
    "colour": {
        "phase": "P4",
        "use": "Shot match to a hero clip or still (neutral, mkl, reinhard) or a reference look, skin-line correction, mixed-light balance; all baked into a .cube Premiere can use. Product-safe since P7 (1.2): the product's colours are checked before and after.",
        "example": {"inputs": {"src": "creator_b.mov", "hero": "creator_a.mov"}, "params": {}},
        "variants": [{"method": "look"}, {"product_colours": [{"name": "oil", "hex": "#C8871E"}], "white_point": [0.1, 0.05, 0.3, 0.15]}],
        "outputs": {"graded": "graded.mp4 (exactly the LUT applied by ffmpeg)", "match": "match.cube, 33 points Rec.709", "compare": "compare.jpg (before, hero, after)",
                    "compare_video": "side-by-side video", "vectorscope": "vectorscope.png", "regions": "one .cube per light region and segment (mixed light)",
                    "matte": "region weight matte video (mixed light)", "stacking": "STACKING.md, Premiere and Resolve set-up (mixed light)"},
        "metrics": "skin_hue_before and after, skin_error, delta_e, lighting (single or multi), light_spread, light_white_angle, look errors before and after; P7: product_shift_max (CIEDE2000), product_failed, wb_source (neutral set, declared, or kept), skin_source (face or matte), skin_window (half width of the skin-line rotation)",
        "qc": ["ok is false when the face's skin hue ends more than skin_tolerance (5 degrees) off the skin line (123 degrees)",
               "P7: ok is false when a declared product colour (`product_colours`: hex, box, optional ref swatch) moves more than product_tolerance (8 dE00; loosened from 5 after the P7 gate review) and not toward its reference; auto-found colours (the frame's dominant saturated non-skin colours) only add a note",
               "P7: white balance is kept (no gains) when a side has no neutrals: its near-neutral set has chroma over neutral_max_chroma (10) and the frame is one colour family (hue resultant >= 0.95 over >= 70% of pixels), e.g. an oil macro; `white_point` / `hero_white_point` (#RRGGBB or a box) declare one",
               "P7: skin protection (look) only where there is skin (face, or a `skin_mask` matte); `skin_fallback` true restores the 1.1 default range, which also held amber oil, gold and wood back from the look",
               "P7: the skin-line rotation's window is measured on the skin (2.5 hue SDs, 12 to 32 degrees) and fades out colours far more saturated than the skin, and declared product colours are never rotated",
               "notes when the skin correction hit skin_max (15 degrees), no face skin was found, or no hero was given",
               "mixed light needs both cues: light-field spread >= 9.5 degrees and the two zones' white surfaces >= 13 degrees apart"],
        "runtime": "about 10 s for a 5 s clip; mixed light 25 to 35 s; subject split about 2 min (runs matte at 12 fps, half size)",
        "cost": "free",
        "router": "auto: an ML backend (faces for the skin line); `local` only when there is no ML environment (no face, no skin check)",
        "limits": ["statistical transfer (mkl, reinhard) follows scene content; neutral is the default for creators",
                   "the mixed-light detector is a heuristic with margins of a few degrees; `lighting` single or multi overrules it",
                   "skin is measured on the face, or on a `skin_mask` matte (a shoulder or palm without a face)",
                   "product colours are checked on the analysis frames; a .cube cannot hold a colour back in one place only, so a label that shares the skin's hue and chroma moves with the skin"],
    },
    "time": {
        "phase": "P4",
        "use": "Retime (constant speed, eased ramps keyed to beat:N or bar:N, freeze holds, RIFE in-betweens) and reframe to 9:16, 4:5, 1:1 or 16:9 with a virtual camera that follows a face, the picture's interest, a named target (P7) or whole panes of a split frame (P7).",
        "example": {"inputs": {"src": "take.mov", "music": "track.wav"},
                    "params": {"keys": [{"at": "beat:5", "speed": 1}, {"at": "beat:6", "speed": 0.25}, {"at": "beat:10", "speed": 0.25}, {"at": "beat:11", "speed": 1}]}},
        "variants": [{"aspect": "9:16"}, {"interp": "blend"}, {"aspect": "1:1", "target": [{"prompt": "hand", "to": 2.8}, {"prompt": "bottle", "from": 2.8, "land": True}]}],
        "outputs": {"video": "time.mp4", "timemap": "timemap.json, per output frame source time, kind, crop", "curve": "curve.png (speed, source time, beats, keys, holds)",
                    "strip": "strip.jpg", "maps": "reframe sheet and camera path plots (with aspect)"},
        "metrics": "frames, inbetween_share, speed_min and max, hold_frames, bpm, per_frame_s; reframe: face_inside_share, interest_kept (mean, min), camera per shot (lock, follow, panes, land); P7: panes per shot, pane_cut_share, target_kept, landings",
        "qc": ["ok is false when a reframe cuts the main face on over 10% of frames (face_inside_share < 0.9)",
               "P7: with no face leading, ok is false when the crop keeps under interest_min (80%) of the best window's interest on average or under interest_floor (50%) on any frame",
               "P7: split and stacked frames (borders on halves, thirds or quarters, found per shot) are cropped as whole-pane blocks (trim <= 18% at the block's outer edges); ok is false when the crop cuts through a pane on over 10% of frames (panes off, or a block that does not fit)",
               "P7: `target` segments ({prompt or input target/target2, from, to, land}) lead the camera instead of the largest face; ok is false when the crop keeps under 80% of the target's mask, or a landing ends over 15% of the crop off it",
               "notes: blend in-betweens double moving edges; speeds over 1.5x skip frames"],
        "runtime": "RIFE 0.09 s an in-between at 1080x1920; a 7 s ramp at 60 fps about 25 s; a 16 s 16:9 to 9:16 reframe about 40 s",
        "cost": "free",
        "router": "auto: an ML backend (RIFE, faces, saliency); `local` only when there is no ML environment (blend or nearest in-betweens)",
        "limits": ["no person segmentation in the reframe: burned-in text outside the crop is cut",
                   "a prompt target runs matte (10 fps, 960 px) on its segment: about a minute per second of footage on MPS",
                   "pane detection wants straight, still borders; a grid whose tiles slide more than about 1% of the frame is treated as one picture",
                   "fast sections skip frames without synthetic motion blur", "source audio is dropped when the time map is not plain speed 1"],
    },
    "type": {
        "phase": "P5, P9",
        "use": "Captions and on-screen text as one system: caption styles by name (`preset`, picked for the brand's category and the ad's motive; no default), ad text blocks (`elements`: line, hook, rating, offer, claim, callout, counter) with marks and one entrance/exit per film, Hebrew and CEE lines; burned in and as a ProRes 4444 layer. Without preset and elements it is the P5 karaoke renderer.",
        "example": {"inputs": {"src": "cut.mp4", "transcript": "words.json"}, "params": {"placement": "all_916", "emphasis": ["soft"], "titles": [{"text": "Shop now", "start": 9, "end": 11}]}},
        "variants": [{"preset": "karaoke.dim_to_white", "captions": "auto", "width": 1440, "motion": {"in": "premium_drift", "out": "fade"},
                      "elements": [{"kind": "rating", "quote": "Softer in a week.", "stars": 4.8, "reviews": 12400, "start": 2, "end": 6}]},
                     {"lang": "he", "elements": [{"kind": "line", "text": "שמן גוף 50% הנחה", "start": 0, "end": 3}]}],
        "outputs": {"overlay": "overlay.mov, ProRes 4444 straight alpha", "burned": "burned.mp4, H.264 with the source audio", "srt": "captions.srt",
                    "captions": "captions.json (pages, lines, words, boxes)", "safe": "safe.json (every frame's type box against the zone)", "strip": "strip.jpg"},
        "metrics": "pages, words, max_cps, first_caption, safe_ok, safe_on (other placements it is also safe on); P9: elements, suppressed_pages, lints, fonts, shaded, placed_moves, face_rule",
        "qc": ["ok is false when any frame's type box leaves the placement's safe rectangle",
               "note when a page reads over 22 characters a second, or the transcript has no words",
               "P9 rework: no text on a face or over a product named in `objects` (a placement rule, faces from YuNet when the local ML environment is here, or the `faces` input): a block moves to the nearest clear band (up, down, then sideways), then is set at 85% and 72%; when nothing clears, ok is false with `text over a face` and the note says to pick another segment. Caption pages move the same way, shrink to 80% and 65% (never under 1.8% cap height), and only then hand off",
               "P9 rework: blocks are held for their reading time (entrance + 0.6 s + words at 3 a second, counts and reviewer lines at half weight) up to the next block or the clip end, with a note when that is short; fine print and legal lines go to the bottom of the safe zone; no default shadows: bold or loud text (700+, numbers, stroked) never gets one; light text gets a soft, wide shadow tinted to a dark tone of the scene, at the lowest opacity that reaches 4.5 : 1 (3 : 1 at 3% cap height and up), only when the picture under it falls short; no dark boxes",
               "P9: the render fails when a font has no glyph for a character it must draw (cmap check; stars are shapes); lints (footnote under 1.5% cap height, caption under 1.8%, CTA below the platform line, one role in two styles, more than one entrance or exit, a page across a cut) are notes with `lint: warn` and make ok false with `lint: fail`"],
        "runtime": "seconds for a 10 s cut (it runs inside deliver's 73 s for the 11 s P5 ad, two aspects)",
        "cost": "free",
        "limits": ["bundled OFL fonts, or brand fonts by path with a licence entry; colour emoji from the bundled Noto Color Emoji (OFL)", "placements: tiktok, reels, shorts, all_916 (safe on all three), meta_feed_45",
                   "pages come from word times (sentences timing); `sentences: punctuation` is the v1 rule",
                   "P9.1: shaping by HarfBuzz (uharfbuzz 0.57) when installed: kerning, ligatures, mark positioning, the font's tnum, OpenType `features` per style, Hebrew runs right to left; without it Pillow's basic layout (kern table only, no ligatures); bidi covers ad lines (no embeddings, no Arabic shaping)",
                   "P9.1: colour emoji from the bundled Noto Color Emoji (CBDT bitmaps scaled to 0.82 em; sequences, flags and keycaps formed by HarfBuzz, the first emoji of a sequence without it); `emoji` attaches emoji to caption words (needs a preset)",
                   "P9 rework: a callout can `follow` a named object (matte on the local ML backend, never hosted); elements marked `behind` are cut by the person matte; `kind: image` with `at_word` puts a picture behind the speaker when a word is spoken (the picture itself comes from the call: generation or stock is not wired in)",
                   "P9 rework: weights are kept in a readable band per size (stem / cap height 0.13 under 2% cap, 0.11 under 5%, at most 0.27; Hebrew under 5% 0.14 to 0.21); `legible: false` on a style opts out",
                   "P9 rework: face boxes come from analysis frames (YuNet misses heads turned away, so a block's window takes the union of the frames around it); object and person mattes take minutes per 10 s on this Mac"],
    },
    "sound": {
        "phase": "P5",
        "use": "The mix of a cut: each source treated by its role (dialogue, product, ambience; P7), music ducked under speech but kept audible and dipped under product sounds, SFX at cuts and beats, stems, master at -14 LUFS.",
        "example": {"inputs": {"src": "cut.mp4", "transcript": "words.json"}, "params": {"cuts": [5.7, 8.9], "sfx": {"events": [{"at": "downbeat:4", "kind": "hit"}]}}},
        "variants": [{"role": "product"}, {"roles": [{"start": 0, "end": 3.2, "role": "dialogue"}, {"start": 3.2, "end": 6.0, "role": "product"}]}],
        "outputs": {"mix": "the master mix WAV", "stem_dialogue": "dialogue stem (dialogue role and voice)", "stem_music": "music stem",
                    "stem_sfx": "effects stem: synthesised SFX, product and ambience (dialogue + music + effects = the mix)",
                    "stem_product": "product sounds (part of the effects stem)", "stem_ambience": "ambience (part of the effects stem)",
                    "preview": "preview.mp4, the picture with the mix", "plot": "mix.png", "report": "sound.json (speech, beats, sfx placed, loudness)"},
        "metrics": "master I (LUFS) and TP (dBTP), muxed preview loudness, stems_null_db, limiter gain reduction; P7: src_role, voiced_share, product_events, duck_db_used, duck_floor_raised_db, speech_lufs, music_under_speech_lufs, product_over_music_lu; 1.2: product_follow (still_share), ambience_target_lufs",
        "qc": ["ok is false when the master or the muxed preview is more than 0.5 LU from the target (-14) or true peak is over -1 dBTP",
               "P7 roles: dialogue is high-passed, compressed and levelled to -18 LUFS and its speech ducks the music; product (clicks, pours, rubs) gets only a 30 Hz rumble cut, is levelled to -18 LUFS and dips the music by duck.product_db (-12 dB since 1.2) while it plays, except under speech, where the floored speech dip rules, sounds closer than product_merge (0.6 s) sharing one dip; with a video src it follows the picture's local motion (product_follow motion, 1.2): silent when the picture is still, louder with more movement over follow_range_db (18 dB); ambience is levelled to -36 LUFS and at least ambience_below_music_lu (10 LU) under the music, and ducks nothing. role auto: dialogue when the transcript has words or the sound is voiced like speech, ambience when it is steady (music or a finished mix), else product. Without a transcript the VAD runs on the dialogue role only",
               "P7: the dip under speech is made shallower until the music under speech measures at least the floor: duck.floor_lufs (-29 LUFS) and at most duck.max_below_lu (6 LU since 1.2; 10 LU was still inaudible on review) under the speech, whichever is higher (before the master gain); ok is false when it still cannot (the bed itself is too quiet), or a product sound sits under the music where it plays"],
        "runtime": "seconds for a 10 s cut (inside deliver's 73 s for the P5 ad)",
        "cost": "free",
        "limits": ["a music file needs `music_licence` naming its licences.json entry; without music the placeholder bed is our own synth; `voice`, `product` and `ambience` stems need `licences`",
                   "role auto reads speech from voicing: a creator singing or humming reads as dialogue; set `role` or `roles`",
                   "SFX are synthesised placeholders (whoosh, hit), not a sound library"],
    },
    "deliver": {
        "phase": "P5",
        "use": "An EDL in, the finished ad out: per-aspect masters (H.264 and ProRes 422 HQ), captions, stems, SRT, and the Premiere package (FCP7 XML, FCPXML) with verification.json.",
        "example": {"inputs": {"edl": "edl.json", "v1": "hook.mov", "v2": "proof.mov", "v3": "packshot.mov"},
                    "params": {"name": "spring_ad", "xml_roots": {"mac": "/path/where/the/package/lives"}}},
        "outputs": {"master_<aspect>_<kind>": "masters per aspect, h264 and prores", "strip_<aspect>": "a 12-frame strip per master", "srt": "captions.srt",
                    "verification": "verification.json: every check, every model and asset with its licence", "report": "the package folder (media, layers, stems, xml, IMPORT.md)"},
        "metrics": "seconds, events, cutaways, masters, lufs and true_peak per master, checks, failed, xml",
        "qc": ["ok only when every check passes: loudness within 0.5 LU of -14 and TP <= -1 dBTP on each muxed master; durations; sizes; no frozen frames over 1.2 s or black over 0.3 s; type in the safe zone; SRT inside the film; stems within 0.05 s; each XML reads back through OTIO; every licence ok or api",
               "P7 (1.1): an EDL event or cutaway with `\"hold\": true` declares a still or packshot: a freeze inside it passes (listed as declared); an undeclared freeze still fails. `\"role\"` (dialogue, product, ambience) per event is passed to sound",
               "P8.1 (1.2): motion layers (m1 to m4, a `motion` render) are burned into the masters under the captions and placed on track V3 motion (captions move to V4)"],
        "runtime": "73 s for the 11 s P5 ad, two aspects, 38 checks",
        "cost": "free",
        "limits": ["OpenTimelineIO has no Python 3.14 wheel: on 3.14 the XML step is skipped and said so",
                   "pass `xml_roots` per machine (mac, win) so Premiere finds the media; Windows paths are written file://localhost/D%3a/..."],
    },
    "motion": {
        "phase": "P8.1, P8.4",
        "use": "Graphic motion layers (type scenes, shapes, badges, image layers) from one motion spec: keyframes, eases (CSS bezier, GSAP names, springs), anchors beat:N / bar:N / word:N / cut:N, a per-film register (calm, standard, bouncy), anticipation, overshoot, lag and stagger. HyperFrames renders it headless to ProRes 4444 with alpha; hand the .mov to composite (l1 to l4) or to deliver (m1 to m4, its own track).",
        "example": {"inputs": {"plate": "shot.mov", "beats": "beats.json"},
                    "params": {"spec": {"register": "calm", "duration": 3.0, "layers": [
                        {"id": "line", "kind": "text", "text": "Made for slow mornings", "box": [0.08, 0.7, 0.84, 0.08],
                         "style": {"font": "Newsreader", "size": 0.034, "color": "#fff8ee"},
                         "tracks": {"opacity": [{"t": "beat:2", "v": 0}, {"t": "beat:2+0.4", "v": 1}],
                                    "y": [{"t": "beat:2", "v": 0.02}, {"t": "beat:2+0.5", "v": 0, "ease": "default"}]}}]}}},
        "outputs": {"motion": "motion.mov, ProRes 4444 with straight alpha (yuva444p10le) at the plate's fps and size", "preview": "preview.mp4 over the plate or a checkerboard",
                    "strip": "four frames", "resolved": "resolved.json: the spec with every anchor in seconds and every ease resolved (what both renderers read)",
                    "hits": "hits.json: hit points for sound, laid later", "project": "project/index.html, the HyperFrames composition (open it in HyperFrames Studio)", "log": "HyperFrames' log"},
        "metrics": "frames, fps, width, height, duration, layers, hits, register, hyperframes version, blur_max_speed_px, blur_fast_frames, blur_unblurred_fast_frames",
        "qc": ["ok is false when the frame count is off by more than one frame or the render has no transparent pixels (alpha lost)",
               "note when fast movers (over 10 px per frame at 1080 wide) carry under a quarter of the smear the shutter should give, or when HyperFrames' alpha looked premultiplied (fixed)"],
        "runtime": "about 4 s for 1 s at 540 x 960; see the P8.1 gate pack for 1440 x 2560",
        "cost": "free (HyperFrames is Apache-2.0, no render fee; Node and headless Chrome run locally)",
        "limits": ["needs the runtime under LUIGI_MOTION_RUNTIME (default ~/Claude code/luigi_motion_runtime): `python -m luigi.edit.motion.hyperframes setup` installs HyperFrames 0.9.94 and GSAP there (no sudo); telemetry is off",
                   "layer kinds: text, rect, image (P8.1); model and sprite (P8.4: GLB products and ingredient pieces drawn by three.js, MIT, in the same HyperFrames render; the `product` capability builds them from the model registry); per-letter type, text on path, type as image, data motion and UI mockups are the typemotion capability (P8.3); a text layer's style takes `text_role` (the text rules' role: size into its px range, its weights). No Lottie (both Lottie items skipped)",
                   "fonts: the bundled OFL faces only (Newsreader, Open Sans, Montserrat ...); a brand font needs its file and licence first",
                   "macOS has no system ffprobe: a shim over the engine's ffmpeg answers HyperFrames' three probe calls",
                   "round 1 picks (Ravindra, 25 Nov 2026): the standard register is the film default (calm and bouncy stay selectable; any register as the film needs); motion blur on by default, 180 degree shutter, 8 samples"],
    },
    "transition": {
        "phase": "P8.1, P8.2, P8.4",
        "use": "A designed move between two plates at full resolution, written in the motion spec (register, anchors, hit points): the squircle matte; the foreground wipe (a subject passing near the lens carries the cut: found, on the subject's matte, or added, a cut-out flown across; a squircle on the subject's bounding path when the matte is weak); stripe, shape and luma or ink wipes; whip pan and zoom-through as footage operations; flash, light leak and displacement smear; the match cut (b aligned on a's subject); a plain cut; a speed ramp across the cut on any of them; and ported MIT GL Transitions.",
        "example": {"inputs": {"a": "shot1.mov", "b": "shot2.mov", "matte": "cutout.mov", "beats": "beats.json"},
                    "params": {"kind": "foreground", "at": "beat:3", "dur": 0.6, "foreground": {"mode": "found", "matte_start": 2.0, "subject": "over"}}},
        "variants": [{"kind": "squircle", "squircle": {"direction": "out", "width": 0.62, "height": 0.5}}, {"kind": "gl", "name": "WhipPan"},
                     {"kind": "gl", "name": "CrossZoom"}, {"kind": "gl", "name": "Swirl"}, {"kind": "gl", "name": "GlitchDisplace"},
                     {"kind": "gl", "name": "InkBleed"}, {"kind": "gl", "name": "DirectionalWarp"}, {"kind": "gl", "name": "LightStreaks"},
                     {"kind": "stripes", "stripes": {"colors": ["#f2b33d", "#e0703a", "#2f5d3a", "#1c1a17"], "wave": 0.02}},
                     {"kind": "shape", "shape": {"shape": "squircle", "center": [0.4, 0.5]}}, {"kind": "luma", "luma": {"source": "ink"}},
                     {"kind": "whip", "dur": "7f"}, {"kind": "zoom", "zoom": {"target": [0.3, 0.47], "peak": 3.5}}, {"kind": "light", "light": {"kind": "leak"}},
                     {"kind": "smear"}, {"kind": "match", "match": {"a_point": [0.5, 0.5], "a_size": 0.2, "b_point": [0.4, 0.5], "b_size": 0.25}},
                     {"kind": "cut", "ramp": {"peak": 3.0, "in": "8f", "out": "8f"}}],
        "outputs": {"video": "transition.mp4 (H.264 crf 14): a, the move, b", "strip": "six frames across the move",
                    "hits": "hits.json: start, cover or cut or peak, settle, exit, end (for sound, laid later)",
                    "curve": "curve.json: the move's resolved keys and its state per frame (with source times and speeds under a ramp)"},
        "metrics": "frames, transition_frames, at, end, cut, duration, kind, register, peak_speed_px, blur_samples, seconds_per_transition_frame; foreground: matte_quality (coverage, empty frames, jumps, weak), fallback, direction, cover_frame, cover_share, edge (found) or asset_px, fly_from, fly_to (added); ramp: peak, max speeds, blurred frames",
        "qc": ["always ok; notes when the move ends after the output's end, when a foreground subject hardly moves (direction defaulted), and when the shape fallback replaced a weak matte"],
        "runtime": "at 1440 x 2560: squircle and added foreground about 0.5 to 1 s per transition frame with 8 blur samples; found foreground, luma, whip, light, smear 0.1 to 0.3 s; zoom and match about 0.6 s (sub-frame transforms); GL transitions 25 to 85 ms on the M5 GPU",
        "cost": "free",
        "limits": ["two plates only (a cut list of transitions belongs to deliver's EDL)",
                   "found foreground needs the subject's matte from `matte` (its cutout.mov carries the foreground colour for subject over); give matte_start, the source time of the matte's first frame",
                   "added foreground takes an RGBA PNG; make one from footage with matte (cutout.mov, one frame) and fill holes the matte keyed out; `fly.spin` (degrees per second, signed: negative turns anticlockwise) spins it steadily as it flies; the default `roll` is 150 degrees a second turning the way it travels (Ravindra's round 3 pick), 0 turns it off",
                   "stripes take `colors`, else the brand pack's stripe colours when `brand` is given, else greys",
                   "GL transitions need an OpenGL 3.3 context (moderngl); only MIT or BSD transitions load, each listed in licences.json",
                   "no push or soft dissolve (Later), no camera shake (Skip), no Lottie (Skip), no SFX (Later: hits.json is the hook)",
                   "round 1 picks (Ravindra, 25 Nov 2026): squircle smoothness 0.6, calm register for the squircle when the film sets none, standard for every other kind, motion blur 180 degrees with 8 samples; every kind and GL transition stays selectable",
                   "P8.2 round 1 picks (Ravindra, 26 Nov 2026): the shape block defaults to a squircle (roundness 0.6, aspect 0.8) with no stroke; light defaults to the warm leak; gl defaults to InkBleed; whip and zoom approved as they are; match and split keep every style with no single default",
                   "found and added foreground (round 2): the reveal is a trail (the subject's path plus what lies behind it) spreading outward on a soft edge (`spread`, a share of the short side, default 0.22; `spread_ease` 1.3 keeps the spread late; `behind` false keeps the trail to the subject's own path, for a subject that enters from behind something in the shot); no straight sweep line, no forced finishing line. With subject over and carry, the subject fades over the matte's last 6 frames if the matte ends first"],
    },
    "cutplan": {
        "phase": "P8.1, P8.2",
        "use": "Where the cuts go: snap an EDL's cuts to beats, half-beats or word gaps (tight, loose, speech) with holds and a minimum shot length, and report pacing; build the stutter hook (six shots in about 1.2 s) or a 2-frame strobe as a frame-exact EDL with a flash guard and a preview; or find match cuts (P8.2): describe each shot's head and tail and score graphic, action and scale matches, plus real whips to cut on.",
        "example": {"inputs": {"edl": "edl.json", "beats": "beats.json", "transcript": "transcript.json"},
                    "params": {"mode": "rhythm", "style": "tight", "holds": [{"at": 6.0, "seconds": 1.5}]}},
        "variants": [{"mode": "stutter", "shots": [{"clip": "v1", "in": 0.4}, {"clip": "v2", "in": 1.0}]},
                     {"mode": "match", "shots": [{"clip": "v1", "in": 0.0, "out": 2.0}, {"clip": "v2", "in": 0.0, "out": 2.0}]}],
        "outputs": {"plan": "plan.json: every cut (from, to, moved_ms, target, off_grid_ms, note), pacing before and after (or the burst and flash guard)",
                    "edl": "edl.json: the snapped EDL (in and out moved together) or the burst's EDL, for deliver", "hits": "hits.json: every cut as a hit point",
                    "timeline": "timeline.png: beats, words, holds, cuts before and after (rhythm)", "preview": "preview.mp4: before | after side by side over the music (rhythm), or the burst",
                    "strip": "frames of the burst",
                    "matches": "matches.json (match): candidates [{a, b, style, score, why, a_point, a_size, b_point, b_size, cut_a, cut_b}], heads, tails, whips",
                    "sheet": "match_sheet.jpg (match): each candidate's last and first frame with the subjects ringed"},
        "metrics": "rhythm: cuts, moved, on_grid_share (within 80 ms) after and before, max_off_grid_ms, mean_shot; stutter: events, burst_shots, burst_seconds, frames, big_jumps_per_second, gain_matched; match: shots, candidates, best, best_score, whips",
        "qc": ["always ok; notes name cuts that could not move (hold, minimum shot) and a flash guard over 3 big luma jumps per second (WCAG 2.3.1), with the gain match applied"],
        "runtime": "under 1 s for the plan; the preview renders at about real time",
        "cost": "free",
        "limits": ["candidate cuts come from the EDL or a list; Luigi does not yet choose shots by content for a stutter (pick angles of one subject by hand or from tags)",
                   "pacing is a report for the reviewer, not a lint",
                   "the match finder reads saliency and motion, not meaning: footage not shot for a match cut scores low (say so to the reviewer), and its points are a start for the transition's match kind",
                   "round 1 picks (Ravindra, 25 Nov 2026): style tight (beats and half-beats within 80 ms) is the default; the stutter hook defaults to six shots of 5-5-6-6-7-7 frames"],
    },    "split": {
        "phase": "P8.2",
        "use": "Split screens and grids: panels from a layout (2v, 2h, 3v, 2x2, 1+2, 2+1 or custom) with gutters, margins and rounded corners; each panel its own reframe of its own clip; panel content swapping on beats, bars or anchors (cut or slide, staggered); a calm claim panel with the claim laid over as a motion render; borders that never move once the entrance is over.",
        "example": {"inputs": {"v1": "hands.mov", "v2": "packshot.mov", "beats": "beats.json", "overlay": "claim.mov"},
                    "params": {"layout": "2v", "duration": 4.0, "panels": [{"kind": "color", "fill": "#f3e6d3"},
                                                                            {"items": [{"clip": "v1", "in": 0.4}, {"clip": "v2", "in": 1.0, "focus": [0.5, 0.35]}], "swap": "beat"}]}},
        "variants": [{"layout": "2x2", "entrance": "slide", "swap_style": "slide", "radius": 0.08,
                      "panels": [{"items": [{"clip": "v1"}, {"clip": "v2"}], "swap": "beat"}] * 4}],
        "outputs": {"video": "split.mp4 (H.264 crf 14)", "strip": "six frames", "hits": "hits.json: the entrance and every swap", "plan": "plan.json: panels, rects, items, swap times",
                    "layout": "layout.png: the panels"},
        "metrics": "frames, panels, swaps, smallest_panel, border_wobble_px (0 after the entrance), seconds_per_frame, at",
        "qc": ["ok is false when a panel border moves after the entrance; notes when more than one calm claim panel is used"],
        "runtime": "about 0.1 to 0.3 s per frame at 1440 x 2560 (decode per panel)",
        "cost": "free",
        "limits": ["more than three rows is refused on a vertical frame (too many panels on a phone)",
                   "auto focus is the salient subject on the item's first frame (no face model here); give focus for a face so the eye line sits well",
                   "the claim comes in as an overlay (motion cap), placed by the caller in the calm panel: no text over faces"],
    },
    "camera": {
        "phase": "P8.4",
        "use": "A virtual camera on a still or on footage: push in or out, pan, tilt, an orbit-feel arc, a slow drift, a texture macro or your own keys, on the motion spec's eases (calm by default) with sub-frame motion blur. With mattes it lays the shot out in depth planes (background with the subject filled out of it, subject, foreground), moves each plane by its own share of the camera, softens the background and can put a motion render (a headline) between the background and the product. A light sweep crosses the subject's matte; footage can play slower for a macro, and a still can drift like liquid.",
        "example": {"inputs": {"plate": "product.jpg", "subject": "product_alpha.png"},
                    "params": {"move": "push_in", "amount": 0.12, "duration": 3.5, "planes": "layered", "defocus": 6}},
        "variants": [{"move": "orbit", "planes": "orbit"}, {"move": "pan_right", "amount": 0.08}, {"move": "macro", "flow": {"amount": 0.008}},
                     {"move": "push_out", "sweep": {"at": 1.0, "dur": 1.2}}, {"move": "keys", "keys": {"scale": [{"t": 0, "v": 1.0}, {"t": 2, "v": 1.08, "ease": "default"}]}}],
        "outputs": {"video": "camera.mp4 (H.264 crf 14)", "strip": "six frames", "curve": "curve.json: the camera (scale, x, y, roll, sweep) per frame",
                    "hits": "hits.json: the move's start and settle"},
        "metrics": "frames, move, max_scale, max_roll, cover_scale (one constant margin for the whole move), subject_in_frame_min, upscale (source px per frame px at the tightest point), planes, layered, blur_samples, seconds_per_frame, focus",
        "qc": ["ok is false with a note when the subject leaves the frame (under 98% inside), the roll passes 3 degrees (a label starts to slant) or the tightest framing enlarges the source more than 1.6 times"],
        "runtime": "about 0.1 s per frame flat and 0.4 to 0.9 s per frame with three planes and 8 blur samples at 1440 x 2560 (adaptive: still frames take one sample)",
        "cost": "free",
        "limits": ["scale is uniform only (scale_x and scale_y keys are refused): a product is never stretched",
                   "orbit planes (the pivot on the subject, with its sweep) are for stills: on footage the capability refuses them; footage takes planes layered (push in, a headline between planes), Ravindra's round 3 picks",
                   "round 2 (1.1): `depth` (the depth capability's depth.npz) softens the background by depth: the focus is where the subject meets its surface (the bottom fifth of its matte), so the platform stays sharp next to it and softens with distance; `depth_falloff` (0.45) is the share of the frame's depth range over which the blur builds to `defocus`; Ravindra's round 1 picks: push in (A) is the default move for stills and footage",
                   "planes come from mattes (the `matte` capability's cutout.mov or mask.mp4, or an alpha PNG for a still); the background behind the subject is filled by push-pull from its surroundings, which suits small moves and a softened background",
                   "a depth-map driven 2.5D parallax and camera shake are not here (Later and Skip on the motion board)",
                   "the plate always covers the frame: one cover scale is found for the whole move, so a wide pan or roll crops in"],
    },
    "product": {
        "phase": "P8.4",
        "use": "A product's 3D model from the model registry moved on the motion spec and rendered by HyperFrames' three.js: a spin that ends on the label front, rise and settle (the register's overshoot), reveals (rising out of a line, lit up from dark, turned in from side-on), ingredient motion (3D pieces such as a seed from the model registry, or cut-out sprites, orbiting, falling or settling round the pack, passing behind it), a light sweep (a 3D spot and a sheen band) and the packshot endcard (the pack lands, the sweep crosses it, then headline, sub line, offer and logo).",
        "example": {"inputs": {"i1": "logo.png"},
                    "params": {"sku": _example_sku(), "mode": "packshot", "duration": 4.0, "background": {"gradient": ["#fbe9ef", "#f2c4d3"]},
                               "endcard": {"headline": "Glow, the gentle way", "sub": "Three plant oils", "offer": "20% off today", "logo": "i1"}}},
        "variants": [{"mode": "spin", "spin": {"turns": 1, "tilt": 6}}, {"mode": "rise", "register": "bouncy"}, {"mode": "reveal", "reveal": {"style": "light"}},
                     {"mode": "ingredients", "ingredients": {"style": "orbit", "sku": _example_ingredient(), "count": 10}}, {"mode": "hold", "sweep": {"at": 0.5, "dur": 1.0, "sheen": True}}],
        "outputs": {"video": "product.mp4 over the background", "product": "product.mov, ProRes 4444 straight alpha (the product, its ingredients and its shadow)",
                    "graphics": "graphics.mov when there is type (endcard or graphics layers)", "strip": "six frames", "resolved": "resolved.json (the 3D pass)",
                    "hits": "hits.json: the moves and the product's settle", "check": "check.json: the model registry check", "project": "the HyperFrames composition of the 3D pass"},
        "metrics": "frames, mode, sku, label_front_at_end, end_spin, fov, box, product_px_at_rest, product_height_px, in_frame_at_rest, registry_ok, ingredient_pieces, sweep, render_seconds, hyperframes, rest_t",
        "qc": ["refused when the model fails the registry check (scale, label found, stretch, mirrored, front yaw) unless allow_unchecked (R&D only)",
               "ok is false with a note when the move ends off the label front or the product touches the frame edge at rest"],
        "runtime": "about 15 to 40 s for a 3 to 4 s film at 1440 x 2560 (HyperFrames with WebGL in headless Chrome, plus a second pass for type)",
        "cost": "free (three.js is MIT, HyperFrames Apache-2.0; everything renders locally)",
        "limits": ["round 3 (1.2): final 3D is Blender's (Ravindra: \"for 3d renders use blenders only\"): `renderer` blender (the default) writes blender_job.json (luigi/edit/product/blender_jobs.py: per-frame states from the spec, camera with lens shift in Blender units, GLB OneDrive path, output spec), reports that it waits for the render, and composites the RGBA render given back as `render` (its frame count and frame rate must be the job's exactly); the light sweep under Blender: by default Blender renders it (the job's lights.sweep.spot) and the 2D sheen stays off, so the pack is not lit twice; with `sweep.spot` false Blender renders no sweep and the 2D sheen band (`sweep.sheen`) lights the pack; `renderer` preview (opt in, never the final) is three.js in HyperFrames for looks and timing; the brand rule measures from the screen edge (72 px at 1440), not a safe area; ingredient count defaults to 24", "round 2 (1.1): the endcard logo follows the brand rule (the brand pack's logo rule, e.g. top centre or top right; `endcard.logo_position`, anything else is refused) and the pack sits below it; ingredient size defaults to true scale (the piece's dims_mm over the pack's height_mm in the registry); settle is a rigid-body pour (ellipsoid seeds, impulse contact, rolling resistance, seed and pack collisions; `surface` stone, wood or linen; `time_scale` 0.3 plays it as slow motion); `set` stands the pack in a lit set (`wall`: an image slot photographed from a plate, `ledge`: {top, front, back, height, color, roughness}) and reveal style `behind` raises the pack from behind the ledge; in a set the 3D pass is opaque, so the sheen band is off and the 3D spot is the sweep; `sweep.spot` false drops the round highlight; reveal B (light) is the default pick, rise and settle all three by register", "endcard text is set under the text rules' roles (endcard_headline 80 to 140 px, endcard_sub_line 64 to 80, endcard_offer_pill 64 to 80, at 1440 wide; their weights); alignment is per use", "models come from luigi/edit/product/models.json; a new SKU needs its GLB (or .blend, exported once with headless Blender), the label hint and front_u read off its artwork, then `python -m luigi.edit.product.models register sku`",
                   "the lens is long (fov 20 by default, 30 at most) and shifts rather than tilts, so verticals stay vertical and the label is shot square on",
                   "materials come from the GLB; a shader the export lost (a glass overcap) is overridden in the registry; the Blender route takes a PNG sequence through luigi/edit/product/blender_jobs.py sequence_to_mov (lossless, gaps refused)",
                   "glow and particles are Later: ingredients are real models or cut-outs"],
    },
    "compare": {
        "phase": "P8.4",
        "use": "A before and after slider: two matched plates (stills or footage, each reframed on its own focus), a divider sweeping across on the spec's eases with motion blur, a round handle and large sentence-case Before and After labels. Every use sets the claim_review gate flag.",
        "example": {"inputs": {"before": "before.mp4", "after": "after.mp4"},
                    "params": {"keys": [{"t": 0.3, "v": 0.94}, {"t": 1.7, "v": 0.06, "ease": "default_in_out"}, {"t": 2.7, "v": 0.5, "ease": "default"}]}},
        "variants": [{"direction": "vertical"}, {"labels": ["Day 1", "Day 28"], "line": "#ffffff"}],
        "outputs": {"video": "compare.mp4", "strip": "six frames", "claim": "claim.json: the claim_review flag and what a person must check", "hits": "hits.json: the divider's keys"},
        "metrics": "frames, claim_review (always true), gates, divider_travel, seconds_per_frame",
        "qc": ["always ok, always a note and a gates entry: before and after is a claim; a person approves the claim, the footage and the disclaimer before the film ships"],
        "runtime": "about 0.03 s per frame at 1440 x 2560",
        "cost": "free",
        "limits": ["labels are set under the text rules' role `label_role` (before_after_labels: 80 to 144 px at 1440 wide, weight 500); alignment is per use", "labels are drawn left to right (skia); a Hebrew pair goes through the type engine instead", "the two plates should be shot alike: compare never changes the colour of either side"],
    },
    "sting": {
        "phase": "P8.4",
        "use": "A one to three second logo sting: the logo settles into a rounded brand field (mask), rises and takes a light sweep (sweep), or is revealed behind a soft edge while a rule draws under it (wipe), with an optional tagline, on the spec's eases with motion blur, over a colour, a gradient, the film's last frame or alpha.",
        "example": {"inputs": {"logo": "logo_dark.png"}, "params": {"style": "sweep", "background": "#f3e6d3", "tagline": "Made for today"}},
        "variants": [{"style": "mask", "field": "#c2185b", "tagline_color": "#fff8ee"}, {"style": "wipe"}],
        "outputs": {"video": "sting.mp4", "alpha": "sting.mov, ProRes 4444 with straight alpha", "strip": "six frames", "hits": "hits.json: the logo landing and the sweep"},
        "metrics": "frames, style, logo_px, tagline, seconds_per_frame",
        "qc": ["always ok"],
        "runtime": "about 0.1 to 0.2 s per frame at 1440 x 2560",
        "cost": "free",
        "limits": ["the logo is a raster PNG with alpha (a vector draw-on of the mark is Later with trim paths)", "uniform scale only; the logo is never stretched", "the tagline is set under the text rules' role `tagline_role` (logo_sting_tagline: 64 to 80 px at 1440 wide, weight 400)", "round 3 (1.1): a sting sits in the centre of the frame (Ravindra: a logo moment of its own); a `brand` puts it under the brand's placement rule for logos on other content (top centre or top right, `logo_position`, 72 px in from the edges)"],
    },

    "typemotion": {
        "phase": "P8.3",
        "use": "Type motion drawn in-engine at full resolution: premium entrances for premium skincare (focus_settle, mask_rise, tracking_settle, letter_fade), the per-letter system (glyph, word, line or element units on the motion spec's eases, stagger orders and register), text on paths for offer and gift ads (tape tickers, circular text, waves, arcs), type as image (footage inside the letters, letters cut from a card, zoom-through), variable font axes, callouts with leader lines, hand-drawn annotation, data motion for claims (counters, odometer, bars, ring) and UI mockups (review stack, checkout with a gift and a tap, notifications). Hand the overlay to composite (l1 to l4) or deliver (m1 to m4).",
        "example": {"inputs": {"plate": "shot.mov", "beats": "beats.json"},
                    "params": {"width": 1440, "register": "calm", "elements": [
                        {"kind": "text", "text": "Made for slow mornings", "family": "Newsreader", "weight": 400, "size": 0.036, "at": [0.5, 0.27],
                         "entrance": "focus_settle", "exit": "focus_out", "in": "beat:2"},
                        {"kind": "path", "text": "FREE GIFT • FREE GIFT", "mode": "rotate", "shape": {"shape": "circle", "c": [0.3, 0.5], "r": 0.21},
                         "ribbon": {"color": "#111111"}, "color": "#F2C94C"}]}},
        "variants": [{"elements": [{"kind": "counter", "to": 87, "suffix": "%", "locale": "cs", "source": "4-week trial, n=112"},
                                   {"kind": "callout", "anchor": [0.3, 0.26], "label": "Pump top", "style": "hand"}]}],
        "outputs": {"overlay": "overlay.mov, ProRes 4444 with straight alpha at the plate's rate (or width x height)", "preview": "preview.mp4 over the plate or a checkerboard",
                    "strip": "four frames", "scene": "scene.json: every element's kind, in and out (s), rest box (px), safe-zone result, claims with their sources, hits",
                    "hits": "hits.json: hit points for sound (entrances, count landings, ribbon draws, taps, the zoom-through), laid later"},
        "metrics": "frames, fps, width, height, duration, elements, kinds, hits, blurred_frames, fonts, claim_review, claims, safe_ok, placement, register, plate_repeat_share, keep_clear_ok",
        "qc": ["ok is false when an element marked safe (text, callouts, data, type-as-image windows) leaves the placement's safe rectangle at rest (placement auto: all_916 for 9:16, meta_feed_45 for 4:5; off skips)",
               "the render fails when a font has no glyph for a character it must draw (P9 cmap check; emoji come from Noto Color Emoji), when a variable axis is asked of a font that lacks it, or when type as image has no fill",
               "round 2: a callout whose anchor sits on moving picture (the patch under it moves over 1.5% of the width during the callout) makes ok false (`anchor_motion` fail, the default; warn notes it; off skips; keyed `anchor_tracks` are exempt)",
               "round 2: note when the plate repeats frames under moving type (a 24 fps file with 12 fps motion, or a rate forced up): that reads as jitter",
               "round 4: a keep-clear element (badges by default) with no spot clear of the faces and `keep_clear.objects` over its life makes ok false; a moved one is noted",
               "note `claim_review` whenever a counter, ring or bars element is on screen (a person approves each number and its source before export), and a note for a claim with no source line (`claim: false` for prices and countdowns)"],
        "runtime": "about 0.3 s a frame at 1440 x 2560 with the 8-sample shutter on moving frames (frames that hold are drawn once); see the P8.3 gate pack",
        "cost": "free",
        "limits": ["fonts: the bundled OFL families (variable axes: Open Sans wdth and wght, Fredoka wdth and wght, Inter and Newsreader opsz and wght, Montserrat, Playfair Display, Caveat and Assistant wght) or brand fonts by path with a licence entry (Larken stays `agreement`, refused in client mode)",
                   "shaping from P9.1 (uharfbuzz): needed here, as the outlines come from HarfBuzz; Hebrew runs right to left and staggers in reading order, emoji are letters of their own",
                   "callout anchors are fixed or keyframed (`anchor_tracks`); Luigi does not track subjects with text (text on surfaces stays on the P3 label insert)",
                   "the stroke draw-on in `draw` (annotate.trim, tapered) is the base for trim paths, which stay Later; no Lottie anywhere, no camera shake, no word build or flash, liquid or 3D type",
                   "UI mockups are drawn in-engine (a generic phone, no device or app trademarks); a Hebrew screen mirrors its layout; screenshots are not used",
                   "data numbers are formatted per locale (en, cs, pl, he); every number is flagged for claim review; every colour is a key (color, label_color, source_color, ring_color, track_color, bar_color, hi_color, num_color); a counter blurs in by default",
                   "round 2: with no fps the render takes the plate's own cadence (50 to 25, 60 to 30) so each frame is a plate frame; UI screens are drawn from real references (a brand's own review widget, the Shopify mobile checkout, a lock-screen notification stack)",
                   "round 1 picks (Ravindra, 26 Nov 2026): premium entrance mask_rise, callout style line, hand drawn texture pen; per-letter, variable, text on path, type as image, data and UI keep every variant",
                   "round 3 (after the round 2 review): a rotate circle takes `badge` (a solid rotating text badge: ring and inner colours, a centre icon gift, heart, star or check, or a label; pop entrance, constant spin); a ribbon takes `tails` (an arched banner's folded ends) and a Hebrew static path draws on from its right end; callout style `card` (target point with a ripple, leader, solid text card; `elbow_at` places the elbow); text takes `box` (a backing pill); the notification screen is an iOS-style lock screen after Apple's HIG with message and mail icons (look-alikes; brand icons as image keys)",
                   "round 4 (after the round 3 review): every text is set under a text role of the text rules (`text_role`; defaults per kind: statement_line, text_on_path_band, type_as_image_word, callout_label, data_number, ...; null opts out); kind `badge` (seal, crawl, ribbon, banner): words at the ribbon role's size with the badge sized to them, upright on both arcs (Hebrew right to left), a die-cut edge and contact shadow, pop and settle then a slow turn; `keep_clear` {faces, objects, person} moves badges off faces and named objects for their whole life and fails when no spot is clear; lock screens take `wall` bloom_blue, bloom_sunset or bloom_green, or a photo (`wallpaper`, `wallpaper_depth` cut-out over the clock, `wallpaper_scale`); callouts default to white cards (round 3 pick)",
                   "round 4 picks (Ravindra, 27 Nov 2026) are the defaults: a badge is the seal (ring words at the ribbon role's 63 px floor); a Hebrew badge is the crawl with a gold band and a big centre number; the lock screen is a photo with the depth effect (images i1 and i2), the bloom_blue gradient without a photo, other gradients by `wall`"],
    },
}

ROUTER = (
    "Backends are tried in the order listed; `auto` takes the first one available on this machine. A named backend "
    "that is not available is an error, never a silent fallback. local-cuda needs the ML environment to see a CUDA GPU "
    "(the laptop), local-mps the Mac's GPU, local-cpu only the ML environment; local is plain Python and ffmpeg; "
    "fal needs FAL_KEY. LUIGI_EDIT_BACKEND=<name> pins every capability that has that backend."
)


def _short(licence: str) -> str:
    s = licence.split(";")[0].split(" (")[0].strip()
    return s if len(s) <= 70 else s[:67] + "..."


def _models(cap, notes: dict) -> list[tuple[str, str, str]]:
    """(model, status, licence) for every model the example and its variants would use, on every backend."""
    seen: dict[str, tuple[str, str, str]] = {}
    base = notes["example"]["params"]
    for extra in [{}] + list(notes.get("variants", [])):
        params = cap.validate({**base, **extra})
        for be in cap.backends:
            for m in cap.models(be, params):
                e = L.lookup(m) or {"status": "missing", "licence": "not in the licence registry"}
                seen.setdefault(m, (m, e["status"], _short(e["licence"])))
    return list(seen.values())


def _params_table(defaults: dict) -> list[str]:
    rows = ["| Param | Default |", "|---|---|"]
    for k in sorted(defaults):
        v = json.dumps(defaults[k], separators=(", ", ": "))
        if len(v) > 110:
            v = v[:107] + "..."
        rows.append(f"| `{k}` | `{v}` |")
    return rows


def entry(name: str) -> dict:
    """Everything known about one capability, for the markdown and the catalogue page."""
    cap = all_caps()[name]
    n = NOTES[name]
    models = _models(cap, n)
    return {"name": name, "version": cap.version, "phase": n["phase"], "summary": cap.summary, "use": n["use"],
            "inputs": list(cap.inputs), "optional": list(cap.optional), "defaults": cap.defaults,
            "backends": [b.name for b in cap.backends], "hosted": any(b.hosted for b in cap.backends),
            "models": [{"model": m, "status": s, "licence": lic} for m, s, lic in models],
            "client_ok": all(s in L.CLIENT_OK for _, s, _ in models),
            "example": n["example"], "outputs": n["outputs"], "metrics": n["metrics"], "qc": n["qc"],
            "runtime": n["runtime"], "cost": n["cost"], "router": n.get("router", ""), "limits": n["limits"]}


def cli_line(name: str, ex: dict) -> str:
    ins = " ".join(f"--in {k}={v}" for k, v in ex["inputs"].items())
    par = f" --params '{json.dumps(ex['params'])}'" if ex["params"] else ""
    return f"luigi edit run {name} {ins}{par}"


def render() -> str:
    caps = all_caps()
    order = sorted(caps, key=lambda c: (NOTES[c]["phase"], list(NOTES).index(c)))
    out = [
        "# Luigi editing engine: reference",
        "",
        "Generated by `luigi edit reference` from the capability registry, `licences.json` and the notes in "
        "`luigi/edit/reference.py`. Do not edit by hand; a test fails when this file is out of date.",
        "",
        f"{len(caps)} capabilities. Every one is called the same way and returns the same Result.",
        "",
        "## How to call",
        "",
        "```bash",
        "luigi edit list                                  # capabilities and the backend auto picks here",
        "luigi edit doctor                                # ML environment, GPUs, keys, weights, golden clips",
        "luigi edit run <capability> --in slot=path [--in slot=path ...] --params '<json>' \\",
        "    [--backend auto|local|local-cuda|local-mps|local-cpu|fal] [--mode client|rd] [--force] \\",
        "    [--ledger spend.jsonl --budget 10]           # a paid backend needs a ledger",
        "```",
        "",
        "```python",
        "from luigi.edit import run",
        "r = run(name, inputs={slot: path}, params={...}, backend=\"auto\", mode=\"client\",",
        "        cache_root=None, ledger=None, force=False)",
        "r.files[key]      # Path of each output",
        "r.metrics         # numbers worth reading (below, per capability)",
        "r.qc              # {\"ok\": bool, \"notes\": [...]}: read the notes before using the files",
        "r.backend, r.models, r.licence, r.usd, r.seconds, r.cached",
        "```",
        "",
        "Rules every call follows:",
        "",
        "- Params are plain JSON merged over the defaults below; an unknown key is an error.",
        "- Inputs: every listed slot is required, optional slots (marked ?) may be added; each file's bytes are part of the cache key.",
        "- Client mode uses only models whose licence status is `ok` or `api`; `--mode rd` allows the rest and stamps the result R&D ONLY.",
        "- Results are cached by inputs, params, version, backend and models; a repeat call returns at once. `--force` re-runs (needed after editing a worker).",
        "- A paid call is estimated and reserved on the ledger before it runs, and recorded after. CLI exit code 3 means qc.ok is false.",
        "- The cache must be outside OneDrive (LUIGI_CACHE moves it).",
        "",
        "Router: " + ROUTER,
        "",
        "Frame convention (matte, track, depth, lift, composite): frames are taken at `start`..`end` seconds, `fps`, cover-cropped to "
        "`width` x `height` (1080 x 1920 by default); coordinates are in that output frame. Make the pieces of one comp with the same values.",
        "",
        "Runtimes are measured on the Mac mini M5 Pro (24 GB, MPS) in the P1 to P5 gate packs; the laptop's CUDA card is slower on matte.",
        "",
        "## Index",
        "",
        "| Capability | Version | Phase | Backends | Cost | Licence |",
        "|---|---|---|---|---|---|",
    ]
    ents = {c: entry(c) for c in order}
    for c in order:
        e = ents[c]
        cost = "paid (fal)" if e["hosted"] and e["backends"] == ["fal"] else ("free, fal optional" if e["hosted"] else "free")
        out.append(f"| [`{c}`](#{c}) | {e['version']} | {e['phase']} | {', '.join(e['backends'])} | {cost} | {'client ok' if e['client_ok'] else 'see models'} |")
    for c in order:
        e = ents[c]
        out += ["", f"## {c}", "", f"Version {e['version']}, {e['phase']}. {e['use']}", "", f"What it does: {e['summary']}", ""]
        opt = "".join(f", `{o}`?" for o in e["optional"])
        out.append(f"- Inputs: {', '.join(f'`{i}`' for i in e['inputs'])}{opt}")
        out.append(f"- Backends (router order): {', '.join(e['backends'])}" + (f". {e['router']}" if e["router"] else ""))
        out.append(f"- Runtime: {e['runtime']}")
        out.append(f"- Cost: {e['cost']}")
        out += ["", "Example:", "", "```bash", cli_line(c, e["example"]), "```", ""]
        out += _params_table(e["defaults"]) if e["defaults"] else ["No params."]
        out += ["", "Outputs (`r.files`):", ""]
        out += [f"- `{k}`: {v}" for k, v in e["outputs"].items()]
        out += ["", f"Metrics: {e['metrics']}.", "", "QC:", ""]
        out += [f"- {q}" for q in e["qc"]]
        out += ["", "Models and licences:", ""]
        out += [f"- `{m['model']}`: {m['status']} ({m['licence']})" for m in e["models"]] or ["- none"]
        out += ["", "Known limits:", ""]
        out += [f"- {x}" for x in e["limits"]]
    return "\n".join(out) + "\n"


def write(path: Path = DOC) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(), encoding="utf-8")
    return path


def is_current(path: Path = DOC) -> bool:
    return path.is_file() and path.read_text(encoding="utf-8") == render()


def catalogue() -> list[dict]:
    """The catalogue page's data: one entry per capability, in reference order."""
    caps = all_caps()
    order = sorted(caps, key=lambda c: (NOTES[c]["phase"], list(NOTES).index(c)))
    return [dict(entry(c), cli=cli_line(c, NOTES[c]["example"])) for c in order]

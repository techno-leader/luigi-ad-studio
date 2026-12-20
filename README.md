# Luigi Video Studio 2

Brief in, finished vertical ad films out. You describe a film as a JSON spec: stills, the moves that animate them,
shots, on-screen type and sound. Luigi then generates every asset on fal or Higgsfield, cuts the film and delivers:
- a 9:16 master and a 4:5 crop at -14 LUFS
- captions as an SRT
- a meta file with every quote and its source
- a verification report and a frame strip

The real product is never redrawn. Labels come from your photos, either as reference images for edits or as the
untouched packshot on the end card.

## Install

Python 3.11 or newer (tested on 3.12 macOS and 3.14 Windows). ffmpeg comes with `imageio-ffmpeg`.

```bash
python -m pip install --require-hashes -r requirements-lock.txt   # exact, hash-checked versions (what CI uses)
python -m pip install --no-deps -e .
```

Or simply `python -m pip install -e ".[dev]"` for the newest compatible versions.

Without installing, run it from this folder as `python -m luigi ...`.

## Keys

Luigi reads keys from the environment or from `workspace/.env`. It prints them only masked.

- fal: `FAL_KEY`. Covers images, image edits, video, end-frame video, speech, sound effects and music.
- Higgsfield: `HF_KEY` as `id:secret`, or `HF_API_KEY` plus `HF_API_SECRET`. Covers images and video. The router
  sends sound and speech elsewhere.

`luigi doctor` checks the whole setup and says which provider serves each capability.

## The workflow

```bash
luigi init                                   # a workspace: brands/, projects/, luigi.json
luigi brand new solaaya --name Solaaya     # a brand pack: product photos, palette, fonts, claims, verbatim quotes
luigi project new 2026-10_new --brand solaaya --budget 40
luigi film new 2026-10_new v1 --style claymation
luigi plan 2026-10_new v1                    # validates the spec, estimates the cost, spends nothing
luigi make 2026-10_new v1 --limit 1 --yes    # test one still and one clip first
luigi make 2026-10_new v1 --yes              # everything else, then the master
luigi report 2026-10_new                     # HTML review page for the project
luigi serve                                  # local web studio on 127.0.0.1 (token protected)
```

`make` runs the stages `stills, clips, sound, sheet, master`. Use `--stages sheet` for a phone-size contact sheet
before you render.

## Styles

| Style | Look |
|---|---|
| `claymation` | Plasticine miniature world on twos; the real product is the one real object; cut-paper word chips |
| `luxe` | Low-key macro of textures and ingredients, gold gallery labels, slow fades |
| `manifesto` | Big condensed caps slam on the beat over fast cuts |
| `native` | TikTok-native caption boxes, review cards and quick cuts |
| `oner` | Keyframes chained start to end into one unbroken camera move; serif type that drifts with the camera |
| `recipe` | Top-down food-video format: speed-ramped pours, numbered steps, recipe-card header |

## What it guards

- **Money:** every paid call reserves its estimate against the project budget before it starts and is written to
  `ledger.jsonl` after. `make` asks before spending, unless you pass `--yes`.
- **Caching:** every generated file is content-addressed (model, prompt, parameters and the bytes of every input).
  A re-run costs nothing, and a changed prompt never reuses a stale file.
- **Claims:** on-screen copy is checked against the brand's forbidden words. Quotes are verbatim, and written lines
  are marked in the meta file.
- **Delivery checks:**
  - loudness on the muxed file and on the 4:5 crop
  - frozen frames over 1.2 s and black frames over 0.3 s
  - type inside the safe zone (y 300 to 1220)
  - the first line on screen held for at least 2.5 s
- **Files and inputs:** cache files go outside cloud-synced folders. Paths are joined safely, and every argument
  passed to ffmpeg is an absolute path. The web studio listens only on 127.0.0.1, behind a token, with origin and
  content-type checks.

## Judge and evals

`luigi/judge/` turns every defect the creative director has flagged on a review page into a check, on three layers:
- **spec:** runs on the film JSON before anything is spent (caption length, Title Case, size, safe zone, first-line
  hold, market language, em dashes)
- **frame:** runs on renders (frozen picture, dead air, letterbox and banded layouts)
- **vision:** Grok 4.7 (default, `XAI_API_KEY`) or Claude Opus 5.5 (`--judge claude`, `ANTHROPIC_API_KEY`) compares
  sampled frames with the real product photos (pump, pack, scale, behaviour, type over faces, legibility, amateur
  captions)

Judgment calls (hook, script, voice, scene) are not checks. They are decisions for the user.

```bash
luigi lint 2026-10_new v1 --frames            # spec and frame checks on one film
luigi eval all                                # score the judge on past review notes and Meta outcomes
luigi eval taste --vision                     # add the vision judge (Grok; needs XAI_API_KEY; cached)
```

`evals/README.md` describes the fixtures and how to rebuild them; results land in `evals/results/<date>/REPORT.md`.

## Editing engine status (27 Nov 2026)

`luigi/edit` is Luigi's editing engine: the capabilities a professional editor and compositor uses (analysis,
mattes, tracking, compositing, colour, time, type, sound, delivery and now motion), each called the same way through
one contract with a backend router, a licence gate and a content-addressed cache. It works on real footage; the
generation pipeline above makes footage.

Merged into main:

- P0: the capability contract, backend router, licence registry and gate, golden clips, probe.
- P1: ingest and analysis (transcript, shots, beats, faces, flow, saliency, tags, analyse).
- P2: matte (SAM 2, BiRefNet, ViTMatte) and cleanplate (object removal, fal).
- P3: track, depth, composite and the subject lift.
- P4: colour (shot match, looks, mixed light) and time (speed ramps on the beat, holds, reframe).
- P5: type (captions, titles), sound (mix, ducking, loudness) and deliver (masters, stems, Premiere package).
- P6: the capability catalogue page and the generated engine reference (`docs/ENGINE_REFERENCE.md`).
- P7: product-safe foundations (product sound, colour limits, cut-aware mattes, no-words SRT).
- P9: type and layout (caption presets, text motion, ad text blocks, Hebrew, placement off faces and products).
- P8.1: motion foundation (motion spec, HyperFrames motion, transitions host, cut planner, squircle matte, stutter hook).
- P9.1: HarfBuzz shaping and colour emoji in the type engine.
- P8.2: transitions (foreground trail wipe, mask, shape and luma wipes, whip, zoom, light, smear, match cuts, speed ramps, split screens).

P8 motion. HyperFrames (HeyGen, Apache-2.0) is the motion renderer; Remotion was rejected for its licence cost. The
decision record is `~/Claude code/motion_research/P8_DECISIONS.md`. Four phases:

| Phase | Scope | State |
|---|---|---|
| P8.1 Foundation | `motion` cap on HyperFrames, motion spec and eases, anticipation and overshoot, stagger, motion blur pass, skia, GL Transitions host, cut planner, After Effects craft reference; proofs: squircle matte, stutter hook | merged |
| P8.2 Transitions | foreground and object wipe, mask and shape wipes, match cut, whip pan, zoom-through, smear and flash, twirl and glitch, speed-ramp cut, split screen | merged |
| P8.3 Type motion | `typemotion` cap: premium entrance, per-letter system, text on path, type as image, variable font, callouts, hand drawn, data motion, UI mockups | merged |
| P8.4 Product and camera | virtual camera, depth layering, product spin and reveal, ingredient motion, texture macro, light sweep, before and after slider, packshot endcard, logo sting | this PR |

### Setting up the engine on a Mac

```bash
python -m pip install --require-hashes -r requirements-lock.txt
python -m pip install --no-deps -e ".[motion]"      # skia-python (BSD-3-Clause), moderngl (MIT)
python -m luigi.edit.motion.hyperframes setup         # HyperFrames 0.9.94, GSAP and three.js 0.180 into ~/Claude code/luigi_motion_runtime
python -m luigi.edit.motion.hyperframes doctor        # what is installed
luigi edit doctor                                    # ML environment, GPUs, backends, licences, golden clips
python -m luigi.edit.product.models check             # P8.4: the 3D product models (fetch from OneDrive, scale and label checks)
```

HyperFrames needs Node 22 or later. It installs under the home folder (no sudo, nothing global); set
`LUIGI_MOTION_RUNTIME` to put it elsewhere. Headless Chrome is downloaded by HyperFrames on the first render into
`luigi_motion_runtime/chrome`. Renders run with telemetry off. The Mac has no system ffprobe, so the engine passes
HyperFrames a small ffprobe shim over its own ffmpeg (imageio-ffmpeg). The ML capabilities (matte, beats, depth and
others) use the separate ML environment (`~/Claude code/luigi-ml`, or `LUIGI_ML_PY`).

uharfbuzz (text shaping) installs with the rest of `requirements-lock.txt`, and the colour emoji font is bundled in
`luigi/assets/fonts/NotoColorEmoji.ttf`; neither needs a separate step.

### Licence policy

Every model, tool, font and asset a capability uses is listed in `luigi/edit/licences.json` with its licence and a
status. Client work (`--mode client`, the default) runs only `ok` (commercial use allowed) or `api` (vendor-hosted)
entries; `agreement` and `nc` entries run only in `--mode rd`, stamped R&D ONLY; `gpl` code is never embedded.

- Allowed: Apache-2.0, MIT, BSD, OFL fonts, vendor APIs under their commercial terms, licensed stock (Adobe Stock,
  Pixabay, Unsplash, Pexels) and footage under the brand's content agreements. For motion: HyperFrames (Apache-2.0),
  GSAP (Standard no-charge licence), skia-python (BSD-3-Clause), moderngl (MIT), GL Transitions that are MIT (or BSD),
  each kept with its author header, three.js (MIT) for the 3D products. Blender (GPL) runs only as a separate program for
  a one-time .blend to GLB export; none of its code is in the engine.
- Kept out: python-lottie (AGPL), Shadertoy code (CC BY-NC-SA), easings.net code (GPL), GPL mattes (RobustVideoMatting,
  XMem2: listed as `gpl` so the gate refuses them), Remotion (paid company licence), Lottie in general (skipped on the
  motion board), commercial fonts until their video licence is confirmed (Larken is `agreement`).
- Paid calls (fal and others) need a project ledger and Ravindra's yes before any spend.

## Editing engine (`luigi edit`)

The engine is Part 1 of the editing build plan: every capability a professional editor and compositor uses, behind
one contract. P0 (19 Nov 2026) adds the contract, the backend router, the licence gate, the golden clips and the first
two capabilities; P1 adds ingest and analysis, P2 matte 1.0 and cleanplate, P3 (20 Nov 2026) tracking, depth,
compositing and the subject lift, P4 (20 Nov 2026) colour and time, and P5 (20 Nov 2026) type, sound and delivery. The build plan, with its phases and gates, is the Claude doc "Luigi Editing Engine: Build Plan".

```bash
luigi edit doctor                    # ML environment, GPUs, backends, licence registry, golden clips
luigi edit list                      # capabilities and where each would run on this machine
luigi edit golden fetch              # cut the six golden clips from OneDrive into ~/Claude code/luigi_golden
luigi edit run probe --in src=take.mov
luigi edit run matte --in src=take.mov --params '{"objects": [{"prompt": "woman"}, {"prompt": "bottle", "frame": 120}]}'
luigi edit run cleanplate --in src=take.mov --in mask=mask.mp4 --backend fal --ledger spend.jsonl --budget 2
luigi edit run track --in src=take.mov --in graphic=label.png --params '{"start": 3, "end": 5, "frame": 57, "quad": [[410, 880], [720, 895], [705, 1360], [390, 1345]], "pin_quad": [[435, 1000], [660, 1022], [645, 1225], [418, 1205]]}'
luigi edit run depth --in src=take.mov --params '{"end": 1, "parallax": {"move": "orbit", "seconds": 3}}'
luigi edit run composite --in plate=take.mov --in holdout=cutout.mov --in depth=depth.npz --params '{"end": 2.5, "layers": [{"text": "GLOW", "font": "condensed", "size": 560, "y": 520, "behind": true, "grain": true, "sharpness": true}]}'
luigi edit run colour --in src=creator_b.mov --in hero=creator_a.mov            # match b to a; match.cube for Premiere
luigi edit run colour --in src=take.mov --in hero=moodboard_frame.png --params '{"method": "look"}'   # grade to a reference look
luigi edit run colour --in src=window_and_lamp.mov                               # mixed light: a .cube per light region, matte, STACKING.md
luigi edit run colour --in src=take.mov --in mask=matte.mp4 --params '{"lighting": "multi", "split": "subject"}'
luigi edit run time --in src=take.mov --in music=track.wav --params '{"start": 0.5, "keys": [{"at": "beat:5", "speed": 1}, {"at": "beat:6", "speed": 0.25}, {"at": "beat:10", "speed": 0.25}, {"at": "beat:11", "speed": 1}], "holds": [{"at": "bar:4", "seconds": 0.92}]}'
luigi edit run time --in src=wide_16x9.mp4 --params '{"aspect": "9:16"}'
luigi edit run type --in src=cut.mp4 --in transcript=words.json --params '{"placement": "all_916", "emphasis": ["soft"], "titles": [{"text": "Shop now", "start": 9, "end": 11}]}'
luigi edit run sound --in src=cut.mp4 --in transcript=words.json --params '{"cuts": [5.7, 8.9], "sfx": {"events": [{"at": "downbeat:4", "kind": "hit"}]}}'
luigi edit run deliver --in edl=edl.json --in v1=hook.mov --in v2=proof.mov --in v3=packshot.mov --params '{"name": "spring_ad", "xml_roots": {"mac": "/path/where/the/package/lives"}}'
```

P3 capabilities line up frame for frame with matte: track, depth and composite take their frames exactly as matte does
(`start`, `end`, `fps`, `width`, `height`, cover crop), so a pin, a callout layer, a cut-out and a depth map made with
the same values stack in `composite` without any retiming. Capabilities may now take optional inputs (composite's
`l1` to `l4`, `holdout`, `depth`; track's `graphic`); each one given is part of the cache key.

`matte` in client mode uses only MIT, Apache or BSD models (SAM 2.1, Grounding DINO, EdgeTAM, ViTMatte, BiRefNet,
RAFT) or the SAM License (SAM 3). Non-commercial models (MatAnyone 2, ProPainter, MiniMax-Remover, VideoMaMa,
CorridorKey) are refused unless `--mode rd`, which stamps the result R&D ONLY.

Every call through `luigi.edit.run(name, inputs, params, backend="auto", mode="client")`:
- checks its parameters against the capability's defaults (an unknown key is an error)
- picks a backend: the laptop's CUDA GPU, the Mac's MPS GPU, the CPU or a hosted API
- refuses any model that is not in `luigi/edit/licences.json`, and in client mode anything not cleared for
  commercial use (`--mode rd` allows it and stamps the result "R&D ONLY")
- caches the result by the inputs' bytes, the parameters, the capability version, the backend and the models
- reserves and records any spend on the project ledger

Heavy models run in a separate ML environment (`~/Claude code/luigi-ml/.venv`, or `LUIGI_ML_PY`), set up from
`luigi/edit/ml/requirements.txt`. Weights live in `~/Claude code/luigi-ml/hf_home`, pinned to exact Hugging Face
commits, and load offline once they are on disk. Never put the ML environment, weights or golden clips in OneDrive.

| Capability | Version | What it does | Backends |
|---|---|---|---|
| `probe` | 1 | Size, fps, duration, codec, pixel format, colour range, primaries, transfer, HDR, rotation, audio | local |
| `matte` | 1.0 | Alpha matte from a text prompt, box or points: SAM 2.1 + Grounding DINO (EdgeTAM fast proxy, SAM 3 local with its gated weights and better when a prompt means several instances, fal SAM 3.1 hosted; the SAM 3.1 checkpoint is pinned but runs only on CUDA through Meta's own package), keyframe re-prompt, mask clean-up, motion-adaptive trimap, ViTMatte (BiRefNet HR trimap-free), RAFT flow-warped temporal filter, unmultiplied foreground colour with despill; mattes, straight-alpha ProRes 4444 cut-out, mask video, strip, QC sheet and QC video, chatter per frame | local-cuda, local-mps, local-cpu, fal |
| `track` | 1.1 | Planar tracking (OpenCV Lucas-Kanade + RANSAC homography, refined against the reference frame), then each frame's insert area re-fitted by ECC against the reference panel's own pixels, whole and per cell of a grid, so the graphic is warped as a mesh that follows a round bottle as it turns and tilts; corner-pinned graphic with motion blur, `pin_grow` and a cylinder `bend` (ProRes 4444); point tracks with tracked callouts that fade out while a point is lost; stabilise; QC video with the track and its confidence | local-cpu |
| `depth` | 1.0 | Depth per frame, Depth Anything V2 Small (Apache-2.0), scale and shift aligned and filtered over time; far-to-near layer split with depth edges snapped by a guided filter; a depth-band parallax render (kept, but `lift` is the one to use for the photo-widget move) | local-cuda, local-mps, local-cpu |
| `lift` | 1.0 | Subject lift for a 2.5D move, as in a phone photo widget: the matte's soft alpha and foreground over a background filled by LaMa (big-lama, Apache-2.0) after growing the matte; push, orbit, pan; the subject anchored at the bottom, never slid off a frame edge it touches; optional depth push inside the room | local-cuda, local-mps, local-cpu |
| `composite` | 1.0 | Layer stack over a plate: videos with alpha, stills or text; blend modes; behind the subject (matte holdout) and depth planes; light wrap, edge despill; relight from the surface it replaces (shading from the opened plate luma over its blur, highlights screened back) and levels (the print's black and white); grain and edge softness matched, measured on the whole plate or under the layer; H.264 and ProRes 422 HQ; strip, QC sheet, QC video | local |
| `cleanplate` | 1.2 | Remove an object given the shot and its mask video: Bria Video Eraser on fal (default; under 5 s, USD 0.14 a second, sent at 30 fps) or LTX 2.3 inpaint (opt-in; 720p, 24 fps, up to 6 s, about USD 0.27 for 5 s; on its first live run it painted a new person into a person-shaped mask). `remove` (e.g. "person") checks the clean plate with Grounding DINO and fails QC if the object is still inside the mask. Reserved and recorded on the ledger. fal retired VOID in Nov 2026 | fal |
| `ingest` | 1 | Proxy (H.264, Rec.709, tv range), analysis frames, 16 and 22 kHz audio; per-device input transform from probe: none, full to tv range, HLG or PQ HDR tone map, Apple Log (LUT from Apple's published curve); luma-level check | local |
| `transcript` | 1 | Words with times: Whisper large-v3-turbo + wav2vec2 forced alignment (English), silence guard, no diarisation | local-cuda, local-mps, local-cpu |
| `shots` | 1 | Cuts and gradual transitions: TransNetV2 at the clip's own frame rate | local-cuda, local-mps, local-cpu |
| `beats` | 1 | Beats, downbeats, bpm and steadiness: Beat This! | local-cuda, local-mps, local-cpu |
| `faces` | 1 | Faces and landmarks per analysis frame (YuNet) and a face-seeded skin mask | local-cuda, local-mps, local-cpu |
| `flow` | 1 | Optical flow fields (saved for P2 and P3) and motion per frame, camera vs subject: RAFT large | local-cuda, local-mps, local-cpu |
| `saliency` | 1 | Focus point per frame for eye-trace scoring: faces, subject motion, spectral-residual contrast and a centre prior, fused | local-cuda, local-mps, local-cpu |
| `tags` | 1 | Description and search tags for the footage registry: Qwen3-VL-2B (local, Apache-2.0) | local-cuda, local-mps, local-cpu |
| `analyse` | 1 | All of the above in one call: `analysis.json` and `timeline.png`; each part cached on its own | local-cuda, local-mps, local-cpu |
| `colour` | 1.1 | Starts from ingest's device-normalised proxy (no second transform). Shot match to a `hero` clip or still, measured on masked regions (`mask`/`hero_mask` mattes, or the frame minus a face-derived person box; close-ups fall back to the frame): `neutral` (default; white balance from near-neutral pixels, exposure through the face's skin lightness, saturation from skin chroma), `mkl` or `reinhard` in CIELAB, or `look` (a reference still or clip's stylised grade, measured on both whole frames: a percentile-matched monotone tone curve with slopes held to 0.45 to 2.2, a tint and saturation per tonal band, saturation per hue sector, and skin protection by a soft skin-colour qualifier from the clip's own face skin, `skin_protect` 0..1, all inside the .cube; reports the luminance-percentile error and the per-band tint difference to the reference before and after); skin-line secondary (skin hues only, toward 123 degrees, the I-line); optional creative `lut`; all baked into `match.cube` (33 points, Rec.709) and applied by ffmpeg, so the graded video is exactly the LUT Premiere gets; skin hue and error before and after on the face boxes x skin mask; vectorscopes, compare sheet and side-by-side video. 1.1, mixed light: the light measured per region (two light zones from the local average colour, or subject against background with a matte) and per time segment (cuts, and the drift of the still pixels' colour within a shot); when both cues agree (the field spreads 9.5 degrees and the zones' white surfaces differ 13 degrees) each region is balanced towards the key light (per segment: the face's zone; with no face the lights meet half way; one-light segments are left alone) under the same match, one .cube per region and segment, blended by feathered, time-smoothed weights; exported with the matte video and STACKING.md (Premiere track matte, Resolve layer mixer); `lighting` auto, single or multi | local-cuda, local-mps, local-cpu, local |
| `time` | 1.0 | Retime in output time: constant speed, eased keys (`smooth`, `linear`, `hold`) at seconds or `beat:N` / `bar:N` from the `music` input's beats (or the clip's own), freeze holds; in-betweens by RIFE 4.25 (Practical-RIFE, MIT), a blend or nearest frame; whole-number speeds use real frames. Reframe to 9:16, 4:5, 1:1 or 16:9 from the source pixels: face-led, else the window holding the most interest (colourfulness, edges and saliency); per shot the camera locks when the subject's range fits, else follows through a dead zone, a Whittaker smoother and a speed limit; curve, strip, reframe sheet and camera path plots | local-cuda, local-mps, local-cpu, local |
| `type` | 1.2 | P9: named caption presets, mixed runs, text motion, marks, ad text blocks, Hebrew RTL, glyph checks, lints; P9.1: HarfBuzz shaping and colour emoji (see below). P5: karaoke captions from the transcript's word times: pages broken at sentence ends, pauses, cuts, a word or width limit; balanced lines; the spoken word highlighted (colour or box, with a small pop); keyword emphasis; titles (pill or plain); laid out inside a placement's safe zone from `safezones.json` (tiktok, reels, shorts, all_916 = all three, meta_feed_45) and checked on every frame; bundled OFL fonts only, each in the licence registry; ProRes 4444 overlay, burned H.264, SRT, captions.json | local |
| `sound` | 1 | Mix: dialogue high-passed, compressed and levelled; speech from the transcript (or an energy VAD); music (a registered licence, or our synthesised placeholder bed) ducked under speech with attack and release; our synthesised SFX at cuts, beats, downbeats or `beat:N` / `cut:N` events (P1 beats); stems dialogue, music, sfx; master at -14 LUFS with a 4x-oversampled look-ahead true-peak limiter, measured by ffmpeg's R128 meter and corrected; mix plot | local |
| `deliver` | 1.2 | EDL (V1 shots, V2 cutaways, a clip per aspect) to finished files: media conformed per aspect (ProRes 422), picture and dialogue assembled frame-exact, P1 words mapped through the EDL, `sound`, `type` per aspect; masters 9:16 and 4:5 in H.264 and ProRes 422 HQ, loudness measured on every muxed file and corrected; caption layers in ProRes 4444; stems; OpenTimelineIO timeline to FCP7 XML (Premiere) and FCPXML, one per machine root; SRT; verification.json with every model and asset and its licence, loudness, safe zones, durations, frozen and black frames; P8.1: motion layers (m1 to m4) burned under the captions and on their own track | local |
| `motion` | 1.1 | P8.1: graphic motion from the motion spec (keyframes, eases, springs, anchors beat/bar/word/cut, register, anticipation, overshoot, lag, stagger) rendered by HyperFrames (Apache-2.0, headless Chrome) to ProRes 4444 with straight alpha at the plate's fps and size; motion blur check; resolved spec and hit points; P8.4: model and sprite layers (GLB products and ingredient pieces drawn by three.js in the same render) | local |
| `transition` | 1.1 | P8.1: squircle matte (skia, sub-frame motion blur) and ported MIT GL Transitions on a moderngl GPU host, on the spec's eases; hit points. P8.2: foreground wipe (found on the subject's matte, or an added cut-out flown across; a squircle on the bounding path when the matte is weak), stripe, shape and luma or ink wipes, whip pan and zoom-through on the footage, flash, light leak and displacement smear, match cut (b aligned on a's subject), speed-ramped cuts on any kind (P4 time's speed keys, real temporal blur), four more MIT GL ports (GlitchDisplace, InkBleed, DirectionalWarp, LightStreaks) | local |
| `cutplan` | 1.1 | P8.1: hard cuts snapped to beats, half-beats and word gaps with holds and a minimum shot, pacing report; stutter hook and strobe as frame-exact EDLs with a flash guard. P8.2: match-cut finder (graphic, action and scale candidates with the points the match transition aligns) and real whips to cut on | local |
| `split` | 1.0 | P8.2: split screens and grids (2v, 2h, 3v, 2x2, 1+2, 2+1, custom) with gutters and rounded panels, each panel reframed on its own subject, content swapping on beats, bars or anchors (cut or slide, staggered), a calm claim panel, borders fixed after the entrance; hit points | local |
| `typemotion` | 1.0 | P8.3: type motion drawn with skia on HarfBuzz glyph outlines and timed by the motion spec: premium entrances, the per-letter system (glyph, word, line units; Hebrew right to left, diacritics and emoji kept whole), text on paths (tape tickers, circular text, waves, arcs), type as image (window, knockout, zoom-through), variable axes, callouts, hand-drawn draw-on, counters, odometer, bars and rings with claim review, UI mockups; ProRes 4444 with straight alpha, scene and hit points | local |
| `camera` | 1.1 | P8.4: virtual camera on stills and footage (push, pan, tilt, orbit-feel, drift, macro, keys) on the spec's eases with sub-frame motion blur, uniform scale and a constant cover scale; depth planes from mattes (background filled behind the subject, a motion render between planes, background defocus, by depth with a `depth` map: sharp at the subject's footing, softer with distance); light sweep over the subject's matte; texture macro (slow footage, liquid drift on stills) | local |
| `product` | 1.2 | P8.4: NOVA product GLBs from the model registry (scale and label checks) on the motion spec, rendered by HyperFrames with three.js: spin ending on the label front, rise and settle, reveal (clip, light, turn, behind a ledge), ingredients at true scale (orbit, fall, and settle as a rigid-body pour), light sweep (band, optional 3D spot), packshot endcard with the brand's logo rule, a lit set (wall from a plate, ledge); final 3D by Blender jobs (`renderer: blender`, the default), three.js only as an opt-in preview; long shifted lens | local |
| `compare` | 1.0 | P8.4: before and after slider (matched plates, divider on the spec's eases with motion blur, handle, large sentence-case labels); sets the claim_review gate flag on every use | local |
| `sting` | 1.1 | P8.4: logo sting (mask field, light sweep, wipe with a drawn rule) with a tagline, motion blur and an alpha render; centred in the frame | local |

The full engine reference (inputs, every default, backends and router order, outputs, QC thresholds, licences, cost,
runtime and limits per capability) is `docs/ENGINE_REFERENCE.md`, generated from the registry by
`luigi edit reference`; a test fails when it is out of date or a capability is missing from it.

P1 weights are pinned (Hugging Face commits, sha256 for the two plain checkpoints); `luigi edit fetch-weights` puts
them in the weights folder once. Every P1 model and its licence is in `licences.json`; diarisation is left out (the
clean pyannote models are gated, accept their terms first) and Qwen2.5-VL-3B is blocked (non-commercial).

P3 licences: OpenCV is Apache-2.0. Depth Anything V2 is Apache-2.0 for the Small size only (Base and Large are
CC BY-NC 4.0, blocked in client work); Video Depth Anything Small is Apache-2.0 and registered but needs its own
repository code, so per-frame V2 Small with temporal alignment is used instead. LaMa (big-lama) is Apache-2.0; its
TorchScript export comes from IOPaint (Apache-2.0) and is pinned by sha256 like the RAFT checkpoint. CoTracker 3 is
CC BY-NC 4.0 and is not offered; Apple Depth Pro is research-only. `composite` and `lift` are our own code.

P3 timings on the Mac mini M5 Pro (MPS), 1080x1920 at 30 fps: track planar with ECC on a 3 x 2 grid, 60 frames
17 s plus 14 s for the motion-blurred mesh pin; depth 75 frames 7 s (2.2 GB GPU peak); lift: LaMa 1.2 to 2.8 s
(4.8 GB peak) and a 3 s move about 40 to 55 s; composite 0.6 to 1.1 s a frame, about 4 s with relight and levels.

P4 licences: color-matcher (the usual colour-transfer library) is GPL-3.0, so `colour` has its own transfer code
(registered as `hahnec/color-matcher`, status gpl, never imported). Practical-RIFE is MIT and its README puts the trained
models under the same MIT licence; the 4.25 network is restated in `ml/interp_rife.py` (no downloaded code runs) and
`flownet.pkl` is pinned by sha256 (fetched from the vs-rife release, byte-identical to the author's Google Drive file).

P4 on the Mac mini M5 Pro (MPS): RIFE 4.25 at 1080x1920, 0.09 s an in-between (2.1 GB GPU peak); a 7 s speed ramp at
60 fps with 159 in-betweens about 25 s; colour about 10 s for a 5 s clip (faces cached); a 16 s 16:9 to 9:16 reframe
about 40 s, most of it saliency and frame extraction. Mixed light (colour 1.1): about 25 to 35 s for a 5 s clip with
two regions (the render is per frame in numpy through 8-bit lookup tables); the subject split runs the P2 matte first
(minutes at 60 fps). Its detector is a heuristic: one camera image cannot tell a white wall under orange light from an
orange wall under white light, so it asks for two cues and was calibrated on the 8 golden clips (two mixed, six
single-light); margins are a few degrees, and `lighting` single or multi overrules it. Limits: skin hue is measured
on the face only; the reframe has no person segmentation, and burned-in text
outside the crop is cut; fast sections skip frames without synthetic motion blur.

P5 licences and assets: captions use only the bundled OFL fonts (Montserrat, Inter, Playfair Display, Bebas Neue,
Fredoka, Caveat; each `font:<family>` in licences.json, OFL text beside the file); colour emoji come from the bundled
Noto Color Emoji (OFL, see P9.1 below). Music and SFX come from a registered licence
(`sound` refuses a music file without `music_licence`) or from our own synthesised placeholders (`luigi/synth-music`,
`luigi/synth-sfx`: oscillators and noise, no samples). OpenTimelineIO 0.18.1 and its FCP7 and FCPXML adapters are
Apache-2.0, pinned in requirements-lock.txt for Python 3.13 and older; it has no Python 3.14 wheel yet, so on the
laptop's 3.14 `deliver` skips the XML step and says so in verification.json. Client footage is listed as
`asset:client-footage` (rights per the brand's creator agreements, not checked by Luigi). The gate script is
`scripts/p5_gate.py`.

P9 (24 Nov 2026, Part 1.5) type and layout, in `luigi/edit/text` behind `type` 1.2: caption styles as named presets
(`preset`, no default; the catalogue for the Ad Studio picker is `text.captions.catalogue()`), mixed runs in one line
(sans statement with a serif-italic word, per-word weight, size, colour, tracking), a motion model (per element, line,
word or letter: offset, scale, blur, opacity, soft wipes, slide-from-under masks, typewriter and word builds, easing
curves; one entrance and one exit per film), drawn marks (strike through the x-height middle, replace, underline and
highlight bars wiped at a reading rate, circles, weight and fill morphs), ad text blocks (rating, offer loud / EU mid /
quiet, claim + qualifier, hook, circle-and-label callout, counters), caption hand-off (`captions: auto`, `quiet`),
`glossary` for names the ASR mishears, lints (`lint`: warn, fail or off), Hebrew right to left (Assistant) and CEE
(Open Sans). New bundled OFL fonts: Open Sans, Assistant, and Newsreader, which stands in for Larken: Larken is
commercial, never bundled, and loaded from its path with `fonts` and the `font:Larken` licence entry (status
agreement until the licence is confirmed for video). Every run of text is checked against its font's cmap before it
is drawn. The gate is `scripts/p9_gate.py` and `scripts/p9_report.py`.

P9 rework (25 Nov 2026, review round 1), in `text/scene.py` and `text/place.py`: no text on a face or over a product
the edit names (`objects`), as a placement rule (YuNet faces; the block moves to a clear band, then shrinks, else the
render says to pick another segment), callouts that `follow` a tracked object, text set `behind` the person (person
matte), word-matched image layers (`kind: image`, `at_word`), holds from reading time, fine print at the bottom of the
safe zone, readable weights per size (Hebrew within its own band), no default shadows (light text only, soft and
tinted to the scene, at the lowest strength that reads; never on bold text), highlight bars from ascender to descender, a heavier and larger serif voice and quote, tabular figures in
digit cells, and captions that shrink before they hand off. Face, object and person data come from the local ML
environment only (never a hosted backend).

P8.1 (25 Nov 2026) motion foundation, in `luigi/edit/motion` behind `motion`, `transition` and `cutplan`: one motion
spec resolved once (anchors to seconds, eases to resolved forms) and evaluated the same in Python and in the
HyperFrames runtime (`runtime/luigi_motion.js`, cross-checked in node by a test); per-film registers calm, standard,
bouncy; a motion blur pass (exact shutter for Luigi's own moves, flow-directed for footage, a check for rendered
layers); skia-python (BSD) for vector ops; a GL Transitions host (moderngl, MIT transitions only); the cut planner.
HyperFrames lives outside the repo: `python -m luigi.edit.motion.hyperframes setup` installs it under
`LUIGI_MOTION_RUNTIME` (default `~/Claude code/luigi_motion_runtime`), no sudo, telemetry off. No Lottie, no SFX
library (transitions and cuts expose hit points for sound later). `docs/AE_CRAFT_REFERENCE.md` maps After Effects
expressions and course techniques to the spec. The gate is `scripts/p8_gate.py` and `scripts/p8_review_page.py`.

P8.2 (25 Nov 2026) transitions, in `luigi/edit/motion` (`wipes.py`, `plates.py`, `match.py`, `layout.py`) behind
`transition` 1.1, `cutplan` 1.1 and the new `split`. Every kind is written in the motion spec: register (calm for the
squircle, standard for the rest unless the film sets one), anchors (`beat:`, `word:`, `cut:`) and hit points in
hits.json. The foreground wipe is the lead item: found mode reads the subject's matte from the `matte` capability
(local SAM 2.1 + ViTMatte), reveals the next shot as a trail: where the subject has been and everything behind it (and
inside it, subject `window`), then eats the rest outward from that trail on a wide soft edge (`spread`), so the edge
always has the subject's shape and never becomes a straight line (round 2, 26 Nov 2026); `over` keeps the subject in front (and `carry` keeps it there after the move). Added mode flies an RGBA cut-out across
on the spec's tracks with sub-frame motion blur. A weak matte (empty frames, jumps) falls back to a squircle on the
subject's smoothed bounding path. Stripes take the brand's colours; shapes take circle, squircle, diamond or an SVG
path (our own parser); luma keys are a ramp, a plate's own light, fractal noise or ink. Whip, zoom, light, smear and
match are footage operations with their own blur; `ramp` speeds a into the cut and settles b out of it on any kind.
The match finder (`cutplan` mode match) scores tail-to-head pairs; `split` builds the grids. Not in P8.2: push and soft
dissolves (Later), camera shake and Lottie (Skip), SFX (Later). Round 1 defaults (Ravindra, 26 Nov 2026): the mask
family defaults to the shape wipe (a squircle, no border), the light family to the warm leak, the GL energy dial to
InkBleed; whip and zoom-through are approved as they are; every match and split style stays without a single default.
The gate is `scripts/p82_gate.py` and
`scripts/p82_review_page.py`.

P8.3 (26 Nov 2026) type motion, in `luigi/edit/typemotion` behind `typemotion`. Every glyph is a skia path from its
HarfBuzz outline (P9.1 shaping), so a letter, word or line moves on its own, follows a path, carries footage or
changes its variable axes; timing is the P8.1 motion spec (anchors, eases, registers, stagger orders) and the shutter
is the P8.1 default (180 degrees, 8 samples; frames that hold are drawn once). Element kinds: `text` (premium
entrances `focus_settle`, `mask_rise`, `tracking_settle`, `letter_fade`; per-letter presets `letter_rise`,
`letter_pop`, `letter_drop`, `scatter`, `word_rise`, `word_slam`, `line_slide`; `axes` keyframes and a `wave` on
licensed variable fonts), `path` (static, ticker or rotate on line, band, circle, arc, wave or points, with a tape
ribbon that draws on; a Hebrew ticker runs the other way), `matte` (type as image: window, knockout, zoom-through),
`callout` (line, pill, hand), `draw` (hand-drawn circle, underline, arrow, check, cross, scribble, box, bracket,
burst, heart; the stroke draw-on `annotate.trim` is the base for trim paths later), `counter`, `bars`, `ring`
(tabular figures, en / cs / pl / he number formats, odometer roll; every number sets `claim_review` and needs a
source line) and `ui` (a generic phone or floating cards: review stack, checkout with a gift line and a tap,
notifications; a Hebrew screen mirrors). Sizes are cap heights as a share of the frame width, positions fractions of
the frame. Safe-zone checks per placement; text locked to surfaces stays on the P3 label insert, and there is no
Lottie, camera shake, word build or flash, liquid or 3D type. The gate is `scripts/p8_3_gate.py` and
`scripts/p8_3_review_page.py`. Round 2 (26 Nov 2026, after Ravindra's round 1): renders take the plate's own cadence (50 to 25, 60 to
30) and note a plate that repeats frames under moving type (the round 1 jitter: a 24 fps pack shot whose camera moved
every other frame, forced to 30); a wave keeps its letters anchored to the frame's centre; callouts fail on moving
picture (`anchor_motion`); counters blur in; every data colour is a key; UI screens are drawn from NOVA's review
widget, the Shopify mobile checkout and a lock-screen stack. Defaults from his picks: premium `mask_rise`, callout
`line`, hand-drawn `pen`. Gate round 2: `scripts/p8_3_gate_r2.py`. Round 3 (after his round 2 review, rebuilt from
references): the gift ring is a rotating text badge (`badge`: a solid disc, text all the way round, a centre icon or
word, pop entrance, constant spin); arched ribbon banners with folded `tails`, drawn from the right in Hebrew; callout
style `card` (target point with a ripple, leader, solid text card, one label per moment, on still product moments);
a `box` backing pill on text; the lock screen follows Apple's HIG (Dynamic Island, clock, message and mail
notifications on platters, its own wallpaper). Gate round 3: `scripts/p8_3_gate_r3.py`. Round 4 (27 Nov 2026, after his
round 3 review: the badges were "all too sloppy"): main merged, so every type-motion text is set under a text role of
the text rules (`text_role`, size clamped to the role's px range at 1440 and the 48 px floor, faces and weights the
role allows); a new `badge` element rebuilt from offer ads (seal, crawl, ribbon, banner: words at the ribbon role's
size and the badge sized to them, always upright, a die-cut edge and contact shadow, a pop that settles then a slow
turn); `keep_clear` moves a badge off faces and named objects (the product, or the whole person) for its whole life
and fails when nothing is clear; lock-screen wallpapers are a photo with the depth effect or `bloom_*` gradients drawn
in-engine; callouts default to white cards. Gate round 4: `scripts/p8_3_gate_r4.py`. His round 4 picks are the
defaults: the seal badge, the gold crawl for Hebrew badges, and the lock screen's photo with the depth effect.

P8.4 (26 Nov 2026) product and camera, four new capabilities and a model registry. `camera` is the virtual camera
on stills and footage: push, pan, tilt, an orbit-feel arc, drift, macro or keys on the spec's eases (calm by
default), sub-frame motion blur, uniform scale and one constant cover scale for the whole move; with mattes it lays the
shot out as depth planes (the background filled behind the subject, the subject, a foreground), moves each by its own
share, softens the background and can set a motion render (a headline) between background and product; it also
carries the light sweep over a subject's matte and the texture macro (slow footage with frame blending, a liquid drift
on a still). `product` moves a NOVA product's real 3D model: the GLB comes from the model registry
(`luigi/edit/product/models.json`; `python -m luigi.edit.product.models check`), which fetches it from OneDrive,
exports a .blend-only product once with headless Blender, and checks scale (aspect against the registered one, no
mirrored nodes) and the label (found by name, its front from where the front panel sits on the artwork, stretch round
the pack, mirrored, upside down); a model that fails is refused. HyperFrames renders it with three.js (MIT) in the same
headless Chrome (`runtime/luigi_three.js`, layer kinds `model` and `sprite` in the motion spec): spin ending on the
label front, rise and settle, reveals (out of a line, lit from dark, turned in), ingredients (the black lentil seed's own
GLB, or cut-outs, orbiting, falling or settling round the pack and passing behind it), a light sweep (a 3D spot plus a
sheen band) and the packshot endcard (headline, sub line, offer and logo under the pack, large type in sentence case).
The lens is long and shifted, never tilted, so the pack stays upright and the label square on. `compare` is the before
and after slider and sets the `claim_review` gate flag on every use; `sting` is the logo sting (mask field, sweep,
wipe). Every P8.4 text goes through a text role of the text rules (endcard_headline, endcard_sub_line,
endcard_offer_pill, logo_sting_tagline, before_after_labels, text_behind_subject; a motion text layer takes
`text_role`), so sizes land in the role's px range at 1440 and the weights are the role's; alignment stays per use.
The sunflower's spin in flight landed with P8.2 (#17), so P8.4 adds none of its own.
Not in P8.4: camera shake and tracked text (Skip), parallax 2.5D, the CG product film, the Blender render bridge,
glow and particles (Later). The gate is `scripts/p84_gate.py` and `scripts/p84_review_page.py`.
Round 2 (27 Nov 2026, after Ravindra's round 1 review): a brand rule (`luigi/edit/brands.json`, `luigi/edit/brand.py`):
the Vyora logo goes top centre or top right only, inside the placement's safe zone, and the endcard refuses any other
spot; the camera softens the background by depth (a `depth` map from the depth capability: sharp where the subject
stands, softer with distance, `depth_falloff`); ingredients are true scale (registry `height_mm` per pack and `dims_mm`
for the black lentil seed, 4.7 x 3.5 x 3.2 mm) and `settle` is a rigid-body simulation (ellipsoid seeds, impulse contact
with restitution and friction from published grain measurements, rolling resistance, seed and pack collisions, surfaces
stone, wood and linen, played as slow motion); 3D scenes can stand in a lit set (`set`: a wall photographed from a plate
and a ledge, both lit and shadowed), with reveal style `behind` (the pack rises from behind the ledge's edge); the
sweep's round 3D spot can be turned off (`spot`); the registry sheet is visual (ruler and bank card to scale, the
label's front panel against the camera, materials, pass or fail).
Round 3 (27 Nov 2026): Ravindra's call, "for 3d renders use blenders only", so the product capability's final 3D is
Blender's: `renderer: "blender"` writes a job (`luigi/edit/product/blender_jobs.py`, kind luigi.product.blender/1:
per-frame product and ingredient states sampled from the motion spec, the camera with its lens shift in Blender units,
the GLB's OneDrive path, the registry's sizes and overrides, the output spec) for the Blender host, the laptop, and
composites its RGBA render when it comes back as the `render` input; Blender is the default, and three.js is an opt-in
`renderer: "preview"` for looks and timing, never the final. The brand rule now measures from the screen's edge (72 px
in at 1440 wide), not a platform safe area, for logos on packshots and other content; a logo sting sits in the centre of
the frame (`brand` puts it under the rule if wanted). Ingredient count defaults to 24. Orbit planes are for stills; on
footage the camera takes layered planes (push in, a headline between planes). Ravindra chose to merge after round 3;
the Blender spin and registry renders come as their own review and PR.

P9.1 (25 Nov 2026) shaping and emoji, in `text/shaping.py`: with uharfbuzz installed (0.57.0, HarfBuzz 15, pinned in
requirements-lock.txt) every word is shaped and drawn from its glyph outlines by HarfBuzz's own rasterizer: GPOS
kerning, ligatures (fi, ffi, fl), mark positioning, the font's tabular figures, Hebrew runs shaped right to left with
numbers and emoji in their bidi places; a style's `features` turns OpenType features on or off (`{"liga": false}`) and
`shaping: off` keeps Pillow's basic layout. Without uharfbuzz the engine falls back to Pillow (kern table only, no
ligatures). Colour emoji come from the bundled Noto Color Emoji (`luigi/assets/fonts/NotoColorEmoji.ttf`, OFL, CBDT
bitmaps): skin tones, ZWJ sequences, flags and keycaps form one emoji, scaled to 0.82 of the text's em; a text font
needs no emoji glyphs. Emoji are allowed in captions for all NOVA brands: `emoji` maps caption words to the emoji set
after them on a no-break space (`{"glows": "✨"}`, a caption preset is needed), and any element or title text may
carry them. Goldens for widths, glyphs and ink boxes are in `tests/golden_shaping.json`; the before/after render is
`scripts/p9_1_shaping_demo.py`.

Tests: `pytest -m golden` needs the golden clips; `LUIGI_ML=1 pytest -m ml` runs a model.

## Tests

```bash
scripts/ci_local.sh                 # local CI: tests, ruff, bandit, pip-audit; posts a PR status (hosted Actions are off)
python -m pytest -m "not live"     # about 330 tests, around 2 minutes; "live" tests call paid providers (LUIGI_LIVE=1)
```

## Windows notes (17 Oct 2026)

- `make` now returns its file list with forward slashes on every OS.
- The build manifest is written under a lock. Parallel generation lost entries on macOS and failed outright on
  Windows.
- The web studio reads any unread request body before it refuses a POST. Otherwise Windows resets the socket.
- The cache goes to `%LOCALAPPDATA%\luigi\cache` by default. Set `LUIGI_CACHE` to move it, for example
  `D:\Claude_Local\luigi_cache`.

## Security

`docs/SECURITY.md` lists every security hotspot (keys, SSRF, command and path injection, the local web studio,
spend, cache integrity, image decoders, supply chain), how it is handled and the test that pins it down. CI runs the
tests on Linux, Windows and macOS plus ruff, bandit and pip-audit on every push.

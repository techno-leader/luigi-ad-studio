"""The studio pipeline: workspace -> project -> film, and the stages that turn a film spec into delivered files.

    plan     validate the spec, resolve providers, estimate cost (spends nothing)
    stills   generate keyframes (reference edits for anything with the real product)
    clips    animate stills (start frame, optional end frame or the previous clip's last frame)
    sound    music bed, sound effects, room tones, voice
    sheet    a contact sheet of the cut at phone size (no encode) for a look before the master
    master   render, loudness to -14 LUFS / -1 dBTP on the muxed file, 4:5 crop, SRT, meta, verification, strip

Every generated file is content-addressed (sha256 of model, prompt, parameters and the bytes of every input), so a
re-run costs nothing and a changed prompt never reuses a stale file. Every paid call is reserved against the
project budget before it starts and recorded in the ledger after.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import os
import platform
import re
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from . import safety, spec, styles
from .ledger import BudgetExceeded, Ledger
from .media import audio as A
from .media import ffmpeg
from .media import typekit as T
from .media import verify as V
from .media.looks import drift_card
from .media.timeline import Timeline
from .providers import Router
from .providers.base import ProviderError, file_sha256

CLOUD_MARKERS = ("CloudStorage", "OneDrive", "Dropbox", "Google Drive", "iCloud")
_MANIFEST_LOCK = threading.Lock()


def default_cache_root() -> Path:
    env = os.environ.get("LUIGI_CACHE")
    if env:
        return Path(env)
    if platform.system() == "Darwin":
        return Path.home() / "Library" / "Caches" / "luigi"
    if platform.system() == "Windows":
        return Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "luigi" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "luigi"


def in_cloud_folder(p: Path) -> bool:
    s = str(Path(p).resolve())
    return any(m in s for m in CLOUD_MARKERS)


# ------------------------------------------------------------------ workspace and project

def workspace_root(explicit: str | os.PathLike | None = None) -> Path:
    """The workspace a command works in, the same for `luigi` and `luigi edit`: the folder named (-w), else
    $LUIGI_WORKSPACE, else ./workspace when there is one, else the current folder."""
    root = explicit or os.environ.get("LUIGI_WORKSPACE")
    if not root:
        root = "workspace" if Path("workspace").is_dir() else "."
    return Path(root).expanduser()

class Workspace:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root).resolve()
        cfg = self.root / "luigi.json"
        self.config = spec.read_json(cfg) if cfg.is_file() else {}
        self.env_file = self.root / ".env"
        self.brands_dir = self.root / "brands"
        self.projects_dir = self.root / "projects"
        c = self.config.get("cache_dir")
        self.cache_root = Path(c).expanduser() if c else default_cache_root()

    def init(self) -> None:
        for d in (self.brands_dir, self.projects_dir):
            d.mkdir(parents=True, exist_ok=True)
        cfg = self.root / "luigi.json"
        if not cfg.exists():
            cfg.write_text(json.dumps({
                "providers": {"order": ["fal", "higgsfield", "local"], "pins": {}, "overrides": {}},
                "budget_usd": 20.0, "concurrency": 3}, indent=2) + "\n", encoding="utf-8")
            self.config = spec.read_json(cfg)

    def brand(self, slug: str) -> spec.Brand:
        return spec.Brand.load(safety.safe_join(self.brands_dir, safety.check_slug(slug, "brand")))

    def brands(self) -> list[str]:
        return sorted(p.name for p in self.brands_dir.glob("*") if (p / "brand.json").is_file()) if self.brands_dir.is_dir() else []

    def project(self, slug: str) -> Project:
        return Project(self, safety.check_slug(slug, "project"))

    def projects(self) -> list[str]:
        return sorted(p.name for p in self.projects_dir.glob("*") if (p / "project.json").is_file()) if self.projects_dir.is_dir() else []

    def router(self, provider: str | None = None) -> Router:
        pc = self.config.get("providers") or {}
        return Router(order=pc.get("order"), pins=pc.get("pins"), catalog_overrides=pc.get("overrides"), env_file=self.env_file, only=provider)


class Project:
    def __init__(self, ws: Workspace, slug: str):
        self.ws = ws
        self.slug = slug
        self.root = safety.safe_join(ws.projects_dir, slug)
        pj = self.root / "project.json"
        self.data = spec.read_json(pj) if pj.is_file() else {}
        self.films_dir = self.root / "films"
        self.build_dir = self.root / "build"
        self.exports_dir = self.root / "EXPORTS"
        self.ledger = Ledger(self.root / "ledger.jsonl", float(self.data.get("budget_usd", ws.config.get("budget_usd", 20.0))))

    def create(self, brand: str, title: str = "", budget: float | None = None) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.films_dir.mkdir(exist_ok=True)
        self.data = {"schema": "luigi.project/1", "slug": self.slug, "brand": brand, "title": title or self.slug,
                     "budget_usd": float(budget if budget is not None else self.ws.config.get("budget_usd", 20.0)), "created": time.strftime("%Y-%m-%d")}
        (self.root / "project.json").write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
        self.ledger = Ledger(self.root / "ledger.jsonl", self.data["budget_usd"])

    def brand(self) -> spec.Brand:
        return self.ws.brand(self.data["brand"])

    def film(self, fid: str) -> spec.Film:
        return spec.Film.load(safety.safe_join(self.films_dir, safety.check_slug(fid, "film") + ".json"))

    def films(self) -> list[str]:
        return sorted(p.stem for p in self.films_dir.glob("*.json")) if self.films_dir.is_dir() else []

    def cache(self) -> Path:
        return self.ws.cache_root / self.slug


# ------------------------------------------------------------------ builder
def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()



# Before the prompt rule (4 Dec 2026) Luigi added each style's text to a still or move prompt, and the cache key hashed
# that. These rebuild only the old key, so media made then is found and kept: the rule never causes a paid remake.
def _legacy_still(style, prompt: str, has_product_ref: bool) -> str:
    p = prompt.strip() + (style.product_guidance if has_product_ref else "")
    return p + style.still_guidance


def _legacy_move(style, move: str) -> str:
    return move.strip() + style.move_guidance

class Builder:
    def __init__(self, project: Project, film_id: str, router: Router | None = None, log: Callable[[str], None] = print, concurrency: int | None = None):
        self.p = project
        self.film = project.film(film_id)
        self.brand = project.brand()
        self.style = styles.get(self.film.get("style", "native"))
        self.router = router or project.ws.router()
        self._log = log
        self.conc = max(1, min(8, int(concurrency or project.ws.config.get("concurrency", 3))))
        self.assets = project.build_dir / "assets"
        self.manifest_path = project.build_dir / "manifest.json"
        self.out_dir = safety.safe_join(project.exports_dir, self.film.id)
        prod = self.brand.products().get(self.film.get("product", ""), {})
        self.ctx = styles.Ctx(palette=self.brand.palette, film=self.film.data, brand_name=self.brand.name, product_name=prod.get("name", ""))
        T.set_fonts(T.Fonts(self.brand.fonts()))
        self._images: dict = {}

    def log(self, msg: str) -> None:
        self._log(safety.redact(msg))

    # ---------------- manifest
    def _manifest(self) -> dict:
        if self.manifest_path.is_file():
            try:
                return json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return {}
        return {}

    def _remember(self, key: str, row: dict) -> None:
        # generation runs in a thread pool: serialise the read-modify-write so no entry is lost, and give each
        # writer its own temp file (Windows refuses os.replace while another thread holds the same temp file)
        with _MANIFEST_LOCK:
            m = self._manifest()
            m[key] = row
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.manifest_path.with_name(f"manifest.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(m, indent=1), encoding="utf-8")
            for attempt in range(20):   # another process (a second `make`, or a cloud-sync client) can hold the file for a moment
                try:
                    os.replace(tmp, self.manifest_path)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.25)

    # ---------------- references
    def ref_path(self, ref: str, must_exist: bool = True) -> Path | None:
        kind, name = ref.split(":", 1)
        if kind == "product":
            return self.brand.product_image(self.film.get("product"), name)
        if kind == "file":
            return safety.safe_join(self.brand.root, name)
        if kind == "still":
            p = self.still_path(name)
        elif kind == "clip":
            p = self.clip_path(name)
        elif kind == "lastframe":
            clip = self.clip_path(name)
            p = clip.with_name(clip.stem + "_last.png")
            if clip.is_file() and not p.is_file():
                ffmpeg.last_frame(clip, p)
        else:
            return None
        if must_exist and not p.is_file():
            raise ProviderError(f"{ref} has not been generated yet")
        return p

    def _still_req(self, sid: str) -> dict:
        s = self.film.data["stills"][sid]
        refs = list(s.get("refs") or [])
        prompt = s["prompt"]        # the agent's own prompt, sent as written: Luigi never adds to it (the prompt rule, luigi.genprompt)
        cap = "image_edit" if refs else "image"
        prov = self.router.get(cap)
        ref_hashes = []
        for r in refs:
            rp = self.ref_path(r, must_exist=False)
            ref_hashes.append(file_sha256(rp) if rp and rp.is_file() else f"pending:{r}")
        base = {"cap": cap, "prov": prov.name, "model": prov.model_for(cap), "refs": ref_hashes, "aspect": s.get("aspect", "9:16"),
                "res": s.get("resolution", "2K"), "seed": s.get("seed", self.film.get("seed"))}
        key = _h({**base, "prompt": prompt})
        old = _h({**base, "prompt": _legacy_still(self.style, prompt, any(r.startswith("product:") for r in refs))})
        if not self._at("stills", sid, key, ".png").is_file() and self._at("stills", sid, old, ".png").is_file():
            return {"cap": cap, "prov": prov, "prompt": prompt, "refs": refs, "key": old, "before_rule": True}   # made under the old rule: kept
        return {"cap": cap, "prov": prov, "prompt": prompt, "refs": refs, "key": key}

    def _keep_made(self, probs: list[str]) -> list[str]:
        """A starter's example prompt is refused only where something new would be generated from it. A film made
        before the prompt rule (with `luigi film new`) keeps building from its media, under the old or the new key:
        rewriting the prompt would change the key and pay for it again."""
        sounds = {what: (cap, req) for what, cap, req in self._sound_reqs()}
        out = []
        for p in probs:
            m = re.match(r"^(still|clip) (\S+): .*starter template's example", p) or re.match(r"^(music|sfx \d+|ambience \d+): .*starter template's example", p)
            made = False
            try:
                if m and m.group(1) == "still":
                    made = self.still_path(m.group(2)).is_file()
                elif m and m.group(1) == "clip":
                    made = self.clip_path(m.group(2)).is_file()
                elif m and m.group(1) in sounds and self.router.can(sounds[m.group(1)][0]):
                    made = self._sound_cached(*sounds[m.group(1)])[1]
            except (KeyError, ProviderError):
                made = False
            if not made:
                out.append(p)
        return out

    def _at(self, kind: str, name: str, key: str, ext: str) -> Path:
        return self.assets / kind / f"{safety.slugify(name)}-{key[:12]}{ext}"

    def _made_before_rule(self, what: str) -> bool:
        kind, name = what.split(" ", 1)
        try:
            return bool((self._still_req(name) if kind == "still" else self._clip_req(name)).get("before_rule"))
        except Exception:  # noqa: BLE001
            return False

    def still_path(self, sid: str) -> Path:
        r = self._still_req(sid)
        return self.assets / "stills" / f"{safety.slugify(sid)}-{r['key'][:12]}.png"

    def _clip_req(self, cid: str) -> dict:
        c = self.film.data["clips"][cid]
        end = c.get("end")
        cap = "video_end" if end else "video"
        prov = self.router.get(cap)
        move = c["move"]            # as written, like a still's prompt
        hs = []
        for r in (c["start"], end):
            if not r:
                hs.append(None)
                continue
            rp = self.ref_path(r, must_exist=False)
            hs.append(file_sha256(rp) if rp and rp.is_file() else f"pending:{r}")
        base = {"cap": cap, "prov": prov.name, "model": prov.model_for(cap, bool(c.get("pro"))), "start": hs[0], "end": hs[1],
                "sec": int(c.get("seconds", 5)), "neg": c.get("negative", ""), "pro": bool(c.get("pro"))}
        key, old = _h({**base, "move": move}), _h({**base, "move": _legacy_move(self.style, move)})
        out = {"cap": cap, "prov": prov, "move": move, "key": key, "end": end, "seconds": int(c.get("seconds", 5)), "pro": bool(c.get("pro"))}
        if not self._at("clips", cid, key, ".mp4").is_file() and self._at("clips", cid, old, ".mp4").is_file():
            out.update(key=old, before_rule=True)          # made under the old rule: kept, never made again because of the rule
        return out

    def clip_path(self, cid: str) -> Path:
        r = self._clip_req(cid)
        return self.assets / "clips" / f"{safety.slugify(cid)}-{r['key'][:12]}.mp4"

    # ---------------- plan
    def plan(self) -> dict:
        pid = self.film.get("product")
        try:
            starter = self.style.template(self.brand, pid) if pid in self.brand.products() else None
        except Exception:  # noqa: BLE001 (a brand pack the starter cannot read: no comparison, the marker check still runs)
            starter = None
        probs = self._keep_made(spec.validate_film(self.film, self.brand, set(styles.STYLES), template=starter))
        est: dict[str, float] = {}
        todo = {"stills": 0, "clips": 0, "cached_stills": 0, "cached_clips": 0}
        caps_needed = set()
        for s in (self.film.get("stills") or {}).values():
            cap = "image_edit" if s.get("refs") else "image"
            caps_needed.add(cap)
        for c in (self.film.get("clips") or {}).values():
            caps_needed.add("video_end" if c.get("end") else "video")
        snd = self.film.data
        if (snd.get("music") or {}).get("prompt") and not (snd.get("music") or {}).get("file"):
            caps_needed.add("music")
        if snd.get("sfx") or snd.get("ambience"):
            caps_needed.add("sfx")
        if snd.get("voice"):
            caps_needed.add("tts")
        missing = [c for c in sorted(caps_needed) if not self.router.can(c)]
        if "video_end" in missing and self.router.can("video"):
            probs.append("no provider here can animate to an end frame: switch those clips to start 'lastframe:<previous clip>' (oner fallback)")
            missing.remove("video_end")
        for c in missing:
            probs.append(f"no available provider for {c}")
        if not probs or all(not p.startswith("no available") for p in probs):
            try:
                for sid in self.film.get("stills") or {}:
                    r = self._still_req(sid)
                    if self.still_path(sid).is_file():
                        todo["cached_stills"] += 1
                    else:
                        todo["stills"] += 1
                        est[r["prov"].name] = est.get(r["prov"].name, 0) + r["prov"].estimate(r["cap"])
                for cid in self.film.get("clips") or {}:
                    if (self.film.data["clips"][cid].get("end") and not self.router.can("video_end")):
                        continue
                    r = self._clip_req(cid)
                    if self.clip_path(cid).is_file():
                        todo["cached_clips"] += 1
                    else:
                        todo["clips"] += 1
                        est[r["prov"].name] = est.get(r["prov"].name, 0) + r["prov"].estimate(r["cap"], seconds=r["seconds"], pro=r["pro"])
                for cap, n, kw in (("music", 1 if "music" in caps_needed else 0, {"seconds": self.film.duration() + 2}),
                                   ("sfx", len(snd.get("sfx") or []) + len(snd.get("ambience") or []), {}),
                                   ("tts", len(snd.get("voice") or []), {"chars": sum(len(v.get("text", "")) for v in snd.get("voice") or [])})):
                    if n and self.router.can(cap):
                        pv = self.router.get(cap)
                        est[pv.name] = est.get(pv.name, 0) + pv.estimate(cap, **kw) * (n if cap == "sfx" else 1)
            except ProviderError as e:
                probs.append(str(e))
        for i, s in enumerate(self.film.timed_shots()):
            src = s.get("src", "")
            if src.startswith("clip:") and src[5:] in (self.film.get("clips") or {}):
                sec = (self.film.data["clips"][src[5:]]).get("seconds", 5)
                sp = s.get("speed", 1.0)
                s0, s1 = (sp if isinstance(sp, list) else [sp, sp])
                need = float(s.get("in", 0)) + float(s["dur"]) * (s0 + s1) / 2
                if need > sec + 0.05:
                    probs.append(f"shot {i + 1} needs {need:.1f}s of {src} but the clip is {sec}s (it would freeze)")
        total = round(sum(est.values()), 3)
        notes = []
        old = [k for k in [*(f"still {x}" for x in self.film.get("stills") or {}), *(f"clip {x}" for x in self.film.get("clips") or {})] if self._made_before_rule(k)]
        if old:
            notes.append(f"{len(old)} cached image(s) and clip(s) ({', '.join(old[:6])}) were made before the prompt rule, when Luigi added the style's "
                         "text to the prompt; they are kept as they are and not made again")
        return {"film": self.film.id, "style": self.style.name, "duration": self.film.duration(), "problems": probs, "providers": self.router.table(),
                "notes": notes, "todo": todo, "estimate_usd": {k: round(v, 3) for k, v in est.items()}, "estimate_total": total,
                "spent_usd": self.p.ledger.spent(), "budget_usd": self.p.ledger.budget}

    # ---------------- paid generation helpers
    def _paid(self, label: str, prov, cap: str, est: float, fn: Callable):
        rid = self.p.ledger.reserve(est, label) if est > 0 else None
        try:
            res = fn()
        except Exception:
            if rid:
                self.p.ledger.release(rid)
            raise
        if rid:
            self.p.ledger.settle(rid, label, res.usd, prov.name, res.model)  # charge recorded and hold dropped together
        elif res.usd > 0:
            self.p.ledger.record(label, res.usd, prov.name, res.model)
        return res

    def _levels(self, items: dict, deps: Callable[[str], list[str]]) -> list[list[str]]:
        """Topological waves: items whose dependencies are done come first."""
        left, done, waves = set(items), set(), []
        while left:
            wave = sorted(i for i in left if all(d in done or d not in items for d in deps(i)))
            if not wave:
                raise spec.SpecError([f"circular references among {', '.join(sorted(left))}"])
            waves.append(wave)
            done |= set(wave)
            left -= set(wave)
        return waves

    def stills(self, only: list[str] | None = None, limit: int | None = None) -> list[Path]:
        st = self.film.get("stills") or {}
        made: list[Path] = []
        waves = self._levels(st, lambda sid: [r.split(":", 1)[1] for r in st[sid].get("refs") or [] if r.startswith("still:")])
        count = 0
        for wave in waves:
            wave = [s for s in wave if not only or s in only]
            jobs = []
            for sid in wave:
                out = self.still_path(sid)
                if out.is_file():
                    made.append(out)
                    continue
                if limit is not None and count >= limit:
                    continue
                count += 1
                jobs.append(sid)
            if not jobs:
                continue

            def one(sid: str) -> Path:
                r = self._still_req(sid)
                out = self.assets / "stills" / f"{safety.slugify(sid)}-{r['key'][:12]}.png"
                out.parent.mkdir(parents=True, exist_ok=True)
                refs = [self.ref_path(x) for x in r["refs"]]
                s = st[sid]
                res = self._paid(f"still {self.film.id}/{sid}", r["prov"], r["cap"], r["prov"].estimate(r["cap"]),
                                 lambda: r["prov"].image(r["prompt"], out, refs=refs, aspect=s.get("aspect", "9:16"), resolution=s.get("resolution", "2K"),
                                                         seed=s.get("seed", self.film.get("seed"))))
                self._remember("still:" + out.name, {"film": self.film.id, "id": sid, "provider": res.provider, "model": res.model, "usd": res.usd,
                                                     "prompt": r["prompt"], "suggestion": s.get("suggestion"), "written_by": s.get("written_by"),
                                                     "refs": r["refs"], "made": time.strftime("%Y-%m-%d %H:%M")})
                self.log(f"  still {sid} <- {res.provider}/{res.model} (USD {res.usd:.2f})")
                return out
            made += self._pool(one, jobs)
        return made

    def clips(self, only: list[str] | None = None, limit: int | None = None) -> list[Path]:
        cl = self.film.get("clips") or {}

        def deps(cid):
            c = cl[cid]
            return [r.split(":", 1)[1] for r in (c.get("start"), c.get("end")) if r and r.startswith("lastframe:")]
        made: list[Path] = []
        count = 0
        for wave in self._levels(cl, deps):
            wave = [c for c in wave if not only or c in only]
            jobs = []
            for cid in wave:
                if self.clip_path(cid).is_file():
                    made.append(self.clip_path(cid))
                    continue
                if limit is not None and count >= limit:
                    continue
                count += 1
                jobs.append(cid)
            if not jobs:
                continue

            def one(cid: str) -> Path:
                r = self._clip_req(cid)
                c = cl[cid]
                out = self.assets / "clips" / f"{safety.slugify(cid)}-{r['key'][:12]}.mp4"
                out.parent.mkdir(parents=True, exist_ok=True)
                start = self.ref_path(c["start"])
                end = self.ref_path(c["end"]) if c.get("end") else None
                est = r["prov"].estimate(r["cap"], seconds=r["seconds"], pro=r["pro"])
                res = self._paid(f"clip {self.film.id}/{cid}", r["prov"], r["cap"], est,
                                 lambda: r["prov"].video(r["move"], start, out, end=end, seconds=r["seconds"], negative=c.get("negative", ""), pro=r["pro"]))
                self._remember("clip:" + out.name, {"film": self.film.id, "id": cid, "provider": res.provider, "model": res.model, "usd": res.usd,
                                                    "move": r["move"], "suggestion": c.get("suggestion"), "written_by": c.get("written_by"),
                                                    "start": c["start"], "end": c.get("end"), "made": time.strftime("%Y-%m-%d %H:%M")})
                self.log(f"  clip {cid} <- {res.provider}/{res.model} {r['seconds']}s (USD {res.usd:.2f})")
                return out
            made += self._pool(one, jobs)
        return made

    def _pool(self, fn: Callable, items: list[str]) -> list[Path]:
        out, errors = [], []
        with cf.ThreadPoolExecutor(self.conc) as ex:
            futs = {ex.submit(fn, i): i for i in items}
            for f in cf.as_completed(futs):
                try:
                    out.append(f.result())
                except BudgetExceeded:
                    raise
                except Exception as e:  # report every failure, keep the rest
                    errors.append(f"{futs[f]}: {safety.redact(e)}")
                    self.log(f"  FAILED {futs[f]}: {safety.redact(e)[:300]}")
        if errors:
            raise ProviderError("; ".join(errors)[:1500])
        return out

    # ---------------- sound
    def _sound_cached(self, cap: str, req: dict, rename: bool = False) -> tuple[Path, bool]:
        """(path, made already). Named by kind and key: no prompt words in exported packages. A file made before under a
        name with the prompt's words is never made again: making renames it (no cost); planning only reads it."""
        prov = self.router.get(cap)
        key = _h({"cap": cap, "prov": prov.name, "model": prov.model_for(cap), **req})
        out = self.assets / "sound" / f"{cap}-{key[:12]}.wav"
        legacy = self.assets / "sound" / f"{cap}-{safety.slugify(req.get('prompt') or req.get('text', ''))[:24]}-{key[:12]}.wav"
        if not out.is_file() and legacy.is_file():
            if not rename:
                return legacy, True
            legacy.rename(out)
            if legacy.with_suffix(".words.json").is_file():
                legacy.with_suffix(".words.json").rename(out.with_suffix(".words.json"))
        return out, out.is_file()

    def _sound_reqs(self) -> list[tuple[str, str, dict]]:
        """(what, cap, request) for every sound the film generates, in the order sound() makes them."""
        d, out = self.film.data, []
        m = d.get("music") or {}
        if m.get("prompt") and not m.get("file"):
            out.append(("music", "music", {"prompt": m["prompt"], "seconds": round(float(m.get("seconds", self.film.duration() + 2)), 1)}))
        for i, e in enumerate(d.get("sfx") or [], 1):
            out.append((f"sfx {i}", "sfx", {"prompt": e["prompt"], "seconds": round(float(e.get("seconds", 1.5)), 2), "influence": e.get("influence", 0.7)}))
        for i, e in enumerate(d.get("ambience") or [], 1):
            out.append((f"ambience {i}", "sfx", {"prompt": e["prompt"], "seconds": round(float(e.get("seconds", 8.0)), 2), "influence": e.get("influence", 0.35)}))
        return out

    def _sound_file(self, cap: str, req: dict) -> Path:
        prov = self.router.get(cap)
        out, made = self._sound_cached(cap, req, rename=True)
        if made:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        if cap == "music":
            res = self._paid(f"music {self.film.id}", prov, cap, prov.estimate(cap, seconds=req["seconds"]), lambda: prov.music(req["prompt"], out, req["seconds"]))
        elif cap == "sfx":
            res = self._paid(f"sfx {self.film.id}", prov, cap, prov.estimate(cap), lambda: prov.sfx(req["prompt"], out, req["seconds"], req.get("influence", 0.7)))
        else:
            res = self._paid(f"voice {self.film.id}", prov, cap, prov.estimate(cap, chars=len(req["text"])),
                             lambda: prov.tts(req["text"], out, voice=req.get("voice", "Matilda"), language=req.get("language")))
            out.with_suffix(".words.json").write_text(json.dumps(res.meta.get("words", [])), encoding="utf-8")
        self.log(f"  {cap} <- {res.provider}/{res.model} (USD {res.usd:.2f})")
        return out

    def sound(self) -> dict:
        d = self.film.data
        got: dict = {"sfx": [], "ambience": [], "voice": []}
        m = d.get("music") or {}
        if m.get("file"):
            got["music"] = safety.check_media_file(self.brand.asset(m["file"]), safety.AUDIO_EXT)
        for what, cap, req in self._sound_reqs():
            f = self._sound_file(cap, req)
            if what == "music":
                got["music"] = f
            else:
                got["sfx" if what.startswith("sfx") else "ambience"].append(f)
        for v in d.get("voice") or []:
            got["voice"].append(self._sound_file("tts", {"text": v["text"], "voice": v.get("voice", "Matilda"), "language": v.get("language")}))
        return got

    # ---------------- timeline
    def _image(self, path: Path) -> Image.Image:
        k = str(path)
        if k not in self._images:
            with safety.open_image(path) as im:
                im = im.convert("RGB")
                if max(im.size) > 2400:
                    im.thumbnail((2400, 2400), Image.LANCZOS)
                self._images[k] = im.copy()
        return self._images[k]

    def _packshot(self, key: str, s: dict) -> Image.Image:
        """The real product photo, untouched, set in the lower part of the frame over its own edge colour, leaving the
        top band clear for the end-card type. Label pixels are never generated or redrawn."""
        ck = ("packshot", key, s.get("photo_w", 1000), s.get("bottom", 60))
        if ck in self._images:
            return self._images[ck]
        photo = self._image(self.brand.product_image(self.film.get("product"), key))
        import numpy as np
        a = np.asarray(photo).astype(np.float32)
        edge = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3), a[:, :6].reshape(-1, 3), a[:, -6:].reshape(-1, 3)])
        bg = tuple(int(x) for x in np.median(edge, axis=0))
        canvas = Image.new("RGB", (T.W, T.H), bg)
        w = int(s.get("photo_w", 1000))
        h = int(photo.height * w / photo.width)
        if h > 1300:
            h = 1300
            w = int(photo.width * h / photo.height)
        ph = photo.resize((w, h), Image.LANCZOS)
        y = T.H - int(s.get("bottom", 60)) - h
        ys = np.minimum(1.0, np.arange(h) / max(1, min(160, h // 4)))
        xs = np.minimum(1.0, np.minimum(np.arange(w), np.arange(w)[::-1]) / max(1, min(80, w // 8)))
        mask = Image.fromarray((np.minimum(ys[:, None], xs[None, :]) * 255).astype(np.uint8))
        canvas.paste(ph, ((T.W - w) // 2, y), mask)
        self._images[ck] = canvas
        return canvas

    def timeline(self, sound: dict | None = None) -> Timeline:
        d = self.film.data
        fps = int(d.get("fps", 30))
        tl = Timeline(fps=fps, dur=self.film.duration(), cache=self.p.cache() / self.film.id, step=self.style.step)
        self.style.setup(tl, self.ctx)
        for i, s in enumerate(self.film.timed_shots()):
            kind, name = s["src"].split(":", 1)
            kw = {"scale": s.get("scale", 1.0), "cx": s.get("cx", 0.5), "cy": s.get("cy", 0.5), "label": s.get("label", s["src"])}
            if kind == "clip":
                tl.shot(s["tl_in"], s["tl_out"], src=self.ref_path(s["src"]), src_in=float(s.get("in", 0.0)), speed=s.get("speed", 1.0), **kw)
            elif kind == "packshot":
                tl.shot(s["tl_in"], s["tl_out"], image=self._packshot(name, s), **kw)
            elif kind == "color":
                col = spec.hex_rgb(name if name.startswith("#") else self.brand.data.get("palette", {}).get(name, spec.DEFAULT_PALETTE.get(name, "#000000")))
                tl.shot(s["tl_in"], s["tl_out"], image=drift_card(col, 18), **kw)
            else:
                tl.shot(s["tl_in"], s["tl_out"], image=self._image(self.ref_path(s["src"])), **kw)
            if i > 0:
                tl.cut(s["tl_in"], s.get("cut", self.style.default_cut), float(s.get("cut_d", self.style.default_cut_d)))
        for item in d.get("type") or []:
            item = dict(item)
            item.setdefault("until", self.film.duration())
            tl.gfx(lambda im, t, item=item: self.style.draw(im, item, t, self.ctx))
        if sound:
            m = d.get("music") or {}
            if sound.get("music"):
                tl.music(sound["music"], gain_db=float(m.get("gain_db", -16)), start=float(m.get("start", 0)), env=m.get("env"))
            for i, (e, f) in enumerate(zip(d.get("sfx") or [], sound.get("sfx", []), strict=True), 1):
                tl.sfx(f, float(e["at"]), gain_db=float(e.get("gain_db", -14)), pan=float(e.get("pan", 0)), label=str(e.get("label") or f"sfx {i}")[:40])
            for e, f in zip(d.get("ambience") or [], sound.get("ambience", []), strict=True):
                tl.ambience(f, float(e.get("from", 0)), float(e.get("to", self.film.duration())), gain_db=float(e.get("gain_db", -26)))
            for v, f in zip(d.get("voice") or [], sound.get("voice", []), strict=True):
                tl.voice(f, float(v.get("at", 0)), gain_db=float(v.get("gain_db", 0)))
            if d.get("voice"):
                tl.duck(float((d.get("music") or {}).get("duck_db", -8)))
        return tl

    def captions(self, sound: dict | None = None) -> list[tuple[float, float, str]]:
        caps = []
        dur = self.film.duration()
        for item in self.film.get("type") or []:
            txt = " ".join(str(item.get(k, "")) for k in ("text", "who") if item.get(k)).strip()
            if item.get("kind") == "endcard":
                txt = " ".join(str(item.get(k, "")) for k in ("name", "claim", "sub") if item.get(k)) or self.ctx.product_name
            if txt:
                caps.append((float(item.get("at", 0)), float(item.get("until", dur)), txt))
        for v in self.film.get("voice") or []:
            caps.append((float(v.get("at", 0)), float(v.get("at", 0)) + max(1.0, len(v["text"]) / 15), v["text"]))
        return sorted(caps)

    # ---------------- outputs
    def sheet(self, out: Path | None = None, n: int = 12, width: int = 270) -> Path:
        tl = self.timeline()
        tl.prepare()
        th = int(width * 16 / 9)
        cols = 6
        sheet = Image.new("RGB", (cols * (width + 4), ((n + cols - 1) // cols) * (th + 4)), (255, 255, 255))
        from PIL import ImageDraw
        for i in range(n):
            t = tl.dur * (i + 0.5) / n
            im = tl.frame(t).resize((width, th))
            d = ImageDraw.Draw(im)
            for y in (T.SAFE_TOP, T.SAFE_BOT):
                d.line((0, y * width / 1080, width, y * width / 1080), fill=(255, 0, 255), width=1)
            d.rectangle((0, 0, 58, 14), fill=(0, 0, 0))
            d.text((2, 1), f"{t:.1f}s", fill=(255, 255, 255))
            sheet.paste(im, ((i % cols) * (width + 4), (i // cols) * (th + 4)))
        out = out or (self.p.build_dir / "sheets" / f"{self.film.id}_sheet.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out, quality=80)
        return out

    def master(self, stems: bool = True, overlay: bool = False, web: bool = True) -> dict:
        t0 = time.time()
        sound = self.sound()
        tl = self.timeline(sound)
        od = self.out_dir
        od.mkdir(parents=True, exist_ok=True)
        base = od / self.film.id
        work = self.p.cache() / self.film.id / "_audio"
        work.mkdir(parents=True, exist_ok=True)
        raw = tl.mix(work / "mix_raw.wav", stems_dir=(od / "stems") if stems else None, tag=self.film.id)
        norm = work / "mix_norm.wav"
        ln = A.normalise(raw, norm, lufs=-14.0, true_peak=-1.5)
        mp4 = base.with_name(self.film.id + "_9x16.mp4")
        self.log(f"  rendering {mp4.name} ({tl.dur:.1f}s)")
        tl.render(mp4, audio_wav=norm, crf=18)
        m = A.measure(mp4)
        if m["TP"] > -1.0:
            fix = work / "mix_fix.wav"
            A.normalise(raw, fix, lufs=-14.0, true_peak=-2.8)
            tmp = mp4.with_name(mp4.stem + "_tmp.mp4")
            A.remux_audio(mp4, fix, tmp)
            os.replace(tmp, mp4)
            m = A.measure(mp4)
        crop = base.with_name(self.film.id + "_4x5.mp4")
        ffmpeg.run(["-y", "-loglevel", "error", "-i", safety.media_arg(mp4), "-vf", "crop=1080:1350:0:285", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                    "-c:a", "copy", "-movflags", "+faststart", safety.media_arg(crop)])
        mc = A.measure(crop)
        srt = base.with_name(self.film.id + ".srt")
        write_srt(self.captions(sound), tl.dur, srt)
        strip = V.strip(mp4, base.with_name(self.film.id + "_strip.jpg"), n=12, width=180)
        exempt = [(float(i.get("at", 0)), float(i.get("until", tl.dur))) for i in self.film.get("type") or [] if i.get("kind") in self.style.exempt_kinds]
        sz = V.safe_zone(tl, step=0.5, exempt=exempt)
        hooks = [i for i in self.film.get("type") or [] if i.get("kind") in ("hook", "quote")]
        first = min(hooks, key=lambda i: i.get("at", 0)) if hooks else None
        lint = []
        for line, _ in self.film.copy_lines():
            lint += safety.lint_copy(line, self.brand.forbidden())
        ver = {"film": self.film.id, "file": mp4.name, "duration_s": round(ffmpeg.duration(mp4), 2), "fps": tl.fps, "size": "1080x1920",
               "loudness_9x16": m, "loudness_4x5": mc, "normalise": ln.get("method"), "freezes_over_1.2s": V.freezes(mp4), "black_over_0.3s": V.blacks(mp4),
               "safe_zone": sz, "first_line_hold_s": round(float(first.get("until", 0)) - float(first.get("at", 0)), 2) if first else None, "copy_lint": lint,
               "render_s": round(time.time() - t0)}
        # every master counts: the 9:16 and its 4:5 crop each meet loudness and true peak, and black frames fail the film
        # unless the film declares them (`black_ok`: [[at, until], ...], e.g. a deliberate fade to black)
        black_ok = [(float(r[0]), float(r[1])) for r in self.film.get("black_ok") or []]
        ver["black_unexpected"] = [t for t in ver["black_over_0.3s"] if not any(a - 0.07 <= t <= b for a, b in black_ok)]
        checks = {"loudness_9x16": m["TP"] <= -1.0 and abs(m["I"] + 14) <= 1.0, "loudness_4x5": mc["TP"] <= -1.0 and abs(mc["I"] + 14) <= 1.0,
                  "no_freezes": not ver["freezes_over_1.2s"], "no_black": not ver["black_unexpected"], "safe_zone": bool(sz["ok"]),
                  "copy_lint": not lint, "first_line_hold": ver["first_line_hold_s"] is None or ver["first_line_hold_s"] >= 2.5}
        ver["checks"] = checks
        ver["failed"] = [k for k, ok in checks.items() if not ok]
        ver["pass"] = not ver["failed"]
        meta = self.meta(tl, sound)
        (od / f"{self.film.id}_verify.json").write_text(json.dumps(ver, indent=1), encoding="utf-8")
        (od / f"{self.film.id}_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        if overlay:
            tl.render_overlay(od / f"{self.film.id}_type_layer.mov")
        if web:
            webp = od / f"{self.film.id}_web.mp4"
            ffmpeg.run(["-y", "-loglevel", "error", "-i", safety.media_arg(mp4), "-vf", "scale=720:1280", "-c:v", "libx264", "-crf", "26", "-preset", "slow",
                        "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", safety.media_arg(webp)])
        self.log(f"  {self.film.id}: {ver['duration_s']}s, {m['I']:.1f} LUFS, TP {m['TP']:.1f}, safe zone {'ok' if sz['ok'] else 'OUT'}, "
                 f"freezes {ver['freezes_over_1.2s'] or 'none'}, {'PASS' if ver['pass'] else 'CHECK: ' + ', '.join(ver['failed'])}")
        return {"verify": ver, "files": sorted(p.as_posix() for p in od.glob("*") if p.is_file()), "strip": Path(strip).as_posix()}   # same shape on every OS

    def meta(self, tl: Timeline, sound: dict) -> dict:
        d = self.film.data
        quotes = []
        for item in d.get("type") or []:
            src = str(item.get("source", ""))
            if src.startswith("quote:"):
                q = self.brand.quotes().get(src[6:], {})
                quotes.append({"on_screen": item.get("text"), "who": q.get("who"), "source": q.get("source"), "full_quote": q.get("text")})
        written = [i.get("text") for i in d.get("type") or [] if i.get("written") and i.get("text")] + list(d.get("written") or [])
        man = self._manifest()
        gen = [dict(v, file=k.split(":", 1)[1]) for k, v in man.items() if v.get("film") == self.film.id]
        return {"film": self.film.id, "title": d.get("title"), "style": self.style.name, "angle": d.get("angle"), "brand": self.brand.name,
                "product": self.ctx.product_name, "shots": tl.describe(), "quotes": quotes, "written": written, "notes": d.get("notes") or [],
                "generated": gen, "spend_usd_project": self.p.ledger.spent(), "disclosure": self.brand.data.get("disclosure", "Contains AI-generated imagery.")}

    def make(self, stages: list[str], limit: int | None = None) -> dict:
        out: dict = {}
        plan = self.plan()
        hard = [p for p in plan["problems"] if "oner fallback" not in p]
        if hard:
            raise spec.SpecError(hard)
        if "stills" in stages:
            out["stills"] = [str(p) for p in self.stills(limit=limit)]
        if "clips" in stages:
            out["clips"] = [str(p) for p in self.clips(limit=limit)]
        if "sound" in stages:
            out["sound"] = {k: (str(v) if isinstance(v, Path) else [str(x) for x in v]) for k, v in self.sound().items()}
        if "sheet" in stages:
            out["sheet"] = str(self.sheet())
        if "master" in stages:
            out["master"] = self.master()
        return out


def write_srt(caps: list[tuple[float, float, str]], dur: float, out: Path) -> Path:
    def ts(x: float) -> str:
        x = max(0.0, x)
        h, m, s = int(x // 3600), int(x % 3600 // 60), x % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")
    rows, i = [], 1
    for s, e, t in sorted((max(0.0, s), min(dur, e), t) for s, e, t in caps if e > s and s < dur):
        rows += [str(i), f"{ts(s)} --> {ts(e)}", safety.clean_dashes(t), ""]
        i += 1
    Path(out).write_text("\n".join(rows), encoding="utf-8")
    return Path(out)


def copy_tree_safe(src: Path, dst: Path) -> None:
    """Copy a template folder without following symlinks out of it."""
    for p in src.rglob("*"):
        if p.is_symlink():
            continue
        rel = p.relative_to(src)
        target = safety.safe_join(dst, str(rel))
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)

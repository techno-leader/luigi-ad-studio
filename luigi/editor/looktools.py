"""The look work's tools on the B4 service API (B6.5).

`make_look_test` is free: it starts a local job (kind `look`) inside a person's approval, like a render. The two paid
tools, `make_asset_sheets` and `make_voice_test`, follow the rule B6 set for its one paid step: the provider must have
been turned on for the project by a person, the call runs only inside the person's approval of exactly this call (what
is sent, how many results, Luigi's estimate of the cost), and inside the project's spend limit. Over the limit nothing
runs and the agent may `request_spend`. No tool picks a look: the person does, on the Plan view.
"""
from __future__ import annotations

from pathlib import Path

from .. import genprompt
from ..agent.api import P_PROJECT, P_REQ, Api, tool
from ..agent.errors import AgentError
from ..agent.redact import text as redact_text
from ..resources import policy as rpolicy
from . import brief as brief_mod
from . import looks, spend

P_RUN = {"type": "string", "description": "run_ id of the edit run (the project's latest when omitted)"}
P_KEY = {"type": "string", "maxLength": 80, "description": "the key start_edit_run gave you"}
P_PROVIDER = {"type": "string", "description": "the paid provider (fal); a person must have turned it on for this project"}


def _view(row: dict, root: Path | None = None) -> dict:
    res = row.get("results") or {}
    return {"look": row["id"], "kind": row["kind"], "state": row["state"], "pick": row.get("pick"), "picked_by": row.get("decided_by"),
            "items": [{k: v for k, v in it.items() if k not in ("path",)} for it in res.get("items", [])], "cost_usd": res.get("cost_usd"),
            "spec": {k: ([genprompt.public(x) for x in v] if k == "sheets" else v) for k, v in (row.get("spec") or {}).items()
                     if k in ("source", "treatments", "sheets", "voices", "lines", "provider", "estimate_usd")}}


@tool("make_look_test", "job", "A look test for a footage-led cut: one beat of the project's own footage (the hook unless you name a range) rendered in two or "
      "three caption treatments, in motion, so the person picks a look before or beside the cut. Local, no cost. Returns a job id at once; the person "
      "compares and picks on the review page's Plan view. Use it when the look is in doubt, not on every job.",
      {"project": P_PROJECT, "source": {"type": "object", "description": "{asset, in, out} in the asset's own frames; the plan's hook when omitted"},
       "treatments": {"type": "array", "items": {"type": "object"}, "description": "two or three of {preset}: caption style ids from list_capabilities; Luigi picks three when omitted"},
       "run": P_RUN, "run_key": P_KEY, "client_request_id": P_REQ}, ("project",))
def make_look_test(api: Api, rec: dict, project: str, source: dict | None = None, treatments: list | None = None, run: str | None = None,
                   run_key: str | None = None) -> dict:
    from . import tools as T

    p, o, _ = T._ctx(api, rec, project)
    r = T._held_run(api, p, run, run_key)              # only the agent that holds the run starts one (a person starts one on the page)
    src = source or looks.hook_source(api.store, p["id"], o.doc)
    if not src or src.get("asset") not in o.doc["assets"] or not all(isinstance(src.get(k), int) for k in ("in", "out")) or src["out"] - src["in"] < 12:
        raise AgentError("invalid_args", "a look test needs a beat to show: {asset, in, out} in the asset's own frames, at least half a second",
                         "Propose a plan first (its hook is used), or name a source range.")
    try:
        ts = looks.clean_treatments(treatments, (o.doc.get("brief") or {}).get("caption_preset") or "")
    except ValueError as e:
        raise AgentError("invalid_args", str(e), "list_capabilities names the caption styles.") from None
    spec = {"source": {k: src[k] for k in ("asset", "in", "out")}, "what": src.get("what") or "the named range", "treatments": ts, "estimate_usd": 0.0}
    row = looks.create(api.store, p["id"], r["id"] if r else None, "look_test", spec, api.actor)
    try:
        j = api._submit(rec, p, "look", o.revision, {"look": row["id"], "source": spec["source"], "treatments": ts},
                        f"look test of {p['slug']}: {spec['what']} in {len(ts)} caption treatments ({', '.join(t['name'] for t in ts)}), rendered on this machine, no cost")
    except AgentError:
        looks.finish(api.store, row["id"], None, "failed")
        raise
    looks.set_job(api.store, row["id"], j["job"])
    rec["summary"] = f"look test {row['id']}: {len(ts)} treatments"
    pg = api.page(p["slug"], "plan")
    return {**_view(row), "job": j["job"], "page": pg,
            "next": f"Poll get_job. When it is done the person compares the treatments on {pg['words']} (Plan view) and picks one; get_looks shows the pick."}


@tool("get_looks", "read", "The project's look tests, asset sheets and voice tests: state, what was made, the cost, and the person's pick of each.", {"project": P_PROJECT}, ("project",))
def get_looks(api: Api, rec: dict, project: str) -> dict:
    p = api._project(project, rec)
    return {"project": p["slug"], "looks": [_view(r) for r in looks.listing(api.store, p["id"])], "spend": spend.view(api.store, p["id"]),
            "paid_providers_on": spend.providers_on(api.store, p["id"])}


def _gate(api: Api, rec: dict, p: dict, o, r: dict, prov_name: str, what: str, model: str, est: float, plan: dict, summary: str, kind: str,
          sends: str = "", sealed: dict | None = None) -> tuple[dict, str]:
    """The three gates of a paid look, in the order a person would want them: the provider is on, this exact call is
    approved, and the spend limit has room. Returns (approval, spend reservation)."""
    from . import tools as T

    if api._policy(o.doc) == "local_only":
        raise AgentError("policy_refused", "this project's execution policy is local only: nothing may be sent to a hosted model", "Only a person changes the execution policy.")
    if prov_name not in spend.providers_on(api.store, p["id"]):
        raise AgentError("policy_refused", f"paid generation is off for this project: no person has turned {prov_name} on for it",
                         f"Only a person turns it on (`luigi editor spend {p['slug']} --provider-on {prov_name}`); you cannot, and asking for spend or approval does not. "
                         "A footage-led cut needs none of this: a look test is free.", {"provider": prov_name, "paid_providers_on": spend.providers_on(api.store, p["id"])})
    view = spend.view(api.store, p["id"], r["id"])
    if est > view["limit_usd"] - view["spent_usd"] + 1e-9:   # never ask the person to approve a call the limit would refuse
        raise AgentError("budget_exceeded", f"this project's spend limit (USD {view['limit_usd']:.2f}, USD {view['spent_usd']:.2f} used) cannot cover the estimate "
                         f"of USD {est:.2f}; nothing was asked or sent",
                         "The limit is raised first: call request_spend with the amount and the reason (a person grants it on Luigi's review page; request_spend gives "
                         "its link), or ask the "
                         f"person to set it (`luigi editor spend {p['slug']} --limit`). Then call again; the approval of the exact call comes after.",
                         {"limit_usd": view["limit_usd"], "spent_usd": view["spent_usd"], "estimate_usd": est,
                          "short_by_usd": round(view["spent_usd"] + est - view["limit_usd"], 4)})
    a = T._named_approval(api, rec, p, o.head, set(), kind,
                          f"{summary} Estimated cost USD {est:.2f} ({prov_name}, {model}), from this project's spend limit (USD {view['limit_usd']:.2f}, USD {view['spent_usd']:.2f} used).", plan,
                          expected_usd=est, ceiling_usd=est,       # Luigi's own estimate from the price table, the most it lets the call spend
                          sends={"what": sends or what, "to": f"{prov_name} ({model}), a paid hosted model"},
                          project_limit={"usd": view["limit_usd"], "used": view["spent_usd"]}, sealed=sealed)
    try:
        sid = spend.reserve(api.store, p["id"], r["id"], what, prov_name, model, est, {"kind": kind})
    except spend.Over as e:
        raise AgentError("budget_exceeded", f"{e}.", "Call request_spend with the amount and the reason; a person grants or refuses it on Luigi's review "
                         "page (request_spend gives its link).",
                         {"limit_usd": e.limit, "spent_usd": e.spent, "estimate_usd": e.estimate, "short_by_usd": round(e.spent + e.estimate - e.limit, 4)}) from None
    try:
        T._use_once(api, a)
    except BaseException:
        spend.fail(api.store, sid, "approval already used")
        raise
    return a, sid


def _undo(api: Api, sid: str, row: dict | None, made: list, cost: float, e: BaseException) -> None:
    """A paid look stopped after its spend was reserved: what was made is charged at its reported cost, the rest is
    released, and the look (if it was recorded) is marked failed. Never a reservation left open."""
    why = redact_text(f"{type(e).__name__}: {e}")[:300]
    if cost > 0:
        spend.settle(api.store, sid, cost, {"partial": len(made), "error": why})
    else:
        spend.fail(api.store, sid, why)
    if row is not None:
        looks.finish(api.store, row["id"], {"items": made, "cost_usd": round(cost, 4), "error": why}, "failed")


def _asset_file(api: Api, p: dict, doc: dict, aid: str) -> Path:
    """Where an asset's file is on this machine (as the render finds it)."""
    from ..safety import safe_join

    a = doc["assets"][aid]
    base = api.store.project_dir(p["slug"])
    loc = api.store.asset_location(p["id"], aid)
    f = Path(loc) if loc else (safe_join(base, a["stored"]) if a.get("stored") else Path(a["original"]))
    f = f if f.is_absolute() else base / f
    if not f.is_file():
        raise AgentError("not_found", f"the reference photo {a.get('name', aid)} is not on this machine", "Relink it, or use another reference.")
    return f


def _prov(name: str):
    try:
        return looks.provider(name)
    except ValueError as e:
        raise AgentError("unsupported", str(e), "Use a provider Luigi has prices for.") from None


@tool("make_asset_sheets", "write", "Asset sheets for a generated or presenter film: who and what will be on screen, made before any video is generated. Paid (an image "
      "model). Each sheet is {kind: character | lineup | asset, name, prompt, refs: {product, cast, look, other: [image asset ids]}, suggestion?}. You "
      "write `prompt` yourself, in full; a person's words go in `suggestion` (kept for the record, never sent as the prompt). Luigi sends your prompt as "
      "written and never shows it to the person. References are checked by role: a product in the picture needs its real photo in refs.product (labels "
      "are never generated), a person who already has a character sheet needs their photo in refs.cast, and \"the look\" needs refs.look; Luigi names "
      "the project's photos to attach and never attaches one itself. Runs only when a person has turned the provider on for this project, inside their approval of exactly this call (what will "
      "be made, the reference photos, the estimated cost) and the project's spend limit. A footage-led cut does not need this.",
      {"project": P_PROJECT, "sheets": {"type": "array", "items": {"type": "object"}}, "provider": P_PROVIDER, "run": P_RUN, "run_key": P_KEY, "client_request_id": P_REQ},
      ("project", "sheets"))
def make_asset_sheets(api: Api, rec: dict, project: str, sheets: list, provider: str = "fal", run: str | None = None, run_key: str | None = None) -> dict:
    from . import tools as T

    p, o, pol = T._ctx(api, rec, project)
    r = T._held_run(api, p, run, run_key)
    prov = _prov(provider)
    try:
        b = T._brief(api, p, o, pol)["brief"]
        products = [x for x in [*(b.get("products") or []), b.get("lead_product")] if isinstance(x, str) and x]
        items, est = looks.sheet_plan(sheets, o.doc, prov, written_by=genprompt.written_by(api.actor), products=products,
                                      product_ids=sorted({a for a in brief_mod.product_assets(o.doc, products, pol) if o.doc["assets"][a].get("kind") == "image"}  # photos only
                                                         | set(looks.confirmed_products(api.store, p["id"]))),
                                      cast=looks.cast_names(api.store, p["id"]))
    except ValueError as e:
        raise AgentError("invalid_args", str(e), "See the tool's description and list_capabilities.prompt_rule.") from None
    refs = sorted({a for it in items for a in it["refs"]})
    confirm = sorted({a for it in items for a in it["confirm_product"]})
    check = [f"Product photo: is {looks.ref_words(o.doc, a)} the product? Approving confirms it as this project's product photo." for a in confirm]
    sealed = {"asset_sheets": [{k: it[k] for k in ("kind", "name", "prompt", "suggestion", "written_by", "refs", "roles", "model", "aspect")} for it in items],
              "provider": provider, "estimate_usd": est, "revision": o.revision}
    plan = {"asset_sheets": [{"kind": it["kind"], "name": it["name"], "aspect": it["aspect"], "references": [f"{role} photo: {looks.ref_words(o.doc, a)}" for role, ids in it["roles"].items() for a in ids],
                              "model": it["model"]} for it in items], "provider": provider, "estimate_usd": est, "revision": o.revision,
            **({"confirm": check, "confirm_assets": confirm} if confirm else {})}
    summary = (f"Make {len(items)} asset sheet image(s), 9:16 ({', '.join(it['name'] for it in items)}) with {provider}: the request"
               + (f" and {len(refs)} reference photo(s) of this project" if refs else "") + " leave this Mac." + (" " + " ".join(check) if check else ""))
    a, sid = _gate(api, rec, p, o, r, provider, f"asset sheets ({len(items)})", items[0]["model"], est, plan, summary, "asset_sheet",
                   sends=f"{len(items)} image request(s)" + (f" and {len(refs)} reference photo(s) of this project" if refs else ""), sealed=sealed)
    row, made, cost = None, [], 0.0
    try:
        row = looks.create(api.store, p["id"], r["id"], "asset_sheet", {"sheets": sealed["asset_sheets"], "provider": provider, "estimate_usd": est}, api.actor)
        out_dir = api.store.project_dir(p["slug"]) / "looks" / row["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, it in enumerate(items, 1):
            ref_paths = [_asset_file(api, p, o.doc, a) for a in it["refs"]]
            nbytes = len(it["prompt"].encode()) + sum(f.stat().st_size for f in ref_paths if f.is_file())
            rec["egress"].append(rpolicy.record(api.store, provider, f"asset sheet request{' and reference photo' if ref_paths else ''}: {it['name']}", "frame" if ref_paths else "text",
                                                nbytes, api._policy(o.doc), "asset sheet"))
            dst = out_dir / f"{n:02d}_{it['kind']}.png"
            res = prov.image(it["prompt"], dst, refs=ref_paths or None, aspect=it["aspect"])     # the agent's prompt as written
            cost += float(res.usd)
            made.append({"id": str(n), "name": it["name"], "kind": it["kind"], "file": dst.name, "path": str(dst), "model": res.model, "usd": round(float(res.usd), 4)})
        sheet = looks.compose_sheet(f"Asset sheet: {p['slug']}", [(m["name"], Path(m["path"])) for m in made], out_dir / "sheet.jpg",
                                    "Generated for approval before any video. Products come from real photos, never from text.")
    except BaseException as e:  # noqa: BLE001 (anything after the reservation, a cancel included: what was made is charged, the rest released)
        _undo(api, sid, row, made, cost, e)
        if not isinstance(e, Exception):
            raise
        raise AgentError("unsupported", f"the asset sheets did not finish: {redact_text(e)}" + (f" (USD {cost:.2f} was spent on {len(made)} image(s))" if cost else ""),
                         "Tell the person. Nothing is sent again without a new approval.") from None
    spend.settle(api.store, sid, cost, {"images": len(made)})
    rec["cost_usd"] = round(cost, 4)
    row = looks.finish(api.store, row["id"], {"items": made, "sheet": sheet.name, "cost_usd": round(cost, 4), "estimate_usd": est, "approval": a["id"]})
    rec["summary"] = f"asset sheets {row['id']}: {len(made)} image(s), USD {cost:.2f}"
    pg = api.page(p["slug"], "plan")
    return {**_view(row), "estimate_usd": est, "spend": spend.view(api.store, p["id"], r["id"]), "page": pg,
            "next": f"The person approves or reworks each sheet on {pg['words']} (Plan view). Generate no video before they have."}


@tool("make_voice_test", "write", "A voice test for a film with a narrator or presenter: each candidate voice reads the hook and one more line, with its measured "
      "pitch and pace, for the person to pick. Paid (speech synthesis). Same gates as make_asset_sheets: the provider on for this project, the person's approval "
      "of exactly this call, and the project's spend limit. A creator's own footage does not need this.",
      {"project": P_PROJECT, "voices": {"type": "array", "items": {"type": "string"}}, "lines": {"type": "array", "items": {"type": "string"}}, "provider": P_PROVIDER,
       "run": P_RUN, "run_key": P_KEY, "client_request_id": P_REQ}, ("project", "voices", "lines"))
def make_voice_test(api: Api, rec: dict, project: str, voices: list, lines: list, provider: str = "fal", run: str | None = None, run_key: str | None = None) -> dict:
    from ..media import ffmpeg
    from ..safety import media_arg
    from . import tools as T

    p, o, pol = T._ctx(api, rec, project)
    r = T._held_run(api, p, run, run_key)
    prov = _prov(provider)
    try:
        vp, est = looks.voice_plan(voices, lines, prov)
    except ValueError as e:
        raise AgentError("invalid_args", str(e), "See the tool's description.") from None
    plan = {"voice_test": vp, "provider": provider, "estimate_usd": est, "revision": o.revision}
    summary = f"Have {len(vp['voices'])} voice(s) ({', '.join(vp['voices'])}) read {len(vp['lines'])} line(s), {vp['chars']} characters each, with {provider}: the lines leave this Mac."
    a, sid = _gate(api, rec, p, o, r, provider, f"voice test ({len(vp['voices'])} voices)", vp["model"], est, plan, summary, "voice_test",
                   sends=f"the text of {len(vp['lines'])} line(s) ({vp['chars']} characters), to be read by {len(vp['voices'])} voice(s)")
    text = " ".join(vp["lines"])
    row, made, cost = None, [], 0.0
    try:
        row = looks.create(api.store, p["id"], r["id"], "voice_test", {**vp, "provider": provider, "estimate_usd": est}, api.actor)
        out_dir = api.store.project_dir(p["slug"]) / "looks" / row["id"]
        out_dir.mkdir(parents=True, exist_ok=True)
        for n, v in enumerate(vp["voices"], 1):
            rec["egress"].append(rpolicy.record(api.store, provider, f"voice test lines read by {v}", "text", len(text.encode()), api._policy(o.doc), "voice test"))
            wav = out_dir / f"{n:02d}_voice.wav"
            res = prov.tts(text, wav, voice=v)
            cost += float(res.usd)
            mp4 = wav.with_suffix(".m4a")
            ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(wav), "-c:a", "aac", "-b:a", "160k", media_arg(mp4)])
            made.append({"id": str(n), "name": v, "file": mp4.name, "path": str(mp4), "model": res.model, "usd": round(float(res.usd), 4),
                         **looks.voice_measure(wav, len(text.split()))})
    except BaseException as e:  # noqa: BLE001
        _undo(api, sid, row, made, cost, e)
        if not isinstance(e, Exception):
            raise
        raise AgentError("unsupported", f"the voice test did not finish: {redact_text(e)}" + (f" (USD {cost:.2f} was spent on {len(made)} read(s))" if cost else ""),
                         "Tell the person. Nothing is sent again without a new approval.") from None
    spend.settle(api.store, sid, cost, {"reads": len(made)})
    rec["cost_usd"] = round(cost, 4)
    row = looks.finish(api.store, row["id"], {"items": made, "cost_usd": round(cost, 4), "estimate_usd": est, "approval": a["id"]})
    rec["summary"] = f"voice test {row['id']}: {len(made)} voice(s), USD {cost:.2f}"
    pg = api.page(p["slug"], "plan")
    return {**_view(row), "estimate_usd": est, "spend": spend.view(api.store, p["id"], r["id"]), "page": pg,
            "next": f"The person listens and picks on {pg['words']} (Plan view)."}

// Luigi review: header and job status, banners, versions, the compare screen, the finish screen, shortcuts.
import { loader } from "/static/loader.js";
import { asksBtn, planButton, planOnly } from "/static/plan.js";
import { S, R, h, ic, icT, save, isDark, toggleTheme, tc, clock, mmss, curly, api, toast, fail, media, btn, iconBtn, kbd, badge, popover, closePop, popEl } from "/static/core.js";

const head = () => S.data.project.head;
const viewingOld = () => !!S.tl && S.tl.revision !== head();
const go = (view) => { S.view = view; R.all(); };
const act = async (el, path, body, after) => {
  if (el && el.classList.contains("is-pending")) return null;      // a second press while the first is in flight
  el && el.classList.add("is-pending");
  try { const r = await api(path, body); after && after(r); return r; }
  catch (e) { fail(e); return null; }
  finally { el && el.isConnected && el.classList.remove("is-pending"); }
};
const stop = (s) => { s = curly(String(s).trim()); return /[.!?]$/.test(s) ? s : s + "."; };

// videos made for compare and finish are released when the screen changes, so they stop buffering
let liveVideos = [];
export function releaseVideos() {
  for (const v of liveVideos) { try { v.pause(); v.removeAttribute("src"); v.load(); } catch (e) { /* already gone */ } }
  liveVideos = [];
}
const video = (label, muted) => { const v = h("video", { class: "vid", playsinline: true, preload: "auto", "aria-label": label }); v.muted = !!muted; liveVideos.push(v); return v; };
const fitFrame = (v, wrap) => v.addEventListener("loadedmetadata", () => { if (v.videoWidth) wrap.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`; });

// ---------- header and job status. The status button is one node for the life of the page: it is updated in
// place, so the card it opens stays anchored and keyboard focus on the header survives every job tick.
const badgeEl = h("button", { type: "button", class: "bd bd-btn", "aria-haspopup": "dialog", "aria-expanded": "false", title: "Show what Luigi is doing", data: { fk: "h:job" } });
badgeEl.addEventListener("click", () => popover(badgeEl, jobCard(), { class: "jc", label: "What Luigi is doing", below: document.querySelector(".banners"), above: document.querySelector(".tlbar"), dock: innerWidth >= 760 ? 12 : null }));
const badgeLdr = loader(12);       // one node, reused on every poll
export function paintBadge() {
  const j = S.data.job, tl = S.data.timeline, waiting = !!S.data.proposal;
  let cls = "", kids = waiting ? ["Rendered"] : [h("span", { class: "dot ok" }), "Up to date"], label = waiting ? "rendered, a change is waiting" : "up to date";
  if (j && j.state === "waiting_for_resources") { cls = "bd-warn"; kids = [ic("hourglass-medium"), "Paused"]; label = "paused, waiting"; }
  else if (j && j.state === "waiting_for_input") { kids = [ic("chat-circle-text"), "Needs your answer"]; label = "needs your answer"; }
  else if (j && j.live) { kids = [badgeLdr, `${j.proposal ? "Preview" : "Rendering"} · step ${Math.min(j.total, j.done + 1)} of ${j.total}`]; label = "working"; }
  else if (j && (j.state === "failed" || j.state === "outcome_unknown")) { cls = "bd-danger"; kids = [ic("x-circle"), "Render failed"]; label = "the render failed"; }
  else if (!tl.video) { cls = ""; kids = [j && j.state === "cancelled" ? "Stopped" : "Not rendered"]; label = "not rendered"; }
  const quiet = label === "up to date" || label.startsWith("rendered");     // nothing to tell: the banner and the buttons already say it
  badgeEl.hidden = (quiet || (viewingOld() && !(j && j.live))) && badgeEl.getAttribute("aria-expanded") !== "true";   // never pull the trigger from under its own open card
  badgeEl.className = "bd bd-btn " + cls;
  badgeEl.replaceChildren(...kids);
  badgeEl.setAttribute("aria-label", `Status: ${label}. Show details`);
}
function jobCard() {
  const j = S.data.job;
  const wrap = h("div", { class: "jc-in" });
  if (!j) {
    wrap.append(h("h4", { text: "Nothing has been rendered yet" }), h("p", { class: "help", text: "Render the current version to watch it, check it and hand it over." }));
    return wrap;
  }
  const thing = j.proposal ? "Preview" : "Render";
  const titles = { completed: `${thing} ready`, failed: `${thing} failed`, outcome_unknown: `${thing} stopped`, cancelled: `${thing} stopped`, waiting_for_resources: `${thing} paused`, waiting_for_input: "Needs your answer" };
  const live = j.proposal ? "Making the preview" : `Rendering version ${j.version}`;
  const frac = j.total ? Math.min(1, (j.done + (j.live ? 0.5 : 0)) / j.total) : 0;
  wrap.append(h("div", { class: "row top" }, h("h4", { class: "grow", text: titles[j.state] || live }), h("span", { class: "cnt", text: j.state === "completed" ? "Done" : `Step ${Math.min(j.total, j.done + 1)} of ${j.total}` }), iconBtn("x", "Close", closePop, { data: { fk: "j:close" } })),
    h("div", { class: "pbar", role: "progressbar", "aria-label": "Progress", "aria-valuemin": "0", "aria-valuemax": String(j.total), "aria-valuenow": String(j.done) }, h("i", { style: { transform: `scaleX(${frac})` } })));
  for (const d of j.decisions) {
    wrap.append(h("div", { class: "qcard" }, h("b", { text: d.question }),
      d.options.map((o, i) => {
        const val = typeof o === "string" ? o : o.id || o.value || o.label;
        const text = typeof o === "string" ? o : o.label || o.id;
        const on = d.default === val;
        return h("button", { type: "button", class: "qopt" + (on ? " on" : ""), data: { fk: "q:" + i }, on: { click: (e) => act(e.currentTarget, "/api/job/answer", { job: j.id, decision: d.id, choice: val }, (r) => { closePop(); R.setData(r.state); }) } },
          kbd(String.fromCharCode(65 + i)), text, h("span", { class: "sp" }), on ? [h("span", { class: "help", text: "In use for now" }), ic("check")] : null);
      }),
      h("span", { class: "help", text: d.blocking ? "Luigi waits for your answer." : "The render carries on with the marked choice until you pick." })));
  }
  const running = j.stages.findIndex((s) => s.status !== "done");
  const fold = (j.state === "waiting_for_input" || j.state === "failed" || j.state === "outcome_unknown") && running > 1;   // a question or an error matters more than the steps already done
  if (fold) wrap.append(h("p", { class: "stepsum" }, h("span", { class: "c-ok" }, ic("check-circle")), `${running} of ${j.stages.length} steps done`));
  wrap.append(h("ol", { class: "steps" }, j.stages.map((s, i) => {
    if (fold && i < running) return null;
    const now = j.live && i === running, bad = !j.live && j.state !== "completed" && i === running;
    const mark = s.status === "done" ? h("span", { class: "c-ok" }, ic("check-circle"))
      : now ? (j.state === "waiting_for_resources" ? h("span", { class: "c-warn" }, ic("hourglass-medium")) : loader(16))
      : bad ? h("span", { class: "c-danger" }, ic("x-circle")) : h("span", { class: "todo" });
    return h("li", { class: s.status === "done" ? "done" : now || bad ? "now" : "" }, mark, now || bad ? h("b", { text: s.name }) : s.name, h("span"));
  })));
  const est = j.estimate_s ? `about ${mmss(j.estimate_s[0])} to ${mmss(j.estimate_s[1])} left` : j.state === "waiting_for_resources" ? "no estimate while paused" : "no estimate yet on this Mac";
  const kv = h("dl", { class: "kv" });
  const row = (k, v) => kv.append(h("dt", { text: k }), h("dd", { text: v }));
  if (j.error) row("What happened", stop(j.error));
  if (j.blocker && j.blocker.clears) row("It continues when", stop(j.blocker.clears));       // the banner already says what it waits for
  row("Time", j.live ? `${mmss(j.elapsed_s)} so far, ${est}` : `Took ${mmss(j.elapsed_s)}`);
  const local = !j.usd && j.budget_usd == null && /^Nothing left/.test(j.left_device);
  if (!local) {
    row("Cost", `USD ${j.usd.toFixed(2)}` + (j.budget_usd != null ? ` of USD ${Number(j.budget_usd).toFixed(2)}` : ""));
    row("Left this Mac", j.left_device.replace(/^Nothing left this device\.$/, "Nothing").replace(/^Left this device: /, ""));
  }
  if (j.state === "failed" || j.state === "cancelled") row(j.proposal ? "The change" : "Your project", j.proposal ? "Still waiting. Accept or reject it." : "Unchanged");
  wrap.append(kv);
  if (local) wrap.append(h("p", { class: "help", text: "Runs on this Mac. Nothing is uploaded and nothing is charged." }));
  for (const f of j.fallbacks) wrap.append(h("p", { class: "help", text: f }));
  const acts = h("div", { class: "row" });
  if (j.live) acts.append(h("button", { type: "button", class: "b b-g", data: { fk: "j:stop" }, on: { click: (e) => act(e.currentTarget, "/api/job/cancel", { job: j.id }, (r) => { closePop(); R.setData(r.state); toast("Render stopped", { icon: "stop" }); }) } }, ic("stop"), "Stop"), h("span", { class: "sp" }), h("span", { class: "help", text: "Stopping keeps what is done." }));
  else if (j.state === "failed" || j.state === "cancelled" || j.state === "outcome_unknown") acts.append(h("button", { type: "button", class: "b b-g", data: { fk: "j:again" }, on: { click: (e) => act(e.currentTarget, "/api/render", { rev: j.revision }, (r) => { closePop(); R.setData(r.state); }) } }, ic("arrow-clockwise"), "Render again"));
  if (acts.childNodes.length) wrap.append(acts);
  return wrap;
}
export function jobCardRefresh(quiet) {
  const el = popEl();
  if (!el || !el.classList.contains("jc")) return;
  const a = document.activeElement, key = a && el.contains(a) && a.dataset ? a.dataset.fk : null;
  if (quiet && key) return;                               // nothing new happened: leave a focused control alone
  el.replaceChildren(jobCard());
  if (key) { const again = el.querySelector(`[data-fk="${key}"]`); again && again.focus({ preventScroll: true }); }
}
const shown = (name) => (/\s/.test(name || "") ? name : String(name || "").replace(/_+/g, " "));     // a slug-like name reads as words
export function renderHeader(header) {
  const p = S.data.project, tl = S.tl;
  const old = viewingOld();
  paintBadge();
  const vbtn = h("button", { type: "button", class: "b b-g vbtn", "aria-pressed": String(S.versions), title: "Versions (V)", data: { fk: "h:ver" }, on: { click: () => { S.versions = !S.versions; if (S.view !== "review") S.view = "review"; R.all(); } } },
    icT("clock-counter-clockwise", S.versions), h("span", { class: "vfull", text: `Version ${old ? tl.version : p.version}` }), h("span", { class: "vshort", text: `v${old ? tl.version : p.version}` }), old ? badge("", "Viewing") : null);
  const nPend = old ? 0 : S.pending.length;
  // one render for everything changed since the last preview
  const upd = nPend ? h("button", { type: "button", class: "b b-p" + (R.updating && R.updating() ? " is-pending" : ""), title: "Make one new version from your changes and render it once", data: { fk: "h:upd" }, on: { click: () => R.updatePreview() } }, ic("arrow-clockwise"), "Update preview", h("span", { class: "cntb", text: String(nPend) })) : null;
  const why = nPend ? "Update the preview first" : S.data.proposal ? "Answer the waiting change first" : old ? `Go back to version ${p.version} first` : !S.data.timeline.video ? "Render this version first" : "";
  const failed = !why && (S.data.timeline.checks || []).some((c) => c.status === "fail");        // the panel says which, in plain words
  const finish = h("button", { type: "button", class: "b " + (why || failed ? "b-g is-held" : "b-ok"), "aria-disabled": String(!!why), "aria-haspopup": "dialog", title: why || (failed ? "A check failed: open to see what" : "The video file and the Premiere package"), data: { fk: "h:finish" } }, why || failed ? null : ic("check"), "Finish");
  finish.addEventListener("click", () => { if (why) toast(why + ".", { icon: "info" }); else openFinish(finish); });
  // one button: the icon is where a click takes you (the moon while it is light, the sun while it is dark)
  const dark = isDark();
  const theme = iconBtn(dark ? "sun" : "moon", dark ? "Switch to the light theme" : "Switch to the dark theme", () => toggleTheme(() => renderHeader(header)), { "aria-pressed": String(dark), "aria-label": "Dark theme", data: { fk: "h:theme" } });
  const close = (label) => h("button", { type: "button", class: "b b-g", data: { fk: "h:close" }, on: { click: () => { S.cmp = null; S.cmpData = null; go("review"); } } }, ic("x"), label, kbd("Esc"));
  header.replaceChildren(...[
    h("span", { class: "wm", text: "Luigi" }), h("span", { class: "sep" }),
    h("div", { class: "crumb" }, h("b", { text: shown(p.name), title: p.name })),
    h("span", { class: "meta", text: tl.duration > 0 || S.view === "compare" ? `${p.aspects.join(" + ")} · ${tc(S.view === "compare" && S.data.proposal && !S.cmp ? S.data.proposal.base.duration : tl.duration)} · ${Math.round(tl.fps)} fps` : p.aspects.join(" + ") }),     // no length or rate before a cut exists
    h("span", { class: "sp" }),
    S.view === "review" ? [badgeEl, planButton(() => go("plan")), vbtn, theme, h("span", { class: "sep" }), upd, finish]
      : S.view === "plan" ? (planOnly() ? [asksBtn(), theme] : [asksBtn(), theme, h("span", { class: "sep" }), close("Close")])
        : [h("span", { class: "where", text: "Comparing two versions" }), badgeEl, theme, h("span", { class: "sep" }), close("Close")]].flat().filter(Boolean));
}

// ---------- finish: no screen of its own. The button opens what you came for: the video file and the Premiere package.
const mb = (n) => (n >= 1e9 ? (n / 1e9).toFixed(1) + " GB" : Math.max(1, Math.round(n / 1e6)) + " MB");
function openFinish(trigger) {
  const body = h("div", { class: "fin-in" }, h("div", { class: "row" }, loader(20), h("span", { class: "help", text: "Reading the hand-off package" })));
  popover(trigger, body, { class: "finpop", label: "Finish", dock: innerWidth >= 760 ? 12 : null });
  api("/api/handoff").then((f) => {
    if (!body.isConnected) return;
    const blockers = f.checks.review.filter((c) => c.status === "fail");
    const reveal = (what) => (e) => act(e.currentTarget, "/api/reveal", { what });
    const prem = h("button", { type: "button", class: "b b-p b-lg wide" + (f.premiere ? "" : " is-off"), "aria-disabled": String(!f.premiere), title: f.premiere ? "Make a new Premiere project from the package" : "Premiere and the Luigi bridge are not running", data: { fk: "f:prem" } }, ic("arrow-square-out"), "Open in Premiere");
    prem.addEventListener("click", async () => {
      if (!f.premiere) { toast("Premiere is not running. Use Show in Finder", { icon: "info" }); return; }
      const r = await act(prem, "/api/premiere", {});
      if (r) toast("Opened in Premiere", { ok: true });
    });
    const row = (icon, title, sub, action) => h("div", { class: "rowi" }, h("span", { class: "ri" }, ic(icon)), h("div", {}, h("b", { text: title }), h("small", { text: sub })), action);
    body.replaceChildren(...[
      h("div", { class: "row top" }, h("h4", { class: "grow", text: blockers.length ? "Not ready yet" : `Version ${S.data.project.version} is ready` }), iconBtn("x", "Close", closePop, { data: { fk: "f:close" } })),
      blockers.length ? h("div", { class: "blockers" }, blockers.map((c) => h("p", {}, ic("warning-circle"), h("span", { text: stop(c.detail || c.requirement.replace(/^deliver: /, "").replace(/^./, (x) => x.toUpperCase())) + " Render again; if it happens again, fix it in Premiere." })))) : null,
      row("monitor-play", "Video file", `${f.video.width ? `${f.video.width} × ${f.video.height} · ` : ""}H.264 with sound · ${mb(f.video.bytes)}`, h("button", { type: "button", class: "b b-g", data: { fk: "f:rv" }, on: { click: reveal("video") } }, ic("folder-open"), "Show in Finder")),
      row("package", "Premiere package", `${f.package.files} files: camera originals, voice per clip, captions`, h("button", { type: "button", class: "b b-g", data: { fk: "f:rp" }, on: { click: reveal("package") } }, ic("folder-open"), "Show in Finder")),
      prem,
      f.premiere ? h("span", { class: "help", text: "Premiere may ask questions as it opens; answer them there." }) : h("span", { class: "help", text: "Premiere and the Luigi bridge are not running. Show the package in Finder and follow IMPORT.md inside it." })].filter(Boolean));
  }).catch((e) => { if (body.isConnected) body.replaceChildren(h("div", { class: "row top" }, h("h4", { class: "grow", text: "Nothing to hand over yet" }), iconBtn("x", "Close", closePop)), h("p", { class: "help", text: e.message || "Render this version first." })); });
}

// ---------- banners: one at a time, the most urgent first; redrawn only when what they say changes
const dismissed = new Set();
let bannerKey = null;
const waiting = (p) => () => h("div", { class: "banner wait", role: "status" }, ic("hourglass-medium"),
      h("span", { class: "msg" }, h("b", { text: "Waiting for your answer. " }), h("span", { class: "ba" }, beforeAfter(p.summary)), p.new.video ? null : h("span", { class: "help", text: "The preview is still rendering." })),
      h("span", { class: "acts" },
        h("button", { type: "button", class: "b b-p", data: { fk: "b:cmp" }, on: { click: () => go("compare") } }, ic("columns"), "Compare", kbd("C")),
        h("button", { type: "button", class: "b b-g", data: { fk: "b:acc" }, on: { click: (e) => decide(e.currentTarget, p, true) } }, ic("check"), "Accept"),
        h("button", { type: "button", class: "b b-g", data: { fk: "b:rej" }, on: { click: (e) => decide(e.currentTarget, p, false) } }, "Reject")));
export function renderBanners(host) {
  const j = S.data && S.data.job, p = S.data && S.data.proposal;
  let key = "", el = null;
  if (S.dead) {
    key = "dead";
    el = () => h("div", { class: "banner err", role: "alert" }, ic("warning-circle"), h("span", {}, h("b", { text: "Luigi review has stopped answering. " }), "Start Luigi review again, then open the new link."), h("span", { class: "sp" }), btn("b-g", "Reload", () => location.reload(), { data: { fk: "b:reload" } }));
  } else if (j && (j.state === "failed" || j.state === "outcome_unknown") && !dismissed.has(j.id)) {
    key = `fail:${j.id}`;
    el = () => h("div", { class: "banner err", role: "alert" }, ic("warning-circle"),
      h("span", {}, h("b", { text: "The render did not finish. " }), stop(j.error || "It stopped part way") + " Fix that, then render again." + (j.proposal ? " The proposed change is still waiting." : " Your project is unchanged.")),
      h("span", { class: "sp" }),
      h("button", { type: "button", class: "b b-g", data: { fk: "b:again" }, on: { click: (e) => act(e.currentTarget, "/api/render", { rev: j.revision }, (r) => R.setData(r.state)) } }, ic("arrow-clockwise"), "Render again"),
      iconBtn("x", "Hide this message", () => { dismissed.add(j.id); bannerKey = null; renderBanners(host); }, { data: { fk: "b:hide" } }));
  } else if (j && j.state === "waiting_for_input" && j.decisions.length) {
    key = `ask:${j.id}:${j.decisions[0].id}`;
    el = () => h("div", { class: "banner note", role: "status" }, ic("chat-circle-text"), h("span", {}, h("b", { text: "Luigi needs an answer. " }), j.decisions[0].question), h("span", { class: "sp" }), btn("b-p", "Answer", () => badgeEl.click(), { data: { fk: "b:answer" } }));
  } else if (j && j.state === "waiting_for_resources" && j.blocker) {
    key = `wait:${j.id}:${j.blocker.message}`;
    el = () => h("div", { class: "banner", role: "status" }, ic("hourglass-medium"), h("span", {}, h("b", { text: "Paused. " }), stop(j.blocker.message) + " Luigi carries on by itself when that clears."), h("span", { class: "sp" }),
      h("button", { type: "button", class: "b b-g", data: { fk: "b:stop" }, on: { click: (e) => act(e.currentTarget, "/api/job/cancel", { job: j.id }, (r) => R.setData(r.state)) } }, ic("stop"), "Stop"));
  } else if (S.data && viewingOld() && S.view === "review") {
    key = `old:${S.tl.revision}`;
    el = () => h("div", { class: "banner note", role: "status" }, ic("clock-counter-clockwise"), h("span", {}, h("b", { text: `You are looking at version ${S.tl.version}. ` }), "Notes and fixes are made on the current version."), h("span", { class: "sp" }), btn("b-p", `Back to version ${S.data.project.version}`, () => R.viewVersion(null), { data: { fk: "b:back" } }));
  } else if (p && S.view === "review") {
    key = `prop:${p.id}:${p.new.video ? 1 : 0}`;
    el = waiting(p);
  }
  if (!key && S.data && S.data.asks && S.view === "review" && S.tab !== "agents") {
    key = `asks:${S.data.asks}`;
    el = () => h("div", { class: "banner wait", role: "status" }, ic("hourglass-medium"),
      h("span", { class: "msg" }, h("b", { text: "An agent is waiting for your answer. " }), `${S.data.asks} request${S.data.asks === 1 ? "" : "s"} to change this project.`),
      h("span", { class: "acts" }, h("button", { type: "button", class: "b b-p", data: { fk: "b:asks" }, on: { click: () => { S.tab = "agents"; S.versions = false; R.all(); } } }, "See what it asks")));
  }
  if (S.view === "plan" && key !== "dead") { key = ""; el = null; }      // the plan is a decision screen: only a dead server is said over it
  const jobBanner = key.startsWith("fail:") || key.startsWith("ask:") || key.startsWith("wait:");
  const els = el ? [el] : [];
  if (jobBanner && p && S.view === "review") { key += `+prop:${p.id}:${p.new.video ? 1 : 0}`; els.push(waiting(p)); }   // a job's news never hides the decision that is still open
  if (key === bannerKey && host.childNodes.length === els.length) return;
  bannerKey = key;
  host.replaceChildren(...els.map((f) => f()));
  document.documentElement.style.setProperty("--banner-h", host.offsetHeight + "px");
}

// ---------- versions
export function versionsPane() {
  const rows = [], rejected = [];
  for (const v of S.data.versions) {
    const acts = [];
    if (v.kind === "proposed") acts.push(btn("b-g", "Compare", () => go("compare"), { data: { fk: "v:cmp" } }));
    else if (v.kind !== "rejected") {
      if (v.current && !v.can_undo) { /* the current version: nothing to view */ }
      else if (v.can_undo && v.current) acts.push(h("button", { type: "button", class: "b b-g", title: `Undo "${v.summary}"`, data: { fk: "v:undo" }, on: { click: (e) => act(e.currentTarget, "/api/undo", { batch: v.batch }, (r) => { S.viewRev = null; R.setData(r.state); toast("Undone" + (r.result.reopened ? ". Its note is open again" : ""), { icon: "arrow-counter-clockwise" }); }) } }, ic("arrow-counter-clockwise"), "Undo"));
      else if (v.rev !== S.tl.revision) acts.push(btn("b-g", "View", () => R.viewVersion(v.rev), { data: { fk: "v:view:" + v.rev } }));
      if (!v.current && v.rev !== head()) acts.push(iconBtn("columns", `Compare version ${v.label} with the current one`, () => R.compareWith(v.rev), { data: { fk: "v:cmp:" + v.rev } }));
    }
    const title = v.kind === "proposed" ? "Proposed change" : v.kind === "rejected" ? "Rejected change" : `Version ${v.label}`;
    const row = h("div", { class: "ver" + (v.rev === S.tl.revision && v.kind !== "rejected" ? " cur" : "") + (v.kind === "rejected" ? " rej" : "") },
      h("div", { class: "vtxt" }, h("div", { class: "vhd" }, h("b", { text: title }), v.current && v.kind !== "proposed" ? badge("", "Current") : null, v.undone ? badge("", "Undone") : null, v.rev === S.tl.revision && !v.current && v.kind === "version" ? badge("", "Viewing") : null),
        h("span", { class: "vsum", text: stop(v.summary) + (v.same_as ? ` Same as version ${v.same_as}.` : "") }), h("span", { class: "by", text: `${v.who} · ${clock(v.created)}` }),
        v.diff.length > 1 ? h("details", { open: S.open.has("v:" + v.batch), on: { toggle: (e) => S.open[e.currentTarget.open ? "add" : "delete"]("v:" + v.batch) } }, h("summary", { text: `${v.diff.length + v.more} edits` }), h("ul", {}, v.diff.map((d) => h("li", { text: curly(d) })), v.more ? h("li", { text: `and ${v.more} more` }) : null)) : null),
      h("div", { class: "vact" }, acts));
    (v.kind === "rejected" ? rejected : rows).push(row);
  }
  rows.push(h("div", { class: "ver" }, h("div", { class: "vtxt" }, h("div", { class: "vhd" }, h("b", { text: "Version 1" })), h("span", { class: "vsum", text: "Project created." })), h("div", { class: "vact" })));
  if (rejected.length) rows.push(h("details", { class: "rejlist", open: S.open.has("rej"), on: { toggle: (e) => S.open[e.currentTarget.open ? "add" : "delete"]("rej") } }, h("summary", { text: `${rejected.length} rejected change${rejected.length === 1 ? "" : "s"}` }), rejected));
  setTimeout(() => { const cur = document.querySelector(".ver.cur"); cur && cur.scrollIntoView({ block: "nearest" }); }, 0);
  return [h("div", { class: "ph" }, h("b", { text: "Versions" }), h("span", { class: "sp" }), iconBtn("x", "Close versions (Esc)", () => { S.versions = false; R.right(); R.header(); }, { data: { fk: "v:close" } })), h("div", { class: "scroll", data: { sk: "vers" } }, rows)];
}

// ---------- compare
const KEPT_WORDS = { video: ["video clip", "video clips"], captions: ["caption", "captions"], broll: ["b-roll clip", "b-roll clips"], voice: ["voice clip", "voice clips"], text: ["title", "titles"], music: ["music track", "music tracks"], sfx: ["sound effect", "sound effects"], graphics: ["graphic", "graphics"] };
const keptWord = (id) => KEPT_WORDS[id] || (id.startsWith("v:") ? [`${id.slice(2)} clip`, `${id.slice(2)} clips`] : id.startsWith("a:") ? [`${id.slice(2)} clip`, `${id.slice(2)} clips`] : [id, id]);
let stripWatch = null, deciding = false;
function decide(el, p, yes) {
  if (deciding) return;
  deciding = true;
  const done = yes ? (r) => {
    S.view = "review"; S.sel = null; R.setData(r.state);
    toast(`Saved as version ${r.result.version || S.data.project.version}` + (r.result.render === "failed" ? ". Render it under the video" : ""), { ok: true, action: "Undo", key: "Z", onAction: () => api("/api/undo", { batch: p.batch }).then((u) => { R.setData(u.state); toast("Undone" + (u.result.reopened ? ". Its note is open again" : ""), { icon: "arrow-counter-clockwise" }); }).catch(fail) });
  } : (r) => {
    S.view = "review"; R.setData(r.state);
    if (r.result.kept) toast(r.result.message, { icon: "info" });
    else toast("Change rejected", { icon: "x" });
  };
  Promise.resolve(act(el, yes ? "/api/accept" : "/api/reject", { id: p.id }, done)).finally(() => { deciding = false; });
}
// A caption change as before and after: the old words struck through, the new ones beside them.
function beforeAfter(summary) {
  const m = /^Caption(?: style)?: "(.*)" to "(.*)"\.?$/.exec(summary);
  return m ? [h("span", { class: "vh", text: "The caption " }), h("s", { text: m[1] }), h("span", { class: "vh", text: " changes to " }), " ", h("b", { class: "new", text: m[2] })] : [curly(summary)];
}
function changes(p) {
  // which clips differ between the two versions, per track: [{track, now:[clip], next:[clip], bands:[[a,b]]}]
  const out = [];
  const order = [...p.new.tracks, ...p.base.tracks.filter((t) => !p.new.tracks.some((x) => x.id === t.id))];       // a row may exist on one side only
  for (const row of order) {
    const tb = p.base.tracks.find((t) => t.id === row.id) || { ...row, clips: [] }, tn = p.new.tracks.find((t) => t.id === row.id) || { ...row, clips: [] };
    const a = new Map(tb.clips.map((c) => [c.id, c])), b = new Map(tn.clips.map((c) => [c.id, c]));
    const ids = new Set(), bands = [];
    for (const [id, n] of b) {
      const o = a.get(id);
      if (!o) { ids.add(id); bands.push([n.a, n.b]); }
      else if ((o.text || "") !== (n.text || "") || (o.asset || "") !== (n.asset || "") || (o.frame || 0) !== (n.frame || 0) || Math.abs((o.gain_db || 0) - (n.gain_db || 0)) > 0.01) { ids.add(id); bands.push([n.a, n.b]); }
      else if (Math.abs((o.b - o.a) - (n.b - n.a)) > 1e-3) { ids.add(id); bands.push([Math.min(o.b, n.b) - 0.4, Math.max(o.b, n.b)]); }
    }
    for (const [id, o] of a) if (!b.has(id)) { ids.add(id); bands.push([o.a, o.b]); }
    if (ids.size) out.push({ id: tb.id, name: tb.name, icon: tb.icon, now: tb.clips, next: tn.clips, ids, bands });
  }
  return out;
}
// Which two versions are side by side: by default the waiting change against the version it sits on; either side can
// be switched to any other version from the menu above its picture.
function comparePair() {
  const pr = S.data.proposal;
  return S.cmp || (pr ? { a: pr.base_rev, b: pr.new_rev } : null);
}
function setPair(a, b) {
  const pr = S.data.proposal;
  S.cmp = pr && a === pr.base_rev && b === pr.new_rev ? null : { a, b };
  S.cmpData = null;
  S.view = "compare"; R.all();
}
R.compareWith = (rev) => setPair(rev, head());
export function renderCompare(main) {
  const free = !!S.cmp;
  if (free && !(S.cmpData && S.cmpData.a_rev === S.cmp.a && S.cmpData.b_rev === S.cmp.b && S.cmpData.sig === S.data.sig)) {      // asked again whenever the project has moved
    const want = S.cmp;
    main.replaceChildren(h("div", { class: "empty fill" }, loader(40), h("span", { text: "Reading the two versions" })));
    R.viewKey = (e) => { if (e.key === "Escape") { S.cmp = null; go("review"); } };
    api(`/api/compare?a=${want.a}&b=${want.b}`).then((d) => { if (S.cmp === want) { S.cmpData = { ...d, sig: S.data.sig }; if (S.view === "compare") renderCompare(main); } }).catch((e) => { if (S.cmp !== want) return; fail(e); S.cmp = null; go("review"); });
    return;
  }
  const d0 = S.cmpData;
  const p = free ? { ...d0, base_rev: d0.a_rev, new_rev: d0.b_rev, base_version: d0.a_version, next_version: d0.b_version, notes: [], free: true } : S.data.proposal;
  const pair = comparePair();
  const optName = (x) => (x.kind === "proposed" ? "The waiting change" : `Version ${x.label}`);
  const opts = [...S.data.versions.filter((x) => x.kind !== "rejected").map((x) => ({ rev: x.rev, name: optName(x) })), { rev: 1, name: "Version 1" }];
  // a side that is not a row of the list (the state a rejected change left behind reads as the version before it)
  if (!opts.some((o) => o.rev === pair.a)) opts.unshift({ rev: pair.a, name: `Version ${p.base_version}` });
  if (!opts.some((o) => o.rev === pair.b)) opts.unshift({ rev: pair.b, name: `Version ${p.next_version}` });
  const picker = (side) => {
    const sel = h("select", { class: "vsel", "aria-label": side === "a" ? "Version on the left" : "Version on the right", data: { fk: "c:sel" + side } },
      opts.map((o) => h("option", { value: String(o.rev), text: o.name, selected: o.rev === pair[side] })));
    sel.addEventListener("change", () => setPair(side === "a" ? +sel.value : pair.a, side === "b" ? +sel.value : pair.b));
    return h("span", { class: "selw" }, sel, ic("caret-down"));
  };
  const dur = Math.max(p.base.duration, p.new.duration);
  const ch = changes(p);
  const bands = ch.flatMap((c) => c.bands).sort((x, y) => x[0] - y[0]).map((b) => [Math.max(0, b[0]), Math.min(dur, b[1])]);
  const va = video(`Version ${p.base_version}, the current one`, true);
  const vb = video("The proposed version", false);
  const tcEl = h("span", { text: tc(0) });
  const playB = h("button", { type: "button", class: "playb", "aria-label": "Play both", title: "Play both (Space)", data: { fk: "c:play" } }, ic("play"));
  const head2 = h("div", { class: "playhead" });
  const land = (b) => Math.min(dur - 0.05, b[0] + 0.15);      // just inside a change, so the difference is on screen
  let t = bands.length ? land(bands[0]) : 0;
  const lead = p.new.video ? vb : va;
  const strip = h("div", { class: "tlg cmp-tl" });
  const frames = h("div", { class: "cmpframes loading" });
  let stripW = 0;
  const CHD = () => (innerWidth < 760 ? 44 : 168);
  const place = () => { tcEl.textContent = tc(t); head2.style.transform = `translateX(${CHD() + (t / dur) * stripW}px)`; };
  // both players are driven from one clock; a seek is shown only once both have landed on the frame
  const seekOne = (v, x) => new Promise((res) => {
    if (!v.src || v.readyState < 1) { res(); return; }
    const done = () => { v.removeEventListener("seeked", done); res(); };
    v.addEventListener("seeked", done);
    try { v.currentTime = Math.min(x, Math.max(0, (v.duration || dur) - 0.03)); } catch (e) { done(); }
    setTimeout(done, 1500);
  });
  const seek = async (x) => { t = Math.max(0, Math.min(dur - 0.02, x)); place(); await Promise.all([seekOne(va, t), seekOne(vb, t)]); frames.classList.remove("loading"); };
  let raf = 0;
  const loop = () => { t = lead.currentTime; if (p.base.video && p.new.video && Math.abs(va.currentTime - vb.currentTime) > 1 / 30 && va.readyState > 1) { try { va.currentTime = vb.currentTime; } catch (e) { /* ignore */ } } place(); raf = lead.paused ? 0 : requestAnimationFrame(loop); };
  const toggle = () => { if (lead.paused) { va.play().catch(() => {}); vb.play().catch(() => {}); } else { va.pause(); vb.pause(); } };
  lead.addEventListener("play", () => { playB.replaceChildren(ic("pause")); playB.setAttribute("aria-label", "Pause both"); if (!raf) raf = requestAnimationFrame(loop); });
  lead.addEventListener("pause", () => { playB.replaceChildren(ic("play")); playB.setAttribute("aria-label", "Play both"); va.pause(); vb.pause(); });
  let ready = 0;
  const need = (p.base.video ? 1 : 0) + (p.new.video ? 1 : 0);
  for (const v of [va, vb]) {
    v.addEventListener("loadedmetadata", () => { ready++; if (ready >= need) seek(t); });
    v.addEventListener("error", () => { if (!v.getAttribute("src")) return; frames.classList.remove("loading"); toast("A video could not play. Render it again", { bad: true }); });   // never a skeleton that stays forever
  }
  if (!need) frames.classList.remove("loading");
  playB.addEventListener("click", toggle);
  const jump = (dir) => { const starts = bands.map(land); const n = dir > 0 ? starts.find((s) => s > t + 0.1) : [...starts].reverse().find((s) => s < t - 0.3); if (n != null) seek(n); };

  const job = S.data.job;
  const renderBtn = (rev) => h("button", { type: "button", class: "b b-g", data: { fk: "c:render" + rev }, on: { click: (e) => act(e.currentTarget, "/api/render", { rev }, (r) => R.setData(r.state)) } }, ic("arrow-clockwise"), "Render it");
  const missing = (side) => {
    if (side === "base" || free) return h("div", { class: "empty" }, ic("monitor-play"), h("b", { text: "This version was never rendered" }), h("span", { text: "Render it to compare the two side by side." }), job && job.live ? null : renderBtn(side === "base" ? p.base_rev : p.new_rev));
    if (job && job.live && job.proposal) return h("div", { class: "empty" }, loader(40), h("b", { text: "Rendering the preview" }), h("span", { text: `Step ${Math.min(job.total, job.done + 1)} of ${job.total}. It appears here when it is ready. You can accept on the description alone.` }));
    if (job && job.proposal && (job.state === "failed" || job.state === "outcome_unknown")) return h("div", { class: "empty" }, ic("warning-circle"), h("b", { text: "The preview did not finish" }), h("span", { text: stop(job.error || "It stopped part way") }), renderBtn(p.new_rev));
    return h("div", { class: "empty" }, ic("monitor-play"), h("b", { text: "No preview yet" }), h("span", { text: "Render it to see the change." }), job && job.live ? null : renderBtn(p.new_rev));
  };
  const frame = (v, tag, has, side) => {
    const wrap = h("div", { class: "frwrap" + (has ? "" : " novid") }, has ? [v, h("span", { class: "skel cover" })] : missing(side));
    if (has) fitFrame(v, wrap);
    return h("div", { class: "cmpcol" }, h("div", { class: "cmphd" }, picker(side === "base" ? "a" : "b"), tag ? h("span", { class: "cnt", text: tag }) : null), wrap);
  };
  if (p.base.video) va.src = media(p.base.video.url);
  if (p.new.video) vb.src = media(p.new.video.url);
  frames.append(frame(va, free ? "" : "now", !!p.base.video, "base"), frame(vb, free ? "" : `would be version ${p.next_version}`, !!p.new.video, "new"));
  const stage = h("div", { class: "stage cmpstage" }, frames,
    h("div", { class: "under center" }, iconBtn("skip-back", "Previous change", () => jump(-1), { data: { fk: "c:prev" } }), playB, iconBtn("skip-forward", "Next change", () => jump(1), { data: { fk: "c:next" } }), h("span", { class: "tc" }, tcEl, h("span", { text: ` / ${tc(dur)}` })), h("span", { class: "sep" }), h("span", { class: "help", text: free ? "Both play in step. You hear the one on the right." : "Both play in step. You hear the proposed version." })));

  const kept = Object.entries(p.kept).filter(([, n]) => n > 0).map(([k, n]) => { const w = keptWord(k); return `${n} ${w[n === 1 ? 0 : 1]}`.replace(/ /g, "\u00a0").replace(/-/g, "\u2011"); }).join(", ");
  const asked = p.notes.map((id) => S.data.notes.find((n) => n.id === id)).filter(Boolean);
  const accept = h("button", { type: "button", class: "b b-p b-lg grow", data: { fk: "c:accept" } }, `Accept as version ${p.next_version}`, kbd("A"));
  const reject = h("button", { type: "button", class: "b b-g b-lg", data: { fk: "c:reject" } }, "Reject", kbd("R"));
  accept.addEventListener("click", () => decide(accept, p, true)); reject.addEventListener("click", () => decide(reject, p, false));
  const list = h("div", { class: "pane" }, h("div", { class: "ph" }, h("b", { text: free ? "What differs" : "What changes" }), h("span", { class: "sp" }), h("span", { class: "cnt", text: p.same ? "Nothing" : `${p.diff.length} edit${p.diff.length === 1 ? "" : "s"}` })),
    h("div", { class: "scroll", data: { sk: "chg" } },
      p.diff.map((d, i) => h("button", { type: "button", class: "chg", data: { fk: "chg:" + i }, on: { click: () => { const b = bands[Math.min(i, bands.length - 1)]; if (b) seek(land(b)); } } }, h("span", { class: "hd" }, h("b", { text: curly(d) })), i === 0 && !free ? h("span", { class: "by", text: `${p.who}${p.notes.length ? ` · from ${p.notes.length === 1 ? "your note" : p.notes.length + " of your notes"}` : ""} · ${clock(p.created)}` }) : null)),
      asked.map((n) => h("div", { class: "asked" }, h("span", { class: "by", text: "The note that asked for it" }), h("q", { text: n.text }))),
      p.same ? h("div", { class: "empty" }, ic("columns"), h("b", { text: "These two are the same" }), h("span", { text: "Pick another version above either picture." })) : null,
      p.same ? null : h("div", { class: "chk last" }, h("span", { class: "c-ok" }, ic("check-circle")), h("div", {}, free ? "Everything else is the same" : "Everything else stays as it is", h("small", { text: (p.same_length ? `Length stays ${tc(p.new.duration)}. ` : `Length goes from ${tc(p.base.duration)} to ${tc(p.new.duration)}. `) + (kept ? `Untouched: ${kept}.` : "") })), h("span"))),
    free ? h("div", { class: "cmpact" }, h("span", { class: "help", text: "Looking only. To decide on the waiting change, put it on the right and the version before it on the left." }))
      : h("div", { class: "cmpact" }, h("div", { class: "row" }, accept, reject), h("span", { class: "help", text: "You can undo an accepted change from Versions." })));

  // the strip: each changed track twice (now, proposed) with the changed clips outlined; picture once for bearings
  const pctOf = (x) => (Math.min(x, dur) / dur) * 100 + "%";
  const lane = (clips, kind, ids, allBands) => {
    const l = h("div", { class: "lane" });
    for (const b of allBands) l.append(h("div", { class: "changed", style: { left: pctOf(b[0]), width: pctOf(b[1] - b[0]) } }));
    for (const c of clips) {
      const el = h("div", { class: "clip " + kind + (ids && ids.has(c.id) ? " diff" : ""), style: { left: pctOf(c.a), width: pctOf(Math.max(0, Math.min(c.b, dur) - c.a)) } });
      if (kind === "vid") { const th = h("i", { class: "th2" }); th.style.backgroundImage = `url("${media(`/thumb/${c.asset}/${c.frame}.jpg`)}")`; el.append(th); }
      else if (kind !== "aud" && kind !== "sfx") el.append(h("span", { class: "tx", text: c.text || c.label || "" }));
      l.append(el);
    }
    l.addEventListener("click", (e) => { const r = l.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * dur); });
    return l;
  };
  const KIND = new Proxy({ video: "vid", broll: "vid", captions: "cap", text: "ttl", graphics: "gfx", voice: "aud", music: "aud mus", sfx: "sfx" }, { get: (o, k) => o[k] || (String(k).startsWith("v:") ? "vid" : "aud") });
  const row = (icon, name, sub, l, cls) => h("div", { class: "trk " + cls }, h("div", { class: "th" }, ic(icon), h("span", { class: "tl-lab", text: name }), sub ? h("span", { class: "thsub", text: sub }) : null), l, h("span"));
  const rul = h("div", { class: "lane" });
  const stepS = [1, 2, 5, 10, 15, 30, 60].find((x) => (x / dur) * 1100 >= 64) || 60;
  for (let x = 0; (dur - x) / dur * 1100 >= 100; x += stepS) rul.append(h("i", { class: "tick maj", style: { left: pctOf(x) } }, h("span", { text: `${Math.floor(x / 60)}:${String(Math.round(x) % 60).padStart(2, "0")}` })));
  rul.append(h("i", { class: "tick maj endt", style: { left: "100%" } }, h("span", { text: tc(dur) })));
  rul.addEventListener("click", (e) => { const r = rul.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * dur); });
  const rows = [h("div", { class: "trk rul" }, h("div", { class: "th" }, h("span", { class: "cnt", text: "Before and after" })), rul, h("span"))];
  if (!ch.some((c) => c.id === "video")) { const v = p.new.tracks.find((x) => x.id === "video"); rows.push(row(v.icon, v.name, "", lane(v.clips, "vid", null, bands), "diffrow")); }
  for (const c of ch) {
    const tall = KIND[c.id] === "vid" ? "" : "";
    rows.push(row(c.icon, c.name, free ? "Left" : "Now", lane(c.now, KIND[c.id], c.ids, c.bands), "diffrow" + tall), row(c.icon, c.name, free ? "Right" : "Proposed", lane(c.next, KIND[c.id], c.ids, c.bands), "diffrow next" + tall));
  }
  strip.append(...rows, head2);
  main.replaceChildren(h("div", { class: "cmpview" }, h("div", { class: "g2 cmpg" }, h("div", { class: "pane" }, stage), list), h("div", { class: "tl cmptl" }, strip)));
  if (stripWatch) stripWatch.disconnect();
  stripWatch = new ResizeObserver(() => { stripW = strip.clientWidth - CHD() - 16; place(); });
  stripWatch.observe(strip);
  R.viewKey = (e, onControl) => {
    const k = e.key;
    if (k === "Escape") { S.cmp = null; S.cmpData = null; go("review"); }
    else if (k === " ") { if (!onControl) { e.preventDefault(); toggle(); } }
    else if (!S.keys) return;
    else if ((k === "a" || k === "A") && !free) accept.click();          // through the same one-at-a-time guard as the buttons
    else if ((k === "r" || k === "R") && !free) reject.click();
    else if ((k === "ArrowRight" && !onControl) || k === "l" || k === "L") jump(1);
    else if ((k === "ArrowLeft" && !onControl) || k === "j" || k === "J") jump(-1);
  };
}

// ---------- finish
let dlg = null;
export function openShortcuts() {
  if (dlg) dlg.remove();
  const groups = [
    ["Playback", [["Space", "Play or pause"], ["J  L", "Previous or next clip"], ["Ctrl ←  Ctrl →", "One frame back or forward", "Cmd works too. On a Mac, Ctrl with an arrow may switch desktops: use Cmd, or turn that off in System Settings, Keyboard, Shortcuts, Mission Control"], ["⇧←  ⇧→", "Five frames back or forward"]]],
    ["Pointing", [["1  2", "Select tool, range tool"], ["[  ]", "Start and end a range at the playhead"], ["F", "Mark a place on the frame", "Enter centres a box, arrows move it"], ["⇧←  ⇧→", "Pick words, when a caption has the focus"], ["N", "Write a note about the current target"], ["E", "Fix the words of the focused caption"]]],
    ["Changes", [["C", "Compare the waiting change"], ["A  R", "Accept or reject, while comparing"], ["Z", "Undo, while the Undo button shows"], ["V", "Versions"], ["Esc", "Clear the target, or close"], ["?", "This list"]]]];
  const sw = h("button", { type: "button", class: "sw", role: "switch", id: "keys-sw", "aria-checked": String(S.keys), "aria-label": "Single-key shortcuts", data: { fk: "k:toggle" } });
  sw.addEventListener("click", () => { S.keys = !S.keys; try { localStorage.setItem("luigi.keys", S.keys ? "on" : "off"); } catch (e) { /* private window */ } sw.setAttribute("aria-checked", String(S.keys)); });
  const title = h("h3", { class: "grow", tabindex: "-1", text: "Keyboard shortcuts" });
  dlg = h("dialog", { class: "dlg", "aria-label": "Keyboard shortcuts" }, h("div", { class: "row" }, title, iconBtn("x", "Close", () => dlg.close(), { data: { fk: "k:close" } })),
    groups.map(([name, rows]) => [h("div", { class: "lbl grp", text: name }), h("dl", { class: "keys" }, rows.flatMap(([k, d, more]) => [h("dt", {}, k.split("  ").map((x) => kbd(x))), h("dd", {}, d, more ? h("span", { class: "help", text: more }) : null)]))]),
    h("div", { class: "row keyfoot" }, sw, h("label", { for: "keys-sw" }, "Single-key shortcuts", h("span", { class: "help", text: " · Space, Esc and ? always work" }))));
  dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
  document.body.append(dlg);
  dlg.showModal();
  title.focus();
}

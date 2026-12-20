// Luigi review: the review screen (transcript, player, notes), the timeline, and the page's main loop.
import { loader } from "/static/loader.js";
import { S, R, h, ic, icT, save, splitter, enter, reduced, dropStale, tc, clock, curly, api, toast, toastShortcut, clearToasts, fail, media, btn, iconBtn, kbd, badge, typing, popover, closePop, keepFocus, tipCheck } from "/static/core.js";
import * as live from "/static/live.js";
import { renderCompare, versionsPane, renderHeader, renderBanners, openShortcuts, jobCardRefresh, paintBadge, releaseVideos } from "/static/views.js";
import { renderPlan, planOnly, planWaiting } from "/static/plan.js";

const app = document.getElementById("app");
const header = h("header", { class: "tb" });
const banners = h("div", { class: "banners" });
const main = h("main", { class: "main" });
const tlHost = h("section", { class: "tl", "aria-label": "Timeline" });
app.append(header, banners, main, tlHost);

const HD = () => (innerWidth < 760 ? 44 : 160);
const END = 16;                      // the margin after the last frame, so the end of the video is visible
const laneWidth = () => (ui.tlg ? ui.tlg.clientWidth - HD() - END : 0);
const zoomWidth = () => (S.zoom === 1 ? "100%" : `calc(${HD() + END}px + (100% - ${HD() + END}px) * ${S.zoom})`);
const ui = { laneW: 0 };             // live element references for the per-frame update
const vid = h("video", { class: "vid", playsinline: true, preload: "auto", "aria-label": "The video" });
const composer = h("textarea", { class: "cmp-in", rows: "1", "aria-label": "Note", placeholder: "What should change here?", data: { fk: "composer" } });

// ---------- model helpers
const head = () => S.data.project.head;
const viewingOld = () => !!S.tl && S.tl.revision !== head();
const canEdit = () => !viewingOld();
// ---------- fixes not in a preview yet. They wait here, on this page, until "Update preview" sends them all at once:
// one new version and one render for the lot, never one per edit.
const pendKey = () => "luigi.pending:" + S.data.project.id;
function setPending(list) { S.pending = list; save(pendKey(), list.length ? list : ""); }
function loadPending() { try { S.pending = JSON.parse(localStorage.getItem(pendKey()) || "[]") || []; } catch (e) { S.pending = []; } prunePending(); }
function prunePending() {            // drop what no longer applies (the caption is gone, or already reads that way)
  const tl = S.data.timeline, caps = new Map(tl.lines.map((l) => [l.id, l])), clips = new Map(tl.tracks.flatMap((t) => t.clips.map((c) => [c.id, c])));
  const keep = S.pending.filter((p) => (p.kind === "caption" ? caps.has(p.id) && caps.get(p.id).text !== p.text
    : p.kind === "trim" ? clips.has(p.id) && Math.abs(clips.get(p.id).b - p.was) < 0.04 && Math.abs(p.out - p.was) >= 0.04      // the clip still ends where it did when this was dragged
    : p.kind === "style" ? p.preset !== (tl.caption_preset || "") : false));
  if (keep.length !== S.pending.length) setPending(keep);
}
const pendFor = (kind, id) => S.pending.find((p) => p.kind === kind && (id == null || p.id === id));
const wire = (p) => (p.kind === "caption" ? { kind: "caption", id: p.id, text: p.text } : p.kind === "trim" ? { kind: "trim", id: p.id, out: p.out, was: p.was } : { kind: "style", preset: p.preset });
async function addPending(ch) {      // checked by the server first (nothing is written), so a refusal is said at once, not at "Update preview"
  const at = S.pending.findIndex((p) => p.kind === ch.kind && p.id === ch.id);
  const next = at < 0 ? [...S.pending, ch] : S.pending.map((p, i) => (i === at ? ch : p));      // a redone edit keeps its place in the list
  await api("/api/fix", { changes: next.map(wire), dry: true });
  const now = S.pending.findIndex((p) => p.kind === ch.kind && p.id === ch.id);                  // the list may have moved while the check was out
  setPending(now < 0 ? [...S.pending, ch] : S.pending.map((p, i) => (i === now ? ch : p)));
  renderAll();
}
function dropPending(i) { setPending(S.pending.filter((_, k) => k !== i)); renderAll(); }
let updating = false, pendLoaded = false;
async function updatePreview() {
  if (updating || !S.pending.length) return;
  updating = true; renderHeader(header);
  const sent = S.pending.slice(), n = sent.length;
  try {
    const r = await api("/api/fix", { changes: sent.map(wire), notes: [...new Set(sent.flatMap((p) => p.notes || []))] });
    setPending(S.pending.filter((p) => !sent.includes(p)));          // anything added while this was out stays
    setData(r.state);
    toast("Rendering the preview", { icon: "arrow-clockwise" });
  } catch (e) { fail(e); if (e.status === 409) reload(true); }
  updating = false; renderHeader(header);
}
R.updatePreview = updatePreview; R.updating = () => updating;
const track = (id) => (S.tl.tracks.find((t) => t.id === id) || { clips: [] }).clips;
const isPic = (tr) => tr.id === "video" || tr.id === "broll" || tr.id.startsWith("v:");
const picture = (id) => S.tl.tracks.filter(isPic).flatMap((t) => t.clips).find((c) => c.id === id) || null;
const lineById = (id) => S.tl.lines.find((l) => l.id === id);
const shotAt = (t) => track("broll").find((c) => t >= c.a && t < c.b) || track("video").find((c) => t >= c.a && t < c.b) || null;
const noteNo = (n) => [...S.data.notes].sort((x, y) => (x.created < y.created ? -1 : x.created > y.created ? 1 : x.id < y.id ? -1 : 1)).findIndex((x) => x.id === n.id) + 1;
const hot = (id, on) => { for (const el of document.querySelectorAll(`[data-note="${id}"]`)) el.classList.toggle("hot", on); };   // a note and its pin light up together
const shotName = (c) => (c.n && c.n[0] === "B" ? "B-roll clip" : "Video clip");

function anchorLabel(a) {
  if (!a) return "";
  if (a.label) return a.label;
  if (a.kind === "shot") { const c = picture(a.item); return c ? `${shotName(c)} · ${tc(c.a)} to ${tc(c.b)}` : "Shot"; }
  if (a.kind === "range") return `${tc(a.a)} to ${tc(a.b)}`;
  if (a.kind === "caption") {
    const n = S.tl.lines.findIndex((l) => l.id === a.caption) + 1;
    return `Caption ${n}` + (a.words ? ` · ${a.words[1] - a.words[0] + 1} word${a.words[1] > a.words[0] ? "s" : ""}` : "");
  }
  return `Frame ${tc(a.t)} · region`;
}
const anchorIcon = (a) => ({ shot: "film-strip", range: "arrows-out-line-horizontal", caption: "closed-captioning", region: "bounding-box" }[a.kind]);
function anchorTime(a) {
  if (a.kind === "shot") { const c = picture(a.item); return c ? c.a : null; }
  if (a.kind === "range") return a.a;
  if (a.kind === "caption") {                            // land inside the caption, never on the cut before it
    const l = lineById(a.caption);
    if (!l) return null;
    const w = a.words && l.words[a.words[0]];
    return Math.min(l.b - 0.02, (w ? w.a : l.a) + 2 / S.tl.fps);
  }
  return a.t;
}
const anchorValid = (a) => !a || a.kind === "range" || a.kind === "region" || (a.kind === "shot" ? !!picture(a.item) : !!lineById(a.caption));
const sameTarget = (n, a) => a && n.anchor.kind === a.kind && (
  (a.kind === "shot" && n.anchor.item === a.item) || (a.kind === "caption" && n.anchor.caption === a.caption) ||
  (a.kind === "range" && Math.abs(n.anchor.a - a.a) < 0.01 && Math.abs(n.anchor.b - a.b) < 0.01) ||
  (a.kind === "region" && Math.abs(n.anchor.t - a.t) < 0.01));
// the caption style the picture shows now: the one picked and not sent yet, else the version's own
function liveStyle() {
  const pend = viewingOld() ? null : pendFor("style"), id = pend ? pend.preset : S.tl.caption_preset || "";
  const st = id ? (S.data.styles || []).find((x) => x.id === id) : null;
  return { id, draw: st && st.draw ? st.draw : (S.data.live || {}).standard, approx: (st && st.approx) || [], rendered: !pend, name: st ? st.name.replace(/\s*\(.*\)\s*$/, "") : "Standard" };
}
// "Edit captions" is offered only once the captions wear a style other than the one the cut came with
const styleChanged = () => liveStyle().id !== (S.tl.caption_preset_first || "");
const liveCfg = {
  text: (l) => { if (S.editing === l.id) return S.editDraft; const p = viewingOld() ? null : pendFor("caption", l.id); return p ? p.text : l.text; },
  style: liveStyle, canEdit: () => canEdit() && !S.region, playing: () => !vid.paused,
  texts: () => (viewingOld() ? {} : Object.fromEntries(S.pending.filter((p) => p.kind === "caption").map((p) => [p.id, p.text]))),
  drafting: (l) => S.editing === l.id,
  layout: (preset, texts) => api("/api/captions/layout", { preset, texts, rev: S.tl.revision }).then((r) => r.result),
  commit: async (l, text) => {
    try {
      if (text === l.text) { setPending(S.pending.filter((p) => !(p.kind === "caption" && p.id === l.id))); renderAll(); }
      else await addPending({ kind: "caption", id: l.id, text, was: l.text, at: l.a, label: `Caption at ${tc(l.a)}`, notes: openNotesFor(l.id) });
    } catch (e) { fail(e); if (e.status === 409) reload(true); else { live.refresh(); live.edit(l.id, text); } }      // the words typed are not lost to a refusal
  },
  ended: () => { if (waiting && !held) { waiting = false; applyState(); } },
};
const openNotesFor = (id) => S.data.notes.filter((n) => n.state === "open" && n.anchor.target === id).map((n) => n.id);

// ---------- playback
function seek(t, play) {
  t = Math.max(0, Math.min(S.tl.duration - 0.01, t));
  S.t = t;
  if (vid.readyState > 0) { try { vid.currentTime = t; } catch (e) { /* not seekable yet */ } }
  if (play === false && !vid.paused) vid.pause();
  ui.follow = true;
  tick();
}
function togglePlay() {
  if (!S.tl.video) return;
  if (vid.paused) vid.play().catch(() => {}); else vid.pause();
}
function stepShot(dir) {
  const cuts = [...new Set([...track("video"), ...track("broll")].map((c) => c.a))].sort((x, y) => x - y);
  const t = S.t + (dir > 0 ? 0.05 : -0.05);
  const next = dir > 0 ? cuts.find((c) => c > t) : [...cuts].reverse().find((c) => c < t - 0.3);
  seek(next == null ? (dir > 0 ? S.tl.duration : 0) : next);
}
let raf = 0;
const loop = () => { S.t = vid.currentTime; tick(); raf = vid.paused ? 0 : requestAnimationFrame(loop); };
vid.addEventListener("play", () => { setPlayIcon(); if (!raf) raf = requestAnimationFrame(loop); });
vid.addEventListener("pause", () => { setPlayIcon(); });
vid.addEventListener("seeked", () => { S.t = vid.currentTime; tick(); });
vid.addEventListener("loadedmetadata", () => {
  if (ui.frwrap && vid.videoWidth) ui.frwrap.style.aspectRatio = `${vid.videoWidth} / ${vid.videoHeight}`;   // boxes are fractions of the real picture
  if (S.t > 0.05) { try { vid.currentTime = S.t; } catch (e) { /* ignore */ } }
});
vid.addEventListener("error", () => { if (ui.stageMsg) ui.stageMsg.hidden = false; });
function setPlayIcon() {
  for (const b of [ui.play, ui.play2]) {
    if (!b) continue;
    b.replaceChildren(ic(vid.paused ? "play" : "pause"));
    b.setAttribute("aria-label", vid.paused ? "Play" : "Pause");
    b.dataset.tip = vid.paused ? "Play (Space)" : "Pause (Space)";
  }
}

// per-frame update: only transforms, text and classes change here; widths are cached on resize
let lastLine = -2, lastWord = -2, lastShot = "?";
function tick() {
  if (!S.tl) return;
  const t = S.t, d = S.tl.duration;
  if (ui.tc) ui.tc.textContent = tc(t);
  if (ui.tc2) ui.tc2.textContent = tc(t);
  if (ui.phT && ui.phT.textContent !== tc(t)) ui.phT.textContent = tc(t);
  if (ui.playhead) {
    const x = HD() + (t / d) * ui.laneW;
    ui.playhead.style.transform = `translateX(${x.toFixed(1)}px)`;
    if (ui.rulLabels) {
      // a zoomed timeline follows the playhead while it plays and after a seek; never while the reader scrolls it themselves
      if (S.zoom > 1 && ui.tlscroll && !ui.rulDrag && (ui.follow || !vid.paused) && performance.now() > (ui.handsOff || 0) && (x > ui.vis[1] - 24 || x < ui.vis[0] + HD())) ui.tlscroll.scrollLeft = Math.max(0, x - HD() - 48);
      ui.follow = false;
      const flip = x + ui.chipW > ui.vis[1] - 2;                    // no room to its right: the readout sits to the left of the line
      if (flip !== ui.phFlip) { ui.phFlip = flip; ui.playhead.classList.toggle("flip", flip); }
      const c0 = flip ? x - ui.chipW : x, c1 = c0 + ui.chipW;
      for (const L of ui.rulLabels) { const hid = L.x1 > c0 - 6 && L.x0 < c1 + 6; if (hid !== L.hid) { L.hid = hid; L.el.classList.toggle("under", hid); } }
    }
  }
  if (ui.lines) {
    const li = S.tl.lines.findIndex((l, i, all) => t >= l.a - (i && all[i - 1].b > l.a - 0.02 ? 0.001 : 0.02) && t < l.b - 0.001);
    const l = S.tl.lines[li];
    const wi = l ? l.words.findIndex((w) => t >= w.a && t < w.b + 0.06) : -1;
    if (li !== lastLine) {
      ui.lines.forEach((el, i) => el.classList.toggle("on", i === li));
      const el = ui.lines[li], host = ui.transcript;
      if (el && host && !vid.paused && (el.offsetTop < host.scrollTop || el.offsetTop + el.offsetHeight > host.scrollTop + host.clientHeight)) host.scrollTop = Math.max(0, el.offsetTop - 48);
    }
    if (li !== lastLine || wi !== lastWord) {
      if (lastLine >= 0 && ui.words[lastLine]) ui.words[lastLine].forEach((el) => el.classList.remove("now", "said"));
      if (li >= 0 && ui.words[li]) ui.words[li].forEach((el, i) => { el.classList.toggle("now", i === wi); el.classList.toggle("said", wi >= 0 && i < wi); });
      lastLine = li; lastWord = wi;
    }
  }
  const c = shotAt(t);
  const key = c ? c.id : "";
  if (key !== lastShot) {
    lastShot = key;

    if (ui.defChip && !S.sel) ui.defChip.replaceChildren(...chipKids(c ? { kind: "shot", item: c.id } : null));
  }
  if (ui.box) ui.box.hidden = !(S.sel && S.sel.kind === "region" && Math.abs(S.sel.t - t) < 0.35);
  if (ui.capLayer) live.tick(t);
}

// ---------- selection
function select(sel, doSeek = true) {
  S.sel = sel;
  S.region = false;
  if (S.openRow && !(sel && S.data.notes.some((n) => n.id === S.openRow && sameTarget(n, sel)))) S.openRow = null;    // one row open at a time: the one about the target
  dropStale();
  if (sel && S.tab !== "changes" && S.tab !== "transcript") S.tab = "changes";
  const closing = sel && S.versions;
  if (closing) S.versions = false;
  if (sel && doSeek) { const t = anchorTime(sel); if (t != null) seek(t, false); }
  keepFocus(() => { if (closing) renderHeader(header); renderTranscript(); renderRight(); renderTimeline(); renderStageOverlay(); });
}

// ---------- transcript
function startEdit(id) {
  const l = lineById(id); if (!l || !canEdit()) return;
  if (S.tab !== "transcript" && innerWidth < 1100) { S.tab = "transcript"; renderRight(); }
  const pend = pendFor("caption", id);
  S.editing = id; S.editDraft = pend ? pend.text : l.text; renderTranscript(true);
}
function renderTranscript(fresh) {
  const host = ui.transcript;
  if (!host) return;
  const m = S.tl;
  lastLine = -2; lastWord = -2;
  ui.lines = []; ui.words = []; ui.lineBtns = [];
  if (!m.lines.length) {
    host.replaceChildren(h("div", { class: "empty" }, ic("closed-captioning"), h("b", { text: "No captions in this version" }), h("span", { text: viewingOld() ? "Captions were added in a later version." : "When the cut has speech, each line shows here with the shot it comes from." })));
    return;
  }
  const kids = [];
  m.lines.forEach((l, li) => {
    const pend = viewingOld() ? null : pendFor("caption", l.id);
    const selCap = S.sel && S.sel.kind === "caption" && S.sel.caption === l.id ? S.sel : null;
    const time = h("time", { text: tc(l.a) });
    let row;
    if (S.editing === l.id) {
      const input = h("input", { class: "field-in", type: "text", value: S.editDraft, "aria-label": `Caption ${li + 1} text`, maxlength: "200", data: { fk: "edit" } });
      const HELP = "Timing stays. Only the words change. It joins your other changes until you update the preview.";
      const help = h("span", { class: "help", id: "edit-help", text: HELP });
      input.setAttribute("aria-describedby", "edit-help");
      let busy = false;
      const bad = (msg) => { help.textContent = msg; help.classList.add("bad"); input.setAttribute("aria-invalid", "true"); };
      const stop = () => { S.editing = null; S.editDraft = ""; renderTranscript(); ui.lineBtns[li] && ui.lineBtns[li].focus(); };
      const save = async () => {
        if (busy) return;
        const text = input.value.trim().replace(/\s+/g, " ");
        if (!text) { bad("A caption needs at least one word."); return; }
        if (text === l.text) { S.editing = null; S.editDraft = ""; setPending(S.pending.filter((p) => !(p.kind === "caption" && p.id === l.id))); renderAll(); return; }
        if (pend && text === pend.text) { stop(); return; }
        busy = true; input.disabled = true;
        try {
          S.editing = null; S.editDraft = "";
          await addPending({ kind: "caption", id: l.id, text, was: l.text, at: l.a, label: `Caption at ${tc(l.a)}`, notes: openNotesFor(l.id) });
        } catch (e) { S.editing = l.id; S.editDraft = text; busy = false; input.disabled = false; bad(e.message); input.focus(); if (e.status === 409) reload(true); }
      };
      input.addEventListener("input", () => {
        S.editDraft = input.value;
        if (ui.capLayer) { if (Math.abs(S.t - l.a) > 0.001 && (S.t < l.a || S.t >= l.b - 0.02)) seek(l.a + 2 / S.tl.fps, false); else live.tick(S.t); }   // the picture shows the words as they are typed
        if (input.hasAttribute("aria-invalid")) { input.removeAttribute("aria-invalid"); help.classList.remove("bad"); help.textContent = HELP; }   // the error is about what was there, not what is there now
      });
      input.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter" && !e.repeat && !e.isComposing && e.keyCode !== 229) { e.preventDefault(); save(); }
        if (e.key === "Escape") stop();
      });
      row = h("div", { class: "ln editing", data: { id: l.id } }, h("div", { class: "ln-go" }, time,
        h("span", { class: "tx" }, input, h("span", { class: "row editrow" }, help, h("span", { class: "sp" }), kbd("Esc"), h("span", { class: "help", text: "cancel" }), kbd("↵"), h("span", { class: "help", text: "save" })))));
      if (fresh) setTimeout(() => { input.focus(); input.select(); }, 0);
    } else {
      const words = pend ? [h("span", { class: "w", text: pend.text })] : l.words.length ? l.words.map((w, wi) => {
        const marked = selCap && selCap.words && wi >= selCap.words[0] && wi <= selCap.words[1];
        return h("span", { class: "w" + (marked ? " mk" : ""), data: { i: String(wi) }, text: w.w + (wi < l.words.length - 1 ? " " : "") });
      }) : [h("span", { class: "w", text: l.text })];
      ui.words[li] = words;
      const go = h("button", { type: "button", class: "ln-go", "aria-pressed": String(!!selCap), "aria-label": `Caption ${li + 1} at ${tc(l.a)}: ${l.text}` + (canEdit() ? ". Press Enter to change the words." : ""), "aria-keyshortcuts": canEdit() ? "E" : null, data: { fk: "ln:" + l.id } },
        time, h("span", { class: "tx" }, h("span", { class: "said-wrap" }, words), l.edited && !pend ? badge("ed", "Edited") : null, pend ? h("small", { text: "Not in the preview yet" }) : null));
      // a drag across words ends on a different element than it began, so the click's target is their common parent: read the word under the pointer instead
      let downWord = null, upWord = null;
      const wordAt = (e) => { const el = document.elementFromPoint(e.clientX, e.clientY); const w = el && el.closest && el.closest(".w"); return w && go.contains(w) && w.dataset.i != null ? +w.dataset.i : null; };
      go.addEventListener("pointerdown", (e) => { downWord = wordAt(e); upWord = null; });
      go.addEventListener("pointerup", (e) => { upWord = wordAt(e); });
      go.addEventListener("click", (e) => {
        const up = e.detail === 0 ? null : upWord;                 // a keyboard click has no pointer
        if (e.detail === 0) downWord = null;
        if (downWord != null && up != null && up !== downWord) select({ kind: "caption", caption: l.id, words: [Math.min(downWord, up), Math.max(downWord, up)] });
        else if (e.detail === 2 && canEdit()) startEdit(l.id);          // a double click, or Enter, edits the words in place
        else select({ kind: "caption", caption: l.id });
      });
      go.addEventListener("keydown", (e) => {
        if ((e.key === "e" || e.key === "E" || e.key === "Enter") && !e.repeat && canEdit()) { e.preventDefault(); e.stopPropagation(); startEdit(l.id); }
        else if (e.key === "ArrowDown" || e.key === "ArrowUp") {      // step over a row that is being edited
          const d = e.key === "ArrowDown" ? 1 : -1; let j = li + d;
          while (j >= 0 && j < S.tl.lines.length && !ui.lineBtns[j]) j += d;
          if (ui.lineBtns[j]) { e.preventDefault(); ui.lineBtns[j].focus(); }
        }
        else if (e.shiftKey && (e.key === "ArrowRight" || e.key === "ArrowLeft") && l.words.length) {   // words by keyboard
          e.preventDefault(); e.stopPropagation();
          const cur = selCap && selCap.words ? selCap.words : null;
          const j = cur ? Math.max(cur[0], Math.min(l.words.length - 1, cur[1] + (e.key === "ArrowRight" ? 1 : -1))) : 0;
          select({ kind: "caption", caption: l.id, words: [cur ? cur[0] : 0, j] }, false);
        }
      });
      ui.lineBtns[li] = go;
      // one Tab stop for the whole transcript; arrows move inside it (the pencil is on E and on the pointer)
      go.tabIndex = (ui.roveLine && lineById(ui.roveLine) ? ui.roveLine === l.id : li === 0) ? 0 : -1;
      go.addEventListener("focus", () => { ui.roveLine = l.id; for (const b of ui.lineBtns) if (b) b.tabIndex = b === go ? 0 : -1; });
      row = h("div", { class: "ln" + (selCap ? " sel" : ""), data: { id: l.id } }, go,
        canEdit() ? h("button", { type: "button", class: "b b-i ln-edit", tabindex: "-1", "aria-label": `Fix the words of caption ${li + 1}`, title: "Fix the words (E)", data: { fk: "lne:" + l.id }, on: { click: () => startEdit(l.id) } }, ic("pencil-simple")) : null);
    }
    ui.lines[li] = row;
    kids.push(row);
  });
  host.replaceChildren(...kids);
  tick();
}

// ---------- stage
function renderStageOverlay() {
  if (!ui.overlay) return;
  ui.overlay.classList.toggle("draw", S.region);
  if (ui.regionBtn) { ui.regionBtn.setAttribute("aria-pressed", String(S.region)); ui.regionBtn.firstChild.replaceWith(icT("bounding-box", S.region)); }
  if (ui.safeEl) {
    const z = S.zone && S.data.zones.placements[S.zone];
    ui.safeEl.hidden = !z;
    if (z) {            // the three places an app draws over the picture: its bar at the top, the caption and sound line at the bottom, the like, comment and share column at the right
      const [w, hh] = z.size, pc = (v, of) => (v / of) * 100 + "%";
      ui.safeEl.replaceChildren(
        h("i", { class: "zt", style: { height: pc(z.top, hh) } }), h("i", { class: "zb", style: { height: pc(z.bottom, hh) } }, h("b"), h("b")),
        h("i", { class: "zl", style: { width: pc(z.left, w), top: pc(z.top, hh), bottom: pc(z.bottom, hh) } }),
        h("i", { class: "zr", style: { width: pc(z.right, w), top: pc(z.top, hh), bottom: pc(z.bottom, hh) } }, h("b"), h("b"), h("b"), h("b"), h("b")),
        h("span", { class: "zname", text: { all_916: "TikTok, Reels and Shorts", tiktok: "TikTok", reels: "Instagram Reels", shorts: "YouTube Shorts" }[S.zone] || "" }));
    }
  }
  if (S.sel && S.sel.kind === "region") {
    const [x, y, w, hh] = S.sel.box;
    Object.assign(ui.box.style, { left: x * 100 + "%", top: y * 100 + "%", width: w * 100 + "%", height: hh * 100 + "%" });
  }
  ui.hint && (ui.hint.hidden = !S.region);
  tick();
}
function noVideo() {
  const m = S.tl, job = S.data.job;
  const working = job && job.live && job.revision === m.revision;
  return working
    ? h("div", { class: "empty" }, loader(40), h("b", { text: "Rendering this version" }), h("span", { text: `Step ${Math.min(job.total, job.done + 1)} of ${job.total}. The video appears here when it is ready.` }))
    : h("div", { class: "empty" }, ic("monitor-play"), h("b", { text: "No video yet" }),
        h("span", { text: "Rendering runs on this Mac and costs nothing." }),
        btn("b-p", "Render it", async (e) => { const el = e.currentTarget; el.classList.add("is-pending"); try { const r = await api("/api/render", { rev: m.revision }); setData(r.state); } catch (err) { fail(err); el.classList.remove("is-pending"); } }, { data: { fk: "render" } }));
}
function stagePane() {
  const m = S.tl;
  const pane = h("div", { class: "pane stagepane" });
  // the picture takes the whole height of the stage; what it is and what you can do to it sit beside it, at its foot
  const sideL = h("div", { class: "stage-l" }), sideR = h("div", { class: "stage-r" });
  lastShot = "?";
  if (!m.video) {
    ui.noVid = h("div", { class: "frwrap novid" }, noVideo());
    pane.append(h("div", { class: "stage stage3" }, sideL, h("div", { class: "frbox" }, ui.noVid), sideR));
    ui.overlay = ui.box = ui.hint = ui.frwrap = ui.play2 = ui.tc2 = null;
    return pane;
  }
  ui.noVid = null;
  const canLive = live.available(), useLive = canLive && S.live;
  const url = media(useLive ? m.video.clean : m.video.url);
  if (vid.dataset.src !== url) { vid.dataset.src = url; vid.src = url; }
  ui.box = h("div", { class: "box", hidden: true });
  ui.safeEl = h("div", { class: "safe", hidden: true });
  ui.stageMsg = h("div", { class: "empty vid-err", hidden: true }, ic("warning-circle"), h("b", { text: "The video could not load" }), btn("b-g", "Try again", () => { ui.stageMsg.hidden = true; vid.load(); }));
  ui.hint = h("div", { class: "hint", hidden: true, text: "Drag a box. Enter puts one in the middle. Esc cancels." });
  const draft = h("div", { class: "box draft", hidden: true });
  ui.overlay = h("div", { class: "overlay" }, ui.safeEl, ui.box, draft, ui.hint);
  ui.capLayer = useLive ? live.mount(liveCfg) : null;
  let start = null, capHit = null;
  const frac = (e) => { const r = ui.overlay.getBoundingClientRect(); return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))]; };
  ui.overlay.addEventListener("pointerdown", (e) => {
    if (!S.region) { capHit = ui.capLayer ? live.hit(e.clientX, e.clientY) : null; if (!capHit) togglePlay(); return; }     // a click on the caption edits it; anywhere else plays or pauses
    vid.pause(); start = frac(e); ui.overlay.setPointerCapture(e.pointerId); draft.hidden = false;
    Object.assign(draft.style, { left: start[0] * 100 + "%", top: start[1] * 100 + "%", width: "0%", height: "0%" });
  });
  ui.overlay.addEventListener("click", () => { if (capHit && !S.region) { const l = capHit; capHit = null; vid.pause(); live.edit(l.id); } });
  ui.overlay.addEventListener("pointerleave", () => { live.hover(false); ui.overlay.classList.remove("txt"); });
  ui.overlay.addEventListener("pointermove", (e) => {
    if (ui.capLayer && !S.region && !start) { const on = !!live.hit(e.clientX, e.clientY); live.hover(on); ui.overlay.classList.toggle("txt", on); }
    if (!start) return;
    const [x, y] = frac(e);
    Object.assign(draft.style, { left: Math.min(x, start[0]) * 100 + "%", top: Math.min(y, start[1]) * 100 + "%", width: Math.abs(x - start[0]) * 100 + "%", height: Math.abs(y - start[1]) * 100 + "%" });
  });
  ui.overlay.addEventListener("pointercancel", () => { start = null; draft.hidden = true; });
  ui.overlay.addEventListener("pointerup", (e) => {
    if (!start) return;
    const [x, y] = frac(e); const s = start; start = null; draft.hidden = true;
    const box = [Math.min(x, s[0]), Math.min(y, s[1]), Math.abs(x - s[0]), Math.abs(y - s[1])];
    if (box[2] < 0.04 || box[3] < 0.03) { toast("Drag a bigger box", { icon: "bounding-box" }); return; }
    setRegion(box);
  });
  const offWhy = viewingOld() ? `Go back to version ${S.data.project.version} to make notes or fixes.` : null;
  ui.regionBtn = h("button", { type: "button", class: "b b-q" + (offWhy ? " is-off" : ""), "aria-disabled": offWhy ? "true" : null, "aria-pressed": "false", title: offWhy || "Draw a box on the picture to say where (F)", data: { fk: "region" }, on: { click: toggleRegion } }, ic("bounding-box"), h("span", { class: "tl-lab", text: "Mark on frame" }));
  ui.safeBtn = h("button", { type: "button", class: "b b-q", "aria-haspopup": "menu", "aria-label": "Safe area", title: "Show where each platform draws its own buttons and text over the video", data: { fk: "safe" } }, icT("device-mobile", !!S.zone), h("span", { class: "tl-lab", text: "Safe area" }));
  ui.safeBtn.addEventListener("click", () => {
    const zs = S.data.zones.placements, names = { "": "Off", all_916: "All three", tiktok: "TikTok", reels: "Instagram Reels", shorts: "YouTube Shorts" };
    const row = (id) => h("button", { type: "button", role: "menuitemradio", "aria-checked": String(S.zone === id), class: "mi", data: { fk: "zone:" + id }, on: { click: () => { S.zone = id; save("luigi.zone", id); closePop(); ui.safeBtn.replaceChildren(icT("device-mobile", !!id), h("span", { class: "tl-lab", text: "Safe area" })); renderStageOverlay(); } } },
      h("span", { text: names[id] || id }), S.zone === id ? ic("check") : null);
    popover(ui.safeBtn, h("div", { class: "menu", role: "menu" }, ["", "all_916", "tiktok", "reels", "shorts"].filter((id) => !id || zs[id]).map(row)), { class: "menupop", label: "Safe area" });
  });
  ui.play2 = h("button", { type: "button", class: "playb only-narrow", data: { fk: "play2" }, on: { click: togglePlay } });
  ui.tc2 = h("span", { class: "mono only-narrow tc2", text: tc(S.t) });
  const old = viewingOld();
  sideL.append(ui.play2, ui.tc2);
  if (!S.data.project.aspects.includes("9:16")) { ui.safeBtn.hidden = true; if (S.zone) S.zone = ""; }      // the table is for vertical video only
  sideR.append(...[ui.regionBtn, ui.safeBtn,
    h("button", { type: "button", class: "b b-q", "aria-label": "Full screen", title: "Watch full screen", data: { fk: "full" }, on: { click: () => { const el = ui.capLayer ? ui.frwrap : vid; (el.requestFullscreen || vid.webkitEnterFullscreen || (() => {})).call(el.requestFullscreen ? el : vid); } } }, ic("frame-corners"), h("span", { class: "tl-lab", text: "Full screen" })),
    h("button", { type: "button", class: "b b-g" + (old ? " is-off" : ""), "aria-disabled": String(old), title: old ? `Go back to version ${S.data.project.version} to add notes` : "Write a note about the current target (N)", data: { fk: "addnote" }, on: { click: focusComposer } }, ic("note-pencil"), "Add note", kbd("N"))].filter(Boolean));
  for (const b of sideR.children) b.dataset.tipside = "left";          // tips open beside the column, not over the control above
  ui.frwrap = h("div", { class: "frwrap" }, vid, ui.capLayer, ui.overlay, ui.stageMsg);
  if (vid.videoWidth) ui.frwrap.style.aspectRatio = `${vid.videoWidth} / ${vid.videoHeight}`;
  pane.append(h("div", { class: "stage stage3" }, sideL, h("div", { class: "frbox" }, ui.frwrap), sideR));
  return pane;
}
function toggleRegion() { if (!S.tl.video) return; if (viewingOld()) { toast(`Go back to version ${S.data.project.version} first`, { icon: "info" }); return; } S.region = !S.region; if (S.region) vid.pause(); renderStageOverlay(); }
function setRegion(box) {
  select({ kind: "region", t: +S.t.toFixed(3), box: box.map((v) => +Math.min(1, Math.max(0, v)).toFixed(4)) }, false);
  focusComposer();
}
function focusComposer() {
  if (viewingOld()) { toast(`Go back to version ${S.data.project.version} first`, { icon: "info" }); return; }
  if (S.tab !== "changes" || S.versions) { S.tab = "changes"; S.versions = false; renderHeader(header); renderRight(); }
  composer.focus();
}

// ---------- right pane: one list. What you changed and have not sent, the change that is waiting, your notes, and
// what is done. A row shows a time, the words and a status; what you can do to it appears on hover or focus, and the
// rest (where it points, who wrote it, why it is outdated) opens under the row when you pick it.
const stBadge = (cls, label, icon) => h("span", { class: "bd rw-st " + cls }, icon ? ic(icon) : null, label);
const rowAct = (icon, label, fn, fk) => h("button", { type: "button", class: "b b-i sm", "aria-label": label, title: label, data: { fk }, on: { click: (e) => { e.stopPropagation(); fn(e); } } }, ic(icon));
function rowEl({ lead, time, text, st, acts, more, cls, go, label, pressed, data, fk }) {
  const main = h(go ? "button" : "div", { type: go ? "button" : null, class: "rw-go", "aria-label": label || null, "aria-pressed": pressed == null ? null : String(pressed), data: fk ? { fk } : null },
    h("span", { class: "rw-lead" }, lead), h("time", { text: time || "" }), h("span", { class: "rtx" }, text));
  if (go) main.addEventListener("click", go);
  return h("div", { class: "rw " + (cls || ""), data: data || null }, main, h("div", { class: "rw-end" }, st, acts && acts.length ? h("span", { class: "rw-acts" }, acts) : null), more || null);
}
function noteRow(n) {
  const a = n.anchor, t = anchorTime(a), sel = !!sameTarget(n, S.sel), open = S.openRow === n.id;
  const closed = n.state === "done" || n.state === "dismissed";
  const pinned = (n.state === "open" || n.state === "proposed") && !n.outdated && t != null;
  const st = n.outdated && !closed ? stBadge("", "Outdated", "warning") : n.state === "proposed" ? stBadge("bd-wait", "Waiting") : n.state === "done" ? stBadge("", "Done", "check") : n.state === "dismissed" ? stBadge("", "Dismissed") : stBadge("", "Open");
  const acts = [];
  if (n.state === "proposed") acts.push(rowAct("columns", "Compare the fix", () => { S.view = "compare"; renderAll(); }, "nta:" + n.id));
  else if (closed) acts.push(rowAct("arrow-counter-clockwise", "Reopen", () => setNote(n.id, "open"), "nta:" + n.id));
  else acts.push(rowAct("check", "Mark as done", () => setNote(n.id, "done"), "nta:" + n.id),
    rowAct("pencil-simple", "Reword this note", () => { S.noteEdit = n.id; S.noteDraft = null; S.openRow = n.id; keepFocus(renderRight); }, "nte:" + n.id),
    rowAct("x", "Dismiss this note", () => setNote(n.id, "dismissed"), "ntx:" + n.id));
  let text = n.text;
  if (S.noteEdit === n.id) {
    const box = h("textarea", { class: "field-in", rows: "2", maxlength: "2000", "aria-label": `Note ${noteNo(n)}`, data: { fk: "ntedit" } });
    const fresh = S.noteDraft == null || S.noteDraftFor !== n.id;
    if (fresh) { S.noteDraft = n.text; S.noteDraftFor = n.id; }
    box.value = S.noteDraft;
    box.addEventListener("input", () => { S.noteDraft = box.value; });
    const stop = () => { S.noteEdit = null; S.noteDraft = null; keepFocus(renderRight); };
    box.addEventListener("click", (e) => e.stopPropagation());
    box.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if (e.key === "Escape") stop();
      if (e.key === "Enter" && !e.shiftKey && !e.repeat && !e.isComposing && e.keyCode !== 229) {
        e.preventDefault();
        const v = box.value.trim();
        if (!v || v === n.text) { stop(); return; }
        box.disabled = true;
        api("/api/notes/edit", { id: n.id, text: v }).then((r) => { S.noteEdit = null; S.noteDraft = null; setData(r.state); }).catch((err) => { box.disabled = false; fail(err); box.focus(); });
      }
    });
    setTimeout(() => { if (box.isConnected && document.activeElement !== box) { box.focus(); if (fresh) box.select(); else box.setSelectionRange(box.value.length, box.value.length); } }, 0);
    text = [box, h("span", { class: "row editrow" }, h("span", { class: "sp" }), kbd("Esc"), h("span", { class: "help", text: "cancel" }), kbd("↵"), h("span", { class: "help", text: "save" }))];
  }
  const editing = S.noteEdit === n.id;
  const more = open && !editing ? h("div", { class: "rw-more" },
    h("span", { class: "anc" }, ic(anchorIcon(a)), h("span", { text: a.label + (a.quote ? ` · “${a.quote}”` : "") })),
    n.outdated ? h("span", { class: "why" }, ic("warning"), h("span", { text: n.outdated })) : null,
    h("span", { class: "by", text: `${n.who} · version ${n.version} · ${clock(n.created)}` })) : null;
  const go = () => {
    const shut = open && (sel || n.outdated);
    if (n.outdated || !anchorValid(a)) { S.sel = null; S.openRow = shut ? null : n.id; keepFocus(() => { renderRight(); renderTimeline(); renderTranscript(); renderStageOverlay(); }); return; }
    select({ ...a, label: undefined });
    S.openRow = shut ? null : n.id;
    keepFocus(renderRight);
  };
  return rowEl({ lead: h("span", { class: "nno" + (pinned ? "" : " off"), text: String(noteNo(n)) }), time: t == null ? "" : tc(t), text, st, acts: editing ? [] : acts, more,
    cls: "note" + (sel ? " sel" : "") + (open ? " open" : "") + (n.outdated ? " old" : "") + (closed ? " closed" : "") + (editing ? " editing" : ""), go: editing ? null : go, pressed: editing ? null : sel,
    label: `Note ${noteNo(n)}${t == null ? "" : " at " + tc(t)}: ${n.text}. ${n.outdated ? "Outdated" : n.state === "proposed" ? "In the waiting change" : n.state}.`, data: { note: n.id }, fk: "nt:" + n.id });
}
async function setNote(id, state) {
  try { const r = await api("/api/notes/state", { id, state }); setData(r.state); } catch (e) { fail(e); }
}
const chipKids = (target) => (target ? [ic(anchorIcon(target)), anchorLabel(target)] : ["No target"]);
function composerBox() {
  const a = S.sel;
  const fallback = () => { const c = shotAt(S.t); return c ? { kind: "shot", item: c.id } : null; };
  const send = async () => {
    const text = composer.value.trim();
    if (sending) return;
    if (!text) { composer.focus(); return; }
    const target = S.sel || fallback();                 // resolved now, not when the box was drawn
    if (!target) { toast("Pick what the note is about first", { icon: "info" }); return; }
    sending = true; add.classList.add("is-pending");
    try {
      const r = await api("/api/notes", { anchor: target, text, rev: S.tl.revision });
      composer.value = ""; S.sel = null; setData(r.state); toast("Note added", { ok: true }); composer.focus();
    } catch (e) { fail(e); add.classList.remove("is-pending"); }
    sending = false;
  };
  const add = btn("b-p", "Add note", send, { title: "Add note (⌘↵)", data: { fk: "add" } });
  const sync = () => {
    const off = !composer.value.trim();
    add.classList.toggle("is-off", off); add.setAttribute("aria-disabled", String(off));
    box.classList.toggle("open", !off || !!a || document.activeElement === composer);
    composer.style.height = "auto"; composer.style.height = Math.min(120, composer.scrollHeight) + "px";
  };
  composer.oninput = () => sync();
  composer.onkeydown = (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.repeat) { e.preventDefault(); send(); } if (e.key === "Escape") { e.stopPropagation(); composer.blur(); } };
  composer.onfocus = () => { box.classList.add("foc"); sync(); };
  composer.onblur = () => { box.classList.remove("foc"); setTimeout(sync, 150); };
  const canFix = canEdit() && a && (a.kind === "caption" || (a.kind === "shot" && S.tl.tracks.some((t) => isPic(t) && t.id !== "broll" && t.clips.some((c) => c.id === a.item))));
  const fix = canFix ? h("button", { type: "button", class: "b b-q", title: a.kind === "caption" ? "Fix the words yourself" : "Change where this shot ends yourself", data: { fk: "fix" }, on: { click: () => {
    if (a.kind === "caption") { if (innerWidth < 1100) { S.tab = "transcript"; renderRight(); } startEdit(a.caption); }
    else if (ui.trimHandle) { ui.trimHandle.focus(); toast("Drag the clip's end to trim", { icon: "scissors" }); }
  } } }, ic("pencil-simple"), "Fix it myself") : h("span", { class: "help", text: S.data.proposal || a ? "" : "Select a caption or a shot to fix it yourself." });
  const def = a ? null : fallback();
  const chip = h("span", { class: "bd " + (a ? "bd-pick" : ""), title: a ? "The note will be attached to this" : "Nothing is selected, so the note goes on the shot at the playhead" }, chipKids(a || def));
  ui.defChip = a ? null : chip;
  const box = h("div", { class: "cmp" },
    h("div", { class: "row cmp-top" }, chip, h("span", { class: "sp" }), a ? h("button", { type: "button", class: "b b-i xs", "aria-label": "Clear the target", title: "Clear the target (Esc)", data: { fk: "clear" }, on: { click: () => select(null) } }, ic("x")) : null),
    composer,
    h("div", { class: "row cmp-actions" }, fix, h("span", { class: "sp" }), h("span", { class: "keys-hint", "aria-hidden": "true" }, kbd("⌘"), kbd("↵")), add));
  sync();
  return box;
}
function changesList() {
  const p = S.data.proposal, old = viewingOld(), pend = old ? [] : S.pending;
  const kids = [];
  // 1. what you changed here and have not sent
  const order = [...pend.keys()].sort((x, y) => (pend[x].kind === "style") - (pend[y].kind === "style") || (pend[x].at || 0) - (pend[y].at || 0));     // by time, the style last
  for (const i of order) {
    const c = pend[i];
    kids.push(rowEl({ lead: ic(c.kind === "caption" ? "closed-captioning" : c.kind === "trim" ? "scissors" : "text-aa"), time: c.kind === "style" ? "" : tc(c.kind === "trim" ? c.out : c.at || 0),
      text: c.kind === "caption" ? [h("s", { text: c.was }), " ", h("b", { text: c.text })] : c.kind === "trim" ? `Clip ends at ${tc(c.out)} (was ${tc(c.was)})` : ["Caption style: ", h("s", { text: c.wasName }), " ", h("b", { text: c.name })],
      st: stBadge("", "Not sent"), acts: [rowAct("x", "Take this change back", () => dropPending(i), "pend:" + i)], cls: "pend",
      go: c.kind === "style" ? null : () => seek(c.kind === "trim" ? Math.max(0, Math.min(c.out, c.was) - 0.5) : (c.at || 0) + 2 / S.tl.fps, false), label: `${c.label}, not in the preview yet`, fk: "pendgo:" + i }));
  }
  if (pend.length) kids.push(h("div", { class: "pendft" },
    h("button", { type: "button", class: "b b-g", title: p ? "Adds them to the change that is waiting: one render" : "One new version, with one render, for all of them", data: { fk: "upd2" }, on: { click: updatePreview } }, ic("arrow-clockwise"), "Update preview"),
    btn("b-q", "Discard all", () => { setPending([]); renderAll(); }, { data: { fk: "pend:clear" } })));
  // 2. the change that waits for your answer
  if (p) kids.push(rowEl({ lead: ic("git-diff"), time: "", text: curly(p.summary), st: p.new.video ? stBadge("bd-wait", "Waiting") : h("span", { class: "bd rw-st" }, loader(12), "Rendering"),
    acts: [rowAct("columns", "Compare", () => { S.view = "compare"; renderAll(); }, "cmp")], cls: "wait", go: () => { S.view = "compare"; renderAll(); }, label: `Waiting for your answer: ${p.summary}`, fk: "waitgo" }));
  // B6: what the agent's own reading of the brief added (never a product, an end line or a claim: those are yours)
  if (p && (p.agent_reading || []).length) kids.push(h("div", { class: "ask quiet", role: "note" },
    h("span", { class: "by", text: `Built on ${plainWho(p.who)}'s own reading of the brief` }),
    h("span", { class: "ntx", text: p.agent_reading.map((x) => `${x.field}: ${typeof x.value === "object" ? JSON.stringify(x.value) : x.value}`).join(" · ") })));
  // B6: the waiting change was built while an answer an agent passed on from chat is not confirmed by you: say so before you accept
  for (const q of (p && p.relayed_answers) || []) kids.push(h("div", { class: "ask", role: "note" },
    h("span", { class: "by", text: `Built on an answer relayed by ${plainWho(q.by)}, not confirmed by you` }),
    h("span", { class: "ntx", text: `${curly(q.question)} ${curly(q.answer)}` }),
    h("div", { class: "row" }, btn("b-p", "Confirm", (e) => reply(e.currentTarget, "/api/question/relayed", { id: q.id, action: "confirm", answer: q.answer }, "Answer confirmed"), { data: { fk: "cr:yes:" + q.id } }),
      btn("b-g", "Not my answer", (e) => reply(e.currentTarget, "/api/question/relayed", { id: q.id, action: "reopen" }, "Question open again"), { data: { fk: "cr:no:" + q.id } }))));
  // 3. your notes that still need something
  const isLive = (n) => n.state === "open" || n.state === "proposed";
  const byNo = (x, y) => noteNo(x) - noteNo(y);
  for (const n of S.data.notes.filter(isLive).sort(byNo)) kids.push(noteRow(n));
  // 4. what is finished, folded away until asked for (the reader's choice is remembered): closed notes, then versions
  const closedNotes = S.data.notes.filter((x) => !isLive(x)).sort(byNo), vers = S.data.versions.filter((v) => v.kind !== "proposed" && v.kind !== "rejected");
  const fold = (id, label, n, rows) => {
    if (!n) return;
    const open = !!S.sections[id];
    kids.push(h("button", { type: "button", class: "rw-sec", "aria-expanded": String(open), data: { fk: "sec:" + id }, on: { click: () => { S.sections = { ...S.sections, [id]: !open }; save("luigi.sections", S.sections); keepFocus(renderRight); } } },
      ic("caret-right"), h("span", { text: label }), h("span", { class: "n", text: String(n) })));
    if (open) kids.push(h("div", { class: "rw-fold enter-s" }, rows()));
  };
  fold("closed", "Closed notes", closedNotes.length, () => closedNotes.map(noteRow));
  fold("versions", "Versions", vers.length, () => vers.map((v) => rowEl({ lead: ic(v.undone ? "arrow-counter-clockwise" : "check"), time: `v${v.label}`, text: curly(v.summary), st: v.undone ? stBadge("", "Undone", "arrow-counter-clockwise") : stBadge("", "Applied", "check"), cls: "applied closed",
    go: () => { S.versions = true; renderHeader(header); renderRight(); }, label: `Version ${v.label}: ${v.summary}. ${v.undone ? "Undone" : "Applied"}.`, fk: "ap:" + v.rev })));
  if (!kids.length) return h("div", { class: "scroll" }, h("div", { class: "empty" }, ic("note-pencil"), h("b", { text: "Nothing here yet" }), h("span", {}, "Double click a caption to change its words, drag the end of a clip, or pick a caption style. To leave a note instead, pick what it is about and press ", kbd("N"), ".")));
  for (const el of [...kids.flat(), ...kids.flat().flatMap((k) => (k.classList && k.classList.contains("rw-fold") ? [...k.children] : []))]) { const id = el.dataset && el.dataset.note; if (id) { el.addEventListener("pointerenter", () => hot(id, true)); el.addEventListener("pointerleave", () => hot(id, false)); } }
  return h("div", { class: "scroll rws", data: { sk: "changes" } }, kids);
}
// ---------- agents (B4): what they ask for, what is allowed, what they and you have done
let agentsSig = null, agentsBusy = false;
async function loadAgents() {
  if (agentsBusy) return;
  agentsBusy = true;
  const sig = S.data.sig;
  try { S.agents = await api("/api/agents"); agentsSig = sig; } catch (e) { /* the next poll asks again */ }
  agentsBusy = false;
  if (S.tab === "agents" && !S.versions && S.view === "review") keepFocus(renderRight);
}
// the log is written for machines: say who and what without request numbers
const plainWho = (w) => (/^person\b/i.test(w) ? "You" : w === "claude-code" ? "Claude Code" : w);
const plainWhat = (w) => { const t = String(w).replace(/\b[a-z]{2,4}_[0-9A-Z]{8,}\b:?\s*/g, "").trim(); return t.charAt(0).toUpperCase() + t.slice(1); };
function agentsList() {
  if (agentsSig !== S.data.sig) loadAgents();
  const a = S.agents;
  if (!a) return h("div", { class: "scroll" }, h("div", { class: "empty" }, loader(40), h("span", { text: "Reading what the agents have done" })));
  const when = (t) => clock(new Date(t * 1000).toISOString());
  const answer = (el, body, done) => { el.classList.add("is-pending"); api("/api/approval", body).then((r) => { setData(r.state); agentsSig = null; loadAgents(); toast(done, { ok: body.action === "approve" }); }).catch((e) => { el.classList.remove("is-pending"); fail(e); }); };
  const kids = [];
  for (const q of a.pending) {
    const once = h("button", { type: "button", class: "sw", role: "switch", "aria-checked": "true", "aria-label": "Only this change, once", data: { fk: "ag:once:" + q.id } });
    const scope = h("span", { class: "help", text: "Approving allows only this exact change, once." });
    // a look test or a priced call is granted for this exact request only, whatever the switch says (approvals.exact_only)
    if (q.exact_only) { once.setAttribute("aria-disabled", "true"); once.disabled = true; scope.textContent = "Approving allows only this exact request, once. A look test or a paid call is never covered by the 12 hour routine choice."; }
    else once.addEventListener("click", () => { const on = once.getAttribute("aria-checked") !== "true"; once.setAttribute("aria-checked", String(on)); scope.textContent = on ? "Approving allows only this exact change, once." : `Approving also allows ${a.routine || "routine local edits and jobs"}, for 12 hours.`; });
    const yes = h("button", { type: "button", class: "b b-p", data: { fk: "ag:yes:" + q.id } }, ic("check"), "Approve");
    yes.addEventListener("click", () => answer(yes, { id: q.id, action: "approve", exact: once.getAttribute("aria-checked") === "true", max_spend_usd: q.max_spend_usd }, "Approved"));
    const no = btn("b-g", "Decline", (e) => answer(e.currentTarget, { id: q.id, action: "decline" }, "Declined"), { data: { fk: "ag:no:" + q.id } });
    kids.push(h("div", { class: "ask" },
      h("span", { class: "by", text: `${plainWho(q.requested_by)} asks · ${when(q.created)}` }),
      h("span", { class: "ntx", text: curly(q.summary) }),
      // B6.5: a photo Luigi does not know as the product; approving confirms it, so the check stands on its own (4 Dec 2026)
      ...((q.plan && q.plan.confirm) || []).map((t, i) => { const aid = ((q.plan.confirm_assets) || [])[i]; return h("div", { class: "row warnline confirm" }, aid ? h("img", { class: "cth", src: media(`/thumb/${aid}/0.jpg`), alt: "", loading: "lazy", decoding: "async" }) : null, ic("warning"), h("span", { text: curly(t) })); }),
      h("dl", { class: "kv" }, h("dt", { text: "It would" }), h("dd", { text: [...new Set(q.ops.map((o) => ({ caption: "change captions", captions: "change captions", item: "move, trim or swap clips", title: "change on-screen text", motion: "change graphics", effect: "change effects", sound: "change the sound", sfx: "change sound effects", asset: "add or remove footage", project: "change the project's details", recipe: "change the recipe", deliverable: "change what is delivered", constraint: "change what is protected", timeline: "move things in time" }[o.split(".")[0]] || o.replace(".", " ").replace(/_/g, " ")))), ...q.jobs.map((j) => ({ small_fix: "apply small fixes directly, without asking each time", watch: "send frames to a paid model", frames: "show frames to the agent" }[j] || `run a ${j}`))].join(", ") || "change nothing" }),
        h("dt", { text: "Data" }), h("dd", { text: q.data_flow === "local" ? "Stays on this Mac" : q.data_flow }),
        h("dt", { text: "Cost" }), h("dd", { text: (Number(q.expected_usd || 0) === 0 ? "Nothing, it runs on this Mac" : `About USD ${Number(q.expected_usd).toFixed(2)}`) + (q.max_spend_usd ? ` · limit USD ${Number(q.max_spend_usd).toFixed(2)}` : "") })),
      h("div", { class: "row" }, once, h("span", { text: "Only this change, once" })), scope,
      a.can_approve ? null : h("span", { class: "help warnline", text: "This window was not opened from the one-time link, so your answer will be logged as not confirmed by a person. Start luigi review again to answer with a confirmed session." }),
      h("div", { class: "row" }, yes, no)));
  }
  // B6: editorial questions only a person answers. One press records the answer; the agent reads it on its next step.
  const reply = (el, path, body, done) => { el.classList.add("is-pending"); api(path, body).then(() => { agentsSig = null; loadAgents(); toast(done, { ok: true }); }).catch((e) => { el.classList.remove("is-pending"); fail(e); }); };
  for (const q of a.questions || []) kids.push(h("div", { class: "ask" },
    h("span", { class: "by", text: `Luigi asks · ${when(q.created)}` }),
    h("span", { class: "ntx", text: curly(q.question) }),
    q.note ? h("span", { class: "help", text: curly(q.note) }) : null,
    h("div", { class: "row wrap" }, q.options.map((o, i) => btn("b-g", curly(o), (e) => reply(e.currentTarget, "/api/question", { id: q.id, choice: o }, "Answer recorded"), { data: { fk: `q:${q.id}:${i}` } })))));
  // an answer an agent says you gave in chat: it stays here, marked, until you confirm it or take it back
  for (const q of a.relayed || []) kids.push(h("div", { class: "ask" },
    h("span", { class: "by", text: `Relayed by ${plainWho(q.by)}, not confirmed by you · ${when(q.answered)}` }),
    h("span", { class: "ntx", text: curly(q.question) }),
    h("span", { class: "ntx" }, h("b", { text: curly(q.answer) })),
    h("span", { class: "help", text: "The agent recorded this as your answer. Confirm it if it is; take it back to open the question again." }),
    h("div", { class: "row" }, btn("b-p", "Confirm", (e) => reply(e.currentTarget, "/api/question/relayed", { id: q.id, action: "confirm", answer: q.answer }, "Answer confirmed"), { data: { fk: "qr:yes:" + q.id } }),
      btn("b-g", "Not my answer", (e) => reply(e.currentTarget, "/api/question/relayed", { id: q.id, action: "reopen" }, "Question open again"), { data: { fk: "qr:no:" + q.id } }))));
  // an agent asks for a higher spend limit for paid steps: only you grant it
  const sp = a.spend;
  if (sp && sp.pending_request) kids.push(h("div", { class: "ask" },
    h("span", { class: "by", text: `${plainWho(String(sp.pending_request.requested_by).replace(/^agent:/, ""))} asks for more spend` }),
    h("span", { class: "ntx", text: `USD ${Number(sp.pending_request.amount_usd).toFixed(2)} more. ${curly(sp.pending_request.reason)}` }),
    h("span", { class: "help", text: `This project's limit for paid steps is USD ${Number(sp.limit_usd).toFixed(2)}; USD ${Number(sp.spent_usd).toFixed(2)} is used.` }),
    h("div", { class: "row" }, btn("b-p", "Grant", (e) => reply(e.currentTarget, "/api/spend/decide", { id: sp.pending_request.id, action: "grant", amount_usd: sp.pending_request.amount_usd }, "Spend limit raised"), { data: { fk: "sp:yes" } }),
      btn("b-g", "Refuse", (e) => reply(e.currentTarget, "/api/spend/decide", { id: sp.pending_request.id, action: "refuse" }, "Request refused"), { data: { fk: "sp:no" } }))));
  if (sp && (sp.limit_usd > 0 || sp.entries.length)) kids.push(h("div", { class: "ask quiet" },
    h("span", { class: "by", text: "Paid steps in this project" }),
    h("span", { class: "ntx", text: `USD ${Number(sp.spent_usd).toFixed(2)} used of USD ${Number(sp.limit_usd).toFixed(2)}` }),
    sp.entries.map((x) => h("small", { text: `${x.provider}${x.model ? " (" + x.model + ")" : ""}: ${x.what}, ${x.state === "settled" ? "USD " + Number(x.usd).toFixed(4) : x.state}` }))));
  // a preference an agent suggests for more than this project: nothing changes until you save it
  for (const p of a.suggested || []) kids.push(h("div", { class: "ask" },
    h("span", { class: "by", text: `${plainWho(String(p.by).replace(/^agent:/, ""))} suggests · for ${{ brand: "this brand", user: "every project" }[p.scope] || p.scope}` }),
    h("span", { class: "ntx", text: `${p.words.charAt(0).toUpperCase() + p.words.slice(1)}: ${typeof p.value === "object" ? JSON.stringify(p.value) : p.value}` }),
    h("span", { class: "help", text: "Saving it changes the next cut of other projects too. It is not in force until you save it." }),
    h("div", { class: "row" }, btn("b-p", "Save", (e) => reply(e.currentTarget, "/api/preference/decide", { id: p.id, action: "save" }, "Preference saved"), { data: { fk: "ps:yes:" + p.id } }),
      btn("b-g", "Discard", (e) => reply(e.currentTarget, "/api/preference/decide", { id: p.id, action: "discard" }, "Suggestion discarded"), { data: { fk: "ps:no:" + p.id } }))));
  for (const g of a.active) kids.push(h("div", { class: "ask quiet" },
    h("span", { class: "by", text: `In force for ${g.requested_by}${g.exact ? " · one change" : ""}` }), h("span", { class: "ntx", text: curly(g.summary) }),
    h("div", { class: "row" }, h("span", { class: "sp" }), btn("b-g", "Revoke", (e) => answer(e.currentTarget, { id: g.id, action: "revoke" }, "Revoked"), { data: { fk: "ag:rev:" + g.id } }))));
  if ((a.preferences || []).length) {
    kids.push(h("div", { class: "pendhd" }, h("b", { text: "Saved preferences" }), h("span", { class: "help", text: "Used for the next cut. An exception is a one-off and is never reused." })));
    for (const p of a.preferences) kids.push(h("div", { class: "ask quiet" },
      h("span", { class: "by", text: `${p.kind === "exception" ? "One-off exception" : "Preference"} · ${{ project: "this project", brand: "this brand", user: "every project" }[p.scope] || p.scope}` }),
      h("span", { class: "ntx", text: `${p.words.charAt(0).toUpperCase() + p.words.slice(1)}: ${typeof p.value === "object" ? JSON.stringify(p.value) : p.value}` }),
      h("div", { class: "row" }, h("span", { class: "sp" }), btn("b-g", "Reset", (e) => reply(e.currentTarget, "/api/preference/reset", { id: p.id }, "Preference reset"), { data: { fk: "pf:" + p.id } }))));
  }
  if (!a.pending.length && !a.active.length && !a.calls.length && !(a.questions || []).length && !(a.relayed || []).length && !(a.suggested || []).length) kids.push(h("div", { class: "empty" }, ic("cpu"), h("b", { text: "No agents have worked on this yet" }), h("span", { text: "When Claude Code, Codex or another agent connected to Luigi asks to change this project, its request shows here for you to approve or decline. Everything it does, and everything you do, is listed below it." })));
  if (a.calls.length) {
    kids.push(h("div", { class: "pendhd" }, h("b", { text: "Activity" }), h("span", { class: "help", text: "Newest first. Agents and you, in one list." })));
    for (const c of a.calls) kids.push(h("div", { class: "act" + (c.ok ? "" : " bad") },
      h("span", { class: "by", text: `${plainWho(c.who)} · ${when(c.t)}${c.count > 1 ? ` · ${c.count} times` : ""}` }),
      h("span", { class: "ntx" }, c.ok ? null : ic("warning-circle"), `${plainWhat(c.what)}${c.ok ? "" : ": refused" + (c.why ? ` (${c.why})` : "")}`),
      c.detail ? h("small", { text: curly(c.detail) }) : null));
  }
  return h("div", { class: "scroll", data: { sk: "agents" } }, kids);
}
function renderRight() {
  const host = ui.right;
  if (!host) return;
  if (S.versions) { const kids = versionsPane(); host.replaceChildren(...kids); enter(kids[kids.length - 1], "versions", "right"); return; }
  const narrow = innerWidth < 1100;
  if (S.tab !== "agents" && !(narrow && S.tab === "transcript")) S.tab = "changes";
  const todo = (viewingOld() ? 0 : S.pending.length) + (S.data.proposal ? 1 : 0) + S.data.notes.filter((n) => n.state === "open").length;
  const tabs = [["changes", "Changes", todo], ["agents", "Agents", S.data.asks || 0]];
  if (narrow) tabs.unshift(["transcript", "Transcript", 0]);
  const pick = (id) => { S.tab = id; renderRight(); const el = document.getElementById("tab-" + id); el && el.focus(); };
  const tabEls = tabs.map(([id, label, n], i) => h("button", { type: "button", role: "tab", id: "tab-" + id, "aria-label": n ? `${label}, ${n}${id === "changes" ? " to deal with" : id === "agents" ? " waiting for your answer" : ""}` : null, "aria-selected": String(S.tab === id), "aria-controls": "tabpanel", tabindex: S.tab === id ? "0" : "-1",
    on: { click: () => pick(id), keydown: (e) => {
      const j = e.key === "ArrowRight" ? (i + 1) % tabs.length : e.key === "ArrowLeft" ? (i - 1 + tabs.length) % tabs.length : e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : -1;
      if (j >= 0) { e.preventDefault(); e.stopPropagation(); pick(tabs[j][0]); }
    } } }, label, n ? h("span", { class: "n", text: String(n), "aria-hidden": "true" }) : null));
  let body;
  if (S.tab === "transcript") { ui.transcript = h("div", { class: "scroll tr", data: { sk: "tr" } }); body = [ui.transcript]; }
  else if (S.tab === "agents") body = [agentsList()];
  else body = [changesList(), viewingOld() ? h("div", { class: "cmp ro" }, h("span", { class: "help", text: `You are looking at version ${S.tl.version}. Go back to version ${S.data.project.version} to add notes.` })) : composerBox()];
  const panel = enter(h("div", { class: "tabpanel", id: "tabpanel", role: "tabpanel", "aria-labelledby": "tab-" + S.tab }, body), S.tab, "right");
  host.replaceChildren(h("div", { class: "tabs", role: "tablist", "aria-label": "Review" }, tabEls), panel);
  if (S.tab === "transcript") renderTranscript();
}

// ---------- timeline
// Waveforms: every clip of a track is drawn against the track's loudest moment, so a quiet clip looks quiet.
const peaksBad = new Map();          // the same key -> how often it failed, and when
const peaksWait = new Map();         // the same key -> the request in flight
const peaksCache = new Map();        // id@revision@n -> peaks, or null while loading or when there are none
const trackWaves = new Map();        // track id -> [{el, peaks}] for the timeline on screen
function drawTrack(trId) {
  const list = (trackWaves.get(trId) || []).filter((w) => w.el.isConnected && w.peaks);
  const all = list.flatMap((w) => w.peaks).sort((x, y) => x - y);
  const top = Math.max(0.05, all.length ? all[Math.floor(all.length * 0.95)] : 0);   // the 95th percentile: one loud click does not flatten the speech
  for (const w of list) {
    const n = w.peaks.length;
    let d = "";
    for (let i = 0; i < n; i++) { const v = Math.min(9.2, (w.peaks[i] / top) * 9.2); if (v >= 0.35) d += `M${i + 0.5} ${(10 - v).toFixed(1)}V${(10 + v).toFixed(1)}`; }
    const t = document.createElement("template");
    t.innerHTML = `<svg xmlns="http://www.w3.org/2000/svg" class="wf" viewBox="0 0 ${n} 20" preserveAspectRatio="none" aria-hidden="true"><path d="${d}" fill="none" stroke="currentColor" stroke-width="1.4" vector-effect="non-scaling-stroke"/></svg>`;
    const old = w.el.querySelector(".wf");
    if (old) old.replaceWith(t.content.firstChild); else w.el.prepend(t.content.firstChild);
  }
}
function loadPeaks(trId, el, c) {
  const px = Math.max(20, ((c.b - c.a) / S.tl.duration) * (ui.tlHostW - HD() - END) * S.zoom);
  const n = [60, 120, 240, 480, 960, 2400].find((x) => x >= px / 3) || 2400;
  const key = `${c.id}@${S.tl.revision}@${n}`;
  let have = peaksCache.get(key) || null;
  if (!have) for (const r of [60, 120, 240, 480, 960, 2400]) { const p = peaksCache.get(`${c.id}@${S.tl.revision}@${r}`); if (p) have = p; }   // a coarser one already here: show it until the finer one arrives
  const slot = { el, peaks: have };
  trackWaves.get(trId).push(slot);
  if (peaksCache.get(key)) return;
  const bad = peaksBad.get(key);
  if (bad && (bad.n >= 3 || Date.now() - bad.at < 30000)) return;
  if (!peaksWait.has(key)) {
    const req = api(`/api/peaks?item=${encodeURIComponent(c.id)}&rev=${S.tl.revision}&n=${n}`).then((p) => { peaksCache.set(key, p); return p; });
    peaksWait.set(key, req);
    req.then(() => peaksBad.delete(key), () => peaksBad.set(key, { n: ((peaksBad.get(key) || {}).n || 0) + 1, at: Date.now() })).then(() => peaksWait.delete(key));   // a failed request waits 30 s, three tries at most
  }
  // every draw that asked while the request was out gets the answer, not only the first
  peaksWait.get(key).then((p) => { slot.peaks = p; if ((trackWaves.get(trId) || []).includes(slot)) drawTrack(trId); }).catch(() => {});
}
const pct = (t) => (t / S.tl.duration) * 100 + "%";
const timeAtX = (clientX) => { const r = ui.tlg.getBoundingClientRect(); return Math.max(0, Math.min(S.tl.duration, ((clientX - r.left - HD()) / (ui.laneW || 1)) * S.tl.duration)); };
// What the per-frame update needs to know about the ruler, measured once per layout: where each label sits, how wide
// the playhead's readout is, and which part of a zoomed timeline is in view.
function measureRuler() {
  if (!ui.tlg || !ui.rulRow) return;
  const base = ui.tlg.getBoundingClientRect().left, sc = ui.tlscroll;
  ui.rulLabels = [...ui.rulRow.querySelectorAll(".tick span")].map((el) => { el.classList.remove("under"); const r = el.getBoundingClientRect(); return { el, x0: r.left - base, x1: r.right - base, hid: false }; });
  ui.chipW = ui.phT ? ui.phT.offsetWidth : 56;
  ui.vis = sc ? [sc.scrollLeft, sc.scrollLeft + sc.clientWidth] : [0, 1e9];
  ui.phFlip = null;
}
function slide(el, before) {          // a panel that grew or shrank: its height follows, quicker on the way in than out
  const after = el.offsetHeight;
  if (reduced() || !el.animate || Math.abs(before - after) < 2) return;
  el.style.overflow = "hidden";
  const a = el.animate([{ height: before + "px" }, { height: after + "px" }], { duration: after > before ? 220 : 160, easing: "cubic-bezier(.22,1,.36,1)" });
  a.onfinish = a.oncancel = () => { el.style.overflow = ""; };
}
function clipEl(tr, c) {
  const isSel = S.sel && ((S.sel.kind === "shot" && S.sel.item === c.id && isPic(tr)) || (S.sel.kind === "caption" && S.sel.caption === c.id && tr.id === "captions"));
  const cls = isPic(tr) ? "vid" : tr.id.startsWith("a:") ? "aud" : { captions: "cap", text: "ttl", graphics: "gfx", voice: "aud", music: "aud mus", sfx: "sfx" }[tr.id];
  const pendCap = tr.id === "captions" && !viewingOld() ? pendFor("caption", c.id) : null;
  const pendTrim = isPic(tr) && !viewingOld() ? pendFor("trim", c.id) : null;
  const label = isPic(tr) ? `${shotName(c)}, ${tc(c.a)} to ${tc(c.b)}` : `${tr.name}: ${c.text || c.label || ""}, ${tc(c.a)} to ${tc(c.b)}`;
  const tip = tr.id === "captions" || tr.id === "text" ? c.text : c.mix || tr.id === "sfx" ? `${c.text || c.label} · added by the mix` : null;
  const el = h("button", { type: "button", class: `clip ${cls}${isSel ? " sel" : ""}${c.mix ? " mix" : ""}${pendCap || pendTrim ? " unsent" : ""}`, "aria-label": label + (c.mix ? ", added by the mix" : ""), title: tip, "aria-pressed": isPic(tr) || tr.id === "captions" ? String(!!isSel) : null,
    style: { left: pct(Math.min(c.a, S.tl.duration)), width: pct(Math.max(0, Math.min(c.b, S.tl.duration) - c.a)) }, data: { id: c.id, fk: `clip:${tr.id}:${c.id}` } });
  if (cls === "vid") {
    // a calm block, as an editing app draws it: one small picture at the head of the clip, then its name
    const th = h("img", { class: "th2", src: media(`/thumb/${c.asset}/${c.frame}.jpg`), alt: "", loading: "lazy", decoding: "async", draggable: "false" });
    const name = c.label ? c.label.charAt(0).toUpperCase() + c.label.slice(1) : c.source || "";
    el.append(th, h("span", { class: "tx", text: name }));
  } else if (cls.startsWith("aud")) {
    loadPeaks(tr.id, el, c);
    if (tr.id === "music") el.append(h("span", { class: "tx over", text: c.label }));
  } else if (tr.id === "sfx") el.append(ic("waveform"), h("span", { class: "tx", text: c.text || "" }));
  else if (tr.id === "text") el.append(ic("text-t"), h("span", { class: "tx", text: c.text }));
  else el.append(h("span", { class: "tx", text: pendCap ? pendCap.text : c.text }));
  if (tr.id === "captions" && canEdit()) el.addEventListener("dblclick", (e) => { e.preventDefault(); startEdit(c.id); });    // change the words where you see them
  if (c.protected) el.append(h("span", { class: "lockpin", title: "Protected: Luigi will not change this" }, ic("lock-simple")));
  el.addEventListener("click", (e) => {
    const at = e.detail ? timeAtX(e.clientX) : null;               // a pointer click lands where the hover line is; the keyboard lands on the clip's start
    if (isPic(tr)) select({ kind: "shot", item: c.id }, at == null);
    else if (tr.id === "captions") select({ kind: "caption", caption: c.id }, at == null);
    else { seek(at == null ? c.a : at, false); return; }
    if (at != null) seek(at, false);
  });
  return el;
}
function trimHandle(lane, c) {
  const room = Math.max(0, Math.min(1.5, c.room == null ? 1.5 : c.room));   // how much later it can end: what the source still has, at most 1.5 s per move
  // a sibling of the clip, not a child: a slider inside a button would be hidden from assistive tech
  const hd = h("span", { class: "hdl", role: "slider", tabindex: "0", "aria-label": `End of ${shotName(c)}`, "aria-valuemin": (c.a + 0.2).toFixed(1), "aria-valuemax": (c.b + room).toFixed(1), "aria-valuenow": c.b.toFixed(1), "aria-valuetext": `Ends ${tc(c.b)}`, "aria-roledescription": "trim handle", "aria-description": "Arrow keys move the end. Enter applies. Escape resets.", title: "Drag to change where this shot ends", data: { fk: "trim" } });
  const cut = h("i", { class: "cutoff" });
  const tip = h("span", { class: "tip trimtip", hidden: true });
  lane.append(cut, hd, tip);
  ui.trimHandle = hd;
  const pendT = pendFor("trim", c.id);
  let out = pendT ? pendT.out : c.b, drag = null, busy = false;
  const show = () => {
    hd.style.left = pct(out);
    cut.style.left = pct(Math.min(out, c.b)); cut.style.width = pct(Math.abs(c.b - out));
    cut.classList.toggle("grow", out > c.b + 0.001);
    tip.hidden = Math.abs(out - c.b) < 0.001;
    tip.replaceChildren(`Ends ${tc(out)}`, h("span", { class: "was", text: room < 1.5 && out >= c.b + room - 0.001 && out > c.b ? "end of the source clip" : `was ${tc(c.b)}` }));
    tip.style.left = pct(out);
    hd.setAttribute("aria-valuenow", out.toFixed(1)); hd.setAttribute("aria-valuetext", `Ends ${tc(out)}, was ${tc(c.b)}`);
  };
  const clamp = (v) => Math.round(Math.max(c.a + 0.2, Math.min(c.b + room, v)) * S.tl.fps) / S.tl.fps;
  const commit = async () => {
    if (busy) return;
    if (Math.abs(out - c.b) < 0.04) { out = c.b; show(); if (pendT) { setPending(S.pending.filter((p) => p !== pendT)); renderAll(); } return; }
    busy = true; hd.classList.add("busy");
    try { await addPending({ kind: "trim", id: c.id, out, was: c.b, at: c.a, label: `Clip at ${tc(c.a)}`, notes: openNotesFor(c.id) }); }
    catch (e) { fail(e); out = pendT ? pendT.out : c.b; show(); hd.classList.remove("busy"); busy = false; }
  };
  hd.addEventListener("pointerdown", (e) => { if (e.button !== 0 || e.ctrlKey) return; e.stopPropagation(); e.preventDefault(); hd.setPointerCapture(e.pointerId); hd.focus(); drag = { x: e.clientX, out }; hold(true); });
  hd.addEventListener("pointermove", (e) => { if (!drag) return; out = clamp(drag.out + ((e.clientX - drag.x) / ui.laneW) * S.tl.duration); show(); });
  hd.addEventListener("pointerup", () => { if (!drag) return; drag = null; commit().then(() => hold(false)); });
  for (const ev of ["pointercancel", "lostpointercapture"]) hd.addEventListener(ev, () => { if (!drag) return; drag = null; out = c.b; show(); hold(false); });
  hd.addEventListener("keydown", (e) => {
    const step = e.shiftKey ? 0.5 : 0.1;
    const keys = { ArrowLeft: out - step, ArrowRight: out + step, Home: c.a + 0.2, End: c.b + room, PageDown: out - 1, PageUp: out + 1 };
    if (e.key in keys) { e.preventDefault(); e.stopPropagation(); out = clamp(keys[e.key]); show(); }
    else if (e.key === "Enter" && !e.repeat) { e.preventDefault(); e.stopPropagation(); commit(); }
    else if (e.key === " ") { e.preventDefault(); e.stopPropagation(); }
    else if (e.key === "Escape" && Math.abs(out - c.b) > 0.001) { e.stopPropagation(); out = c.b; show(); }
  });
  show();
}
function rulerLane() {
  const d = S.tl.duration;
  const lane = h("div", { class: "lane" });
  const px = ((ui.tlHostW || 1000) - HD() - END) * S.zoom / d;
  const step = [1, 2, 5, 10, 15, 30, 60].find((s) => s * px >= 64) || 60;
  const minor = step === 1 ? (px >= 120 ? 0.5 : 1) : step / (step === 2 ? 2 : 5);
  for (let t = 0; t <= d + 1e-6; t += minor) {
    const major = Math.abs(t / step - Math.round(t / step)) < 1e-6;
    lane.append(h("i", { class: "tick" + (major ? " maj" : ""), style: { left: pct(t) } }, major && (d - t) * px >= 84 ? h("span", { text: `${Math.floor(t / 60)}:${String(Math.round(t) % 60).padStart(2, "0")}` }) : null));
  }
  lane.append(h("i", { class: "tick maj endt", style: { left: "100%" } }, h("span", { text: tc(d) })));
  if (S.sel && S.sel.kind === "range") lane.append(h("div", { class: "rng", style: { left: pct(S.sel.a), width: pct(S.sel.b - S.sel.a) } }));
  if (S.rangeIn != null) lane.append(h("i", { class: "rin", style: { left: pct(S.rangeIn) } }));
  for (const n of S.data.notes) {
    if (n.state !== "open" && n.state !== "proposed") continue;
    const t = n.outdated ? null : anchorTime(n.anchor);
    if (t == null || viewingOld()) continue;
    lane.append(h("button", { type: "button", class: "pin" + (sameTarget(n, S.sel) ? " sel" : ""), style: { left: pct(t) }, "aria-label": `Note ${noteNo(n)} at ${tc(t)}: ${n.text}`, title: `Note ${noteNo(n)}: ${n.text}`, text: String(noteNo(n)), data: { fk: "pin:" + n.id, note: n.id },
      on: { click: (e) => { e.stopPropagation(); if (S.tab !== "changes" || S.versions) { S.tab = "changes"; S.versions = false; renderHeader(header); } select({ ...n.anchor, label: undefined }); S.openRow = n.id; keepFocus(renderRight); const row = document.querySelector(`.rw[data-note="${n.id}"]`); row && row.scrollIntoView({ block: "nearest" }); },
        pointerdown: (e) => e.stopPropagation(), pointerenter: () => hot(n.id, true), pointerleave: () => hot(n.id, false), focus: () => hot(n.id, true), blur: () => hot(n.id, false) } }));
  }
  const live = h("div", { class: "rng live", hidden: true });
  lane.append(live);
  let drag = null;
  const tAt = (e) => { const r = lane.getBoundingClientRect(); return Math.max(0, Math.min(d, ((e.clientX - r.left) / r.width) * d)); };
  lane.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    lane.setPointerCapture(e.pointerId);
    drag = { t0: tAt(e), range: S.tool === "range" || e.shiftKey, moved: false };
    ui.rulDrag = true;
    if (!drag.range) seek(drag.t0, false);
  });
  lane.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const t = tAt(e);
    if (Math.abs(t - drag.t0) * px > 3) drag.moved = true;
    if (!drag.range) { seek(t, false); return; }
    if (drag.moved) {
      live.hidden = false; live.style.left = pct(Math.min(t, drag.t0)); live.style.width = pct(Math.abs(t - drag.t0));
      const cell = ui.rulRow && ui.rulRow.firstChild;          // the same readout a finished range has, while it is being drawn
      if (cell) cell.replaceChildren(h("span", { class: "rsel", text: `${tc(Math.min(t, drag.t0))} to ${tc(Math.max(t, drag.t0))}` }));
    }
  });
  lane.addEventListener("pointercancel", () => { drag = null; ui.rulDrag = false; live.hidden = true; });
  lane.addEventListener("pointerup", (e) => {
    ui.rulDrag = false;
    if (!drag) return;
    const t = tAt(e), g = drag; drag = null; live.hidden = true;
    if (g.range && g.moved && Math.abs(t - g.t0) >= 0.1) setRange(Math.min(t, g.t0), Math.max(t, g.t0));
    else if (g.range) seek(t, false);
  });
  return lane;
}
function setRange(a, b) {
  S.rangeIn = null;
  if (viewingOld()) { toast(`Go back to version ${S.data.project.version} first`, { icon: "info" }); return; }
  select({ kind: "range", a: +a.toFixed(2), b: +b.toFixed(2) }, false);
  seek(a, false);
  focusComposer();
}
let zoomSettle = 0, zoomHeld = false;
// the release is heard on the window: the slider itself may be gone, or the pointer far from it, when the button comes up
for (const ev of ["pointerup", "pointercancel", "blur"]) addEventListener(ev, () => { if (!zoomHeld) return; zoomHeld = false; hold(false); if (S.view === "review" && S.tl) applyZoom(S.zoom); });
function applyZoom(z) {
  // while the slider is being dragged: no rebuild (that would drop the drag); clips are percentages, so only the ruler changes
  S.zoom = Math.max(1, Math.min(6, z));
  ui.tlg.style.width = zoomWidth();
  ui.laneW = laneWidth();
  ui.rulRow.replaceChild(rulerLane(), ui.rulRow.children[1]);
  ui.rulDrag = false;
  measureRuler();
  ui.zoomIn.value = String(S.zoom); ui.zoomIn.style.setProperty("--f", ((S.zoom - 1) / 5) * 100 + "%");
  ui.zoomOut.disabled = S.zoom <= 1; ui.zoomMore.disabled = S.zoom >= 6; ui.fit.disabled = S.zoom === 1;
  markNarrow();
  tick();
  if (ui.ovw) { ui.ovw.hidden = S.zoom <= 1; ui.ovwPlace(); }
  document.documentElement.style.setProperty("--tl-h", tlHost.offsetHeight + "px");      // the overview strip may have come or gone
  clearTimeout(zoomSettle);
  if (!zoomHeld) zoomSettle = setTimeout(() => keepFocus(renderTimeline), 350);   // once the zoom settles, redraw so waveforms get the detail the new width can show
}
function markNarrow() { for (const el of ui.tlg.querySelectorAll(".clip")) el.classList.toggle("narrow", el.offsetWidth < (el.classList.contains("sfx") ? 88 : el.classList.contains("cap") || el.classList.contains("ttl") ? 56 : 44)); }
function renderTimeline() {
  if (held) { held = false; zoomHeld = false; if (waiting) { waiting = false; queueMicrotask(applyState); } }   // the handle being dragged is about to be replaced or hidden: no release will come from it
  if (!S.tl || S.view !== "review") { tlHost.hidden = true; document.documentElement.style.setProperty("--tl-h", "0px"); return; }
  tlHost.hidden = false;
  const m = S.tl;
  ui.trimHandle = null;
  ui.tlHostW = tlHost.clientWidth || innerWidth;
  trackWaves.clear();
  ui.tc = h("span", { text: tc(S.t) });
  ui.play = h("button", { type: "button", class: "playb", data: { fk: "play" } });
  ui.play.addEventListener("click", togglePlay);
  ui.play.disabled = !m.video;
  const noRange = viewingOld();
  const tool = (id, icon, label, key) => h("button", { type: "button", class: noRange && id === "range" ? "is-off" : null, "aria-disabled": noRange && id === "range" ? "true" : null, "aria-pressed": String(S.tool === id && !(noRange && id === "range")), title: noRange && id === "range" ? `Go back to version ${S.data.project.version} to make notes or fixes.` : `${label} (${key})`, data: { fk: "tool:" + id }, on: { click: () => { if (noRange && id === "range") { toast(`Go back to version ${S.data.project.version} first`, { icon: "info" }); return; } S.tool = id; keepFocus(renderTimeline); } } }, ic(icon), h("span", { class: "tl-lab", text: label }));
  ui.zoomIn = h("input", { type: "range", class: "rngin", min: "1", max: "6", step: "0.25", value: String(S.zoom), "aria-label": "Timeline zoom", data: { fk: "zoom" } });
  ui.zoomIn.style.setProperty("--f", ((S.zoom - 1) / 5) * 100 + "%");
  ui.zoomIn.addEventListener("input", () => applyZoom(+ui.zoomIn.value));
  ui.zoomIn.addEventListener("pointerdown", (e) => { if (e.button !== 0) return; zoomHeld = true; hold(true); clearTimeout(zoomSettle); });
  ui.zoomOut = iconBtn("magnifying-glass-minus", "Zoom out", () => applyZoom(S.zoom - 0.5), { disabled: S.zoom <= 1, data: { fk: "zout" } });
  ui.zoomMore = iconBtn("magnifying-glass-plus", "Zoom in", () => applyZoom(S.zoom + 0.5), { disabled: S.zoom >= 6, data: { fk: "zin" } });
  ui.fit = btn("b-q", "Fit", () => applyZoom(1), { title: "Fit the whole video", disabled: S.zoom === 1, data: { fk: "fit" } });
  const bar = h("div", { class: "tlbar" },
    h("div", { class: "l" }, h("div", { class: "seg", role: "group", "aria-label": "Pointer" }, tool("select", "cursor-click", "Select", "1"), tool("range", "arrows-out-line-horizontal", "Mark a range", "2")),
      h("span", { class: "sep gap" }),
      h("button", { type: "button", class: "b b-q", "aria-pressed": String(!S.folded), title: S.folded ? "Show the tracks" : "Fold the tracks into a ruler", data: { fk: "fold" }, on: { click: () => { const before = tlHost.offsetHeight; S.folded = !S.folded; keepFocus(renderTimeline); slide(tlHost, before); } } }, icT("rows", !S.folded), h("span", { class: "tl-lab", text: "Tracks" })),
      (() => {
        const can = live.available(), on = can && !!S.live;
        if (!m.video || !m.lines.length || !styleChanged()) return null;
        return h("button", { type: "button", class: "b b-q" + (can ? "" : " is-off"), "aria-pressed": String(on), "aria-disabled": can ? null : "true", "aria-label": "Edit captions", data: { fk: "live" },
          on: { click: () => {
            if (!can) {                                  // rendered before captions could be kept out of the picture: one render makes them editable
              if (viewingOld() || (S.data.job && S.data.job.live)) toast(viewingOld() ? `Go back to version ${S.data.project.version} first` : "A render is running", { icon: "info" });
              else toast("Render this version again first", { icon: "info", id: "rerender", action: "Render", onAction: () => api("/api/render", { rev: m.revision }).then((r) => setData(r.state), fail) });
              return;
            }
            S.live = !S.live; save("luigi.live", S.live ? "" : "off"); keepFocus(() => { renderMain(); renderTimeline(); });
          } } }, icT("closed-captioning", on), h("span", { class: "tl-lab", text: "Edit captions" }));
      })()),
    h("div", { class: "c" }, iconBtn("skip-back", "Previous clip (J). One frame back: Ctrl or Cmd + ←. Five frames: Shift + ←", () => stepShot(-1), { "aria-label": "Previous clip", data: { fk: "prev" } }), ui.play, iconBtn("skip-forward", "Next clip (L). One frame on: Ctrl or Cmd + →. Five frames: Shift + →", () => stepShot(1), { "aria-label": "Next clip", data: { fk: "next" } }), h("span", { class: "tc" }, ui.tc, h("span", { text: ` / ${tc(m.duration)}` }))),
    h("div", { class: "r" }, ui.zoomOut, ui.zoomIn, ui.zoomMore, ui.fit, h("span", { class: "sep gap" }), iconBtn("key-return", "Keyboard shortcuts (?)", openShortcuts, { "aria-label": "Keyboard shortcuts", data: { fk: "h:keys" } })));
  const rsel = S.sel && S.sel.kind === "range" ? S.sel : null;
  ui.rulRow = h("div", { class: "trk rul" }, h("div", { class: "th" }, rsel ? h("span", { class: "rsel", text: `${tc(rsel.a)} to ${tc(rsel.b)}` }) : null), rulerLane(), h("span"));
  const rows = [ui.rulRow];
  if (!S.folded) for (const tr of m.tracks.filter((t) => t.clips.length)) {       // a track with nothing on it is not drawn
    trackWaves.set(tr.id, []);
    const lane = h("div", { class: "lane" });
    if (rsel) lane.append(h("div", { class: "rng", style: { left: pct(rsel.a), width: pct(rsel.b - rsel.a) } }));
    for (const c of tr.clips) lane.append(clipEl(tr, c));
    if (isPic(tr) && tr.id !== "broll" && canEdit() && S.sel && S.sel.kind === "shot") { const c = tr.clips.find((x) => x.id === S.sel.item); if (c) trimHandle(lane, c); }
    lane.addEventListener("click", (e) => { if (e.target === lane) { const r = lane.getBoundingClientRect(); seek(((e.clientX - r.left) / r.width) * m.duration, false); } });
    rows.push(h("div", { class: "trk" + (tr.id === "video" || tr.id.startsWith("v:") ? " tall" : tr.id === "voice" || tr.id.startsWith("a:") ? " mid" : "") }, h("div", { class: "th", title: innerWidth < 760 ? `${tr.tid} ${tr.name}`.trim() : null }, ic(tr.icon), h("span", { class: "tl-lab", text: tr.name }), /^[VA]\d/.test(tr.tid || "") ? h("span", { class: "tid tl-lab", text: tr.tid }) : null, tr.protected ? h("span", { class: "lock", title: "Protected: Luigi will not change this" }, ic("lock-simple")) : null), lane, h("span")));
  }
  ui.phT = h("b", { text: tc(S.t) });
  ui.playhead = h("div", { class: "playhead" }, ui.phT);
  // the hover line: where a click would put the playhead. Moved with a transform only, from sizes read once on entry.
  const hovT = h("b"), hov = h("div", { class: "hoverline", "aria-hidden": "true" }, hovT);
  let hbox = null, hovOn = false, hovFlip = false;
  const hovOff = () => { if (hovOn) { hovOn = false; hov.classList.remove("on"); } };
  ui.tlg = h("div", { class: "tlg" }, rows, hov, ui.playhead);
  ui.tlg.addEventListener("pointerleave", () => { hbox = null; hovOff(); });
  ui.tlg.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch" || e.buttons || !S.tl) { hovOff(); return; }
    if (!hbox) hbox = { left: ui.tlg.getBoundingClientRect().left, hd: HD() };
    const x = e.clientX - hbox.left;
    if (x < hbox.hd || x > hbox.hd + ui.laneW || (e.target.closest && e.target.closest(".th, .hdl, .pin"))) { hovOff(); return; }
    hov.style.transform = `translateX(${x.toFixed(1)}px)`;
    hovT.textContent = tc(((x - hbox.hd) / (ui.laneW || 1)) * S.tl.duration);
    const flip = x + 60 > ui.vis[1];
    if (flip !== hovFlip) { hovFlip = flip; hov.classList.toggle("flip", flip); }
    if (!hovOn) { hovOn = true; hov.classList.add("on"); }
  });
  ui.tlg.style.setProperty("--hd", HD() + "px");
  ui.tlg.style.width = zoomWidth();
  const keep = tlHost.querySelector(".tlscroll");
  const left = keep ? keep.scrollLeft : 0;
  const scroll = h("div", { class: "tlscroll" }, ui.tlg);
  const natural = () => ui.tlg.offsetHeight;
  const setH = (v, done) => { S.layout.tl = v >= natural() - 4 ? null : v; if (S.layout.tl) scroll.style.setProperty("--tl-user", S.layout.tl + "px"); else scroll.style.removeProperty("--tl-user"); document.documentElement.style.setProperty("--tl-h", tlHost.offsetHeight + "px"); if (done) save("luigi.layout", S.layout); };
  const grip = splitter("y", { label: "Timeline height", dir: -1, min: () => 96, max: natural, get: () => scroll.offsetHeight, set: setH, reset: () => setH(1e6, true) });
  if (S.layout.tl && !S.folded) scroll.style.setProperty("--tl-user", S.layout.tl + "px");
  // where you are in a zoomed timeline: a strip the width of the lanes with the visible part marked; drag it to move
  const thumb = h("i");
  const ovw = h("div", { class: "ovw", hidden: S.zoom <= 1, "aria-hidden": "true" }, thumb);
  const place = () => { hbox = null; ui.vis = [scroll.scrollLeft, scroll.scrollLeft + scroll.clientWidth]; tlHost.classList.toggle("more", scroll.scrollTop + scroll.clientHeight < scroll.scrollHeight - 2); const w = scroll.scrollWidth || 1; thumb.style.left = (scroll.scrollLeft / w) * 100 + "%"; thumb.style.width = Math.min(100, (scroll.clientWidth / w) * 100) + "%"; };
  scroll.addEventListener("scroll", () => { place(); tick(); }, { passive: true });
  const mine = () => { ui.handsOff = performance.now() + 2500; };            // the reader is moving the timeline: leave it where they put it
  for (const ev of ["wheel", "touchmove"]) scroll.addEventListener(ev, mine, { passive: true });
  let grab = null;
  ovw.addEventListener("pointerdown", (e) => { if (e.button !== 0) return; ovw.setPointerCapture(e.pointerId); const r = ovw.getBoundingClientRect(); if (e.target !== thumb) scroll.scrollLeft = ((e.clientX - r.left) / r.width) * scroll.scrollWidth - scroll.clientWidth / 2; grab = { x: e.clientX, left: scroll.scrollLeft, k: scroll.scrollWidth / r.width }; });
  ovw.addEventListener("pointermove", (e) => { if (grab) mine(); if (grab) scroll.scrollLeft = grab.left + (e.clientX - grab.x) * grab.k; });
  for (const ev of ["pointerup", "pointercancel"]) ovw.addEventListener(ev, () => { grab = null; });
  ui.ovw = ovw; ui.ovwPlace = place;
  tlHost.replaceChildren(grip, bar, scroll, ovw, h("div", { class: "tlfoot", "aria-hidden": "true" }));     // 20px of nothing under the tracks: the pointer never lands on the window's own edge
  ui.tlscroll = scroll;
  scroll.scrollLeft = left;
  place();
  ui.laneW = laneWidth();
  measureRuler();
  document.documentElement.style.setProperty("--tl-h", tlHost.offsetHeight + "px");
  markNarrow();
  for (const id of trackWaves.keys()) drawTrack(id);
  setPlayIcon();
  tick();
}

// ---------- caption style: the engine's own styles, one click each. A style is a change like any other: it waits with
// the rest until the preview is updated.
function styleSample(st) {
  const p = st.preview, el = h("span", { class: "csamp" + (p.case === "upper" ? " up" : p.case === "lower" ? " low" : "") });
  el.style.fontWeight = String(Math.max(400, Math.min(900, p.weight || 600)));
  if (p.italic) el.style.fontStyle = "italic";
  p.words.forEach((w, i) => {
    const sp = h("span", { text: w });
    if (i === p.active && p.highlight) { if (p.mode === "box") { sp.style.background = p.highlight; sp.classList.add("box"); } else sp.style.color = p.highlight; }
    else if (i > p.active && (p.mode === "fill" || p.mode === "dim")) sp.classList.add("dim");
    el.append(sp, " ");
  });
  return el;
}
function styleButton() {
  const styles = S.data.styles || [];
  if (!styles.length) return h("span", { class: "cnt", text: `${S.tl.lines.length} caption${S.tl.lines.length === 1 ? "" : "s"}` });
  const b = h("button", { type: "button", class: "b b-q", "aria-haspopup": "dialog", title: "Change how the captions look", data: { fk: "cstyle" } }, ic("text-aa"), "Caption style", ic("caret-down"));
  if (viewingOld() || !S.tl.lines.length) { b.classList.add("is-off"); b.setAttribute("aria-disabled", "true"); return b; }
  b.addEventListener("click", () => {
    const pend = pendFor("style"), cur = pend ? pend.preset : S.tl.caption_preset || "";
    const name = (id) => (styles.find((x) => x.id === id) || { name: "Standard" }).name;
    const fams = [...new Set(styles.map((x) => x.family))];
    const pick = async (st) => {
      closePop();
      if (st.id === (S.tl.caption_preset || "")) { setPending(S.pending.filter((p) => p.kind !== "style")); renderAll(); return; }
      try { await addPending({ kind: "style", id: "style", preset: st.id, name: st.name, wasName: name(S.tl.caption_preset || ""), label: "Caption style" }); toast(`Caption style: ${st.name.replace(/\s*\(.*\)\s*$/, "")}`, { icon: "text-aa", id: "style" }); }
      catch (e) { fail(e); }
    };
    popover(b, h("div", { class: "stylepick" },
      h("button", { type: "button", role: "radio", "aria-checked": String(cur === ""), class: "stile std", data: { fk: "st:std" }, on: { click: () => pick({ id: "", name: "Standard" }) } }, h("span", { class: "nm" }, "Standard", (S.tl.caption_preset || "") === "" ? badge("", ic("check"), "Current") : cur === "" ? badge("", "Chosen") : null, h("small", { text: "The look Luigi gives captions when no style is picked" }))),
      fams.map((f) => [h("div", { class: "grp", text: f }), h("div", { class: "styles", role: "radiogroup", "aria-label": f }, styles.filter((x) => x.family === f).map((st) =>
        h("button", { type: "button", role: "radio", "aria-checked": String(st.id === cur), class: "stile", title: st.name, data: { fk: "st:" + st.id }, on: { click: () => pick(st) } }, h("span", { class: "samp" }, styleSample(st)), h("span", { class: "nm" }, st.name.replace(/\s*\(.*\)\s*$/, ""), st.id === (S.tl.caption_preset || "") ? badge("", ic("check"), "Current") : st.id === cur ? badge("", "Chosen") : null, h("small", { text: (st.preview.font || "").replace(/^@serif$/, "Serif") })))))])),
      { class: "stylepop", label: "Caption style", left: true });
  });
  return b;
}

// ---------- screens
function buildReview() {
  ui.transcript = h("div", { class: "scroll tr", data: { sk: "tr" } });
  ui.right = h("div", { class: "pane rightpane" });
  ui.stageHost = stagePane();
  const tpane = h("div", { class: "pane tpane" }, h("div", { class: "ph" }, h("b", { text: "Transcript" }), h("span", { class: "sp" }), styleButton()), ui.transcript);
  const cols = h("div", { class: "cols" }, tpane, ui.stageHost, ui.right);
  const room = () => (cols.clientWidth || innerWidth) - 360;        // the picture keeps at least this much
  const fit = (v, other) => Math.max(220, Math.min(v, 520, room() - other));
  const size = () => { const r = fit(S.layout.right || 344, 220), l = fit(S.layout.left || 296, r); cols.style.setProperty("--col-l", l + "px"); cols.style.setProperty("--col-r", r + "px"); };
  const side = (key, label, dir, dflt) => splitter("x", { label, dir, min: () => 220, max: () => Math.max(220, Math.min(520, room() - (S.layout[key === "left" ? "right" : "left"] || (key === "left" ? 344 : 296)))),
    get: () => S.layout[key] || dflt, set: (v, done) => { S.layout[key] = v; size(); if (done) { save("luigi.layout", S.layout); renderTimeline(); } }, reset: () => { S.layout[key] = null; size(); save("luigi.layout", S.layout); } });
  const sl = side("left", "Transcript width", 1, 296), sr = side("right", "Notes width", -1, 344);
  sl.classList.add("split-l"); sr.classList.add("split-r");
  cols.append(sl, sr);                                              // laid over the pane edges, not in the grid
  main.replaceChildren(cols);
  size();
  renderTranscript(); renderRight(); renderStageOverlay();
}
let shownView = "";
function renderMain() {
  if (!(S.view === "plan" && shownView === "plan")) closePop();      // a poll on the plan keeps a note being written open
  if (!S.data) return;
  if (S.view === "finish") S.view = "review";
  if (S.view === "compare" && !S.data.proposal && !S.cmp) S.view = "review";
  if (S.view !== shownView) { clearToasts(shownView !== ""); shownView = S.view; }
  app.dataset.view = S.view;
  app.dataset.only = String(S.view === "plan" && planOnly());
  releaseVideos();
  if (S.view === "compare") { vid.pause(); renderCompare(main); }
  else if (S.view === "plan") { vid.pause(); renderPlan(main); }
  else buildReview();
  if (main.firstElementChild) enter(main.firstElementChild, S.view, "main");
}
function renderAll() {
  keepFocus(() => { renderHeader(header); renderBanners(banners); renderMain(); renderTimeline(); });
  tipCheck();
}
R.setData = (st) => setData(st); R.viewVersion = (rev) => viewVersion(rev); R.reload = () => reload(true);
R.all = renderAll; R.main = renderMain; R.right = () => keepFocus(renderRight); R.banners = () => renderBanners(banners); R.header = () => renderHeader(header);

let sending = false;                                     // one note in flight at a time, whatever re-renders meanwhile
let gen = 0;                                             // every state the page takes on gets a number; a poll that started before it is ignored
let held = false, waiting = false;                       // a trim drag is on: new state is kept but the screen is not rebuilt under the pointer
function hold(on) { held = on; if (!on && waiting && !live.isEditing()) { waiting = false; applyState(); } }
const quietKey = (st) => JSON.stringify([st.project.head, st.proposal, st.job && [st.job.id, st.job.state, st.job.done, st.job.decisions.length, !!st.job.blocker], st.versions.length]);
function setData(state) {
  gen++;
  const same = S.data && S.view === "compare" && quietKey(S.data) === quietKey(state);   // comparing, and only notes moved: the two players keep playing
  S.data = state;
  sig = state.sig;
  if (same) { renderHeader(header); renderBanners(banners); return; }
  if (held || live.isEditing()) { waiting = true; return; }            // a drag or typing on the picture is on: the screen is not rebuilt under it
  applyState();
}
let wasOnly = null;
function applyState() {
  const state = S.data;
  const only = planOnly();                                // B6.5 plan v2: with no cut yet, the plan is the whole app
  if (wasOnly === null && (planWaiting() || (state.plan && !state.proposal && !(state.timeline && state.timeline.duration > 0)))) S.view = "plan";     // no cut yet: open on the plan
  else if (only && S.view !== "plan") S.view = "plan";
  else if (wasOnly && !only && S.view === "plan" && state.proposal) { S.view = "review"; toast("Cut ready", { ok: true }); }
  wasOnly = only;
  if (!pendLoaded) { pendLoaded = true; loadPending(); } else prunePending();
  if (S.viewRev == null || !S.tl) S.tl = state.timeline;
  if (!anchorValid(S.sel)) S.sel = null;
  if (S.editing && (!lineById(S.editing) || !canEdit())) { S.editing = null; S.editDraft = ""; }
  dropStale();
  if (S.noteEdit) { const n = state.notes.find((x) => x.id === S.noteEdit); if (!n || n.state !== "open") { S.noteEdit = null; S.noteDraft = ""; } }
  if (S.openRow && !state.notes.some((x) => x.id === S.openRow)) S.openRow = null;
  renderAll();
}
async function viewVersion(rev) {
  try {
    if (rev == null || rev === head()) { S.viewRev = null; S.tl = S.data.timeline; }
    else { S.tl = await api(`/api/timeline?rev=${rev}`); S.viewRev = rev; }
    S.region = false;
    S.sel = null; S.editing = null; S.t = Math.min(S.t, S.tl.duration - 0.01); S.view = "review";
    renderAll();
  } catch (e) { fail(e); }
}
async function reload(quiet) {
  const mine = gen;
  try {
    const st = await api("/api/state");
    if (mine !== gen) return false;                      // something newer (an accept, a note) landed while this was in flight
    if (S.viewRev != null) {
      if (!st.versions.some((v) => v.rev === S.viewRev) || S.viewRev === st.project.head) S.viewRev = null;
      else { const tl = await api(`/api/timeline?rev=${S.viewRev}`); if (mine !== gen) return false; S.tl = tl; }      // an older version being viewed may have been rendered meanwhile
    }
    setData(st);
    return true;
  } catch (e) { if (!quiet) fail(e); return false; }
}

// ---------- polling: one request at a time; the signature says when anything the page shows has changed
let sig = "", lastJob = "";
async function poll() {
  const mine = gen;
  try {
    if (document.hidden || !S.data) return;
    const r = await api("/api/job");
    if (mine !== gen) return;                            // the page moved on while this was in flight
    const j = r.job, was = S.data.job;
    const key = j ? `${j.id}:${j.state}:${j.done}:${j.decisions.length}:${j.blocker ? 1 : 0}` : "";
    const finished = was && was.live && j && !j.live && was.id === j.id;
    if (r.sig !== sig || finished || (j && (!was || was.id !== j.id))) {
      const moved = r.head !== head();
      if (!(await reload(true))) return;
      lastJob = key;
      if (moved) toast("Showing the newest version", { icon: "info" });
      else if (finished && j.state === "completed" && !S.seenJobs.has(j.id)) {
        S.seenJobs.add(j.id);
        if (S.data.proposal && S.view !== "compare") toast("Preview ready", { action: "Compare", onAction: () => { S.view = "compare"; renderAll(); } });
        else if (S.view !== "compare") toast(`Version ${j.version} rendered`);
      }
      return;
    }
    S.data.job = j;
    if (key !== lastJob) {                               // a new step: update only what shows the job, in place
      lastJob = key;
      paintBadge(); renderBanners(banners); jobCardRefresh();
      if (S.view === "review" && ui.noVid) ui.noVid.replaceChildren(noVideo());
    } else if (j && j.live) jobCardRefresh(true);
  } catch (e) { /* the banner says when the server is gone */ } finally { setTimeout(poll, 2000); }
}

// ---------- keyboard: never animated, never while typing, never on a held key
// Frame stepping: Ctrl or Cmd with an arrow moves the playhead one frame, Shift with an arrow five. Never while typing
// (there Cmd+arrow is "start or end of the line"), and the browser's own Cmd+arrow (back, forward) is stopped only here.
document.addEventListener("keydown", (e) => {
  if ((e.key !== "ArrowLeft" && e.key !== "ArrowRight") || e.altKey || !S.data || !S.tl || e.defaultPrevented) return;
  const one = (e.ctrlKey || e.metaKey) && !e.shiftKey, five = e.shiftKey && !e.ctrlKey && !e.metaKey;
  if (!one && !five) return;
  if (S.view !== "review" || document.querySelector("dialog[open]") || typing(e)) return;
  const t = e.target;
  if (five && t.closest && (t.closest("[role=slider], .ln-go, input, select") || (S.sel && S.sel.kind === "region" && !t.closest("button")))) return;   // Shift+arrow already means something there: a handle, words in a caption, the box on the frame
  e.preventDefault(); e.stopPropagation();
  const fps = S.tl.fps || 30, d = (e.key === "ArrowLeft" ? -1 : 1) * (one ? 1 : 5);
  vid.pause();
  seek(Math.max(0, Math.min(S.tl.duration - 1 / fps, (Math.round(S.t * fps) + d) / fps)), false);
}, true);
document.addEventListener("keydown", (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || !S.data || e.defaultPrevented) return;
  if (document.querySelector("dialog[open]") || typing(e)) return;
  const k = e.key;
  const onControl = !!(e.target.closest && e.target.closest("button, a, [role=slider], [role=tab], select, summary"));
  if (k === "?") { openShortcuts(); return; }
  if ((k === "z" || k === "Z") && !e.shiftKey && !e.repeat && S.keys && toastShortcut("z")) { e.preventDefault(); return; }
  if (S.view === "compare") { if (!e.repeat) R.viewKey && R.viewKey(e, onControl); return; }
  if (S.view === "plan") { if (k === "Escape" && !planOnly()) { S.view = "review"; renderAll(); } return; }      // the plan has its own keys (plan.js)
  if (k === "Escape") {
    if (S.region) { S.region = false; renderStageOverlay(); }
    else if (S.rangeIn != null) { S.rangeIn = null; keepFocus(renderTimeline); }
    else if (S.versions) { S.versions = false; keepFocus(() => { renderRight(); renderHeader(header); }); }
    else if (S.sel) select(null);
    return;
  }
  if (k === " ") { if (!onControl) { e.preventDefault(); togglePlay(); } return; }
  if (S.region && k === "Enter" && (!onControl || e.target === ui.regionBtn)) { e.preventDefault(); setRegion([0.25, 0.4, 0.5, 0.2]); return; }
  if (S.sel && S.sel.kind === "region" && k.startsWith("Arrow") && !onControl) {     // nudge the box; Shift resizes it
    e.preventDefault();
    const b = [...S.sel.box], d = 0.02, i = k === "ArrowLeft" || k === "ArrowRight" ? 0 : 1, sign = k === "ArrowLeft" || k === "ArrowUp" ? -1 : 1;
    if (e.shiftKey) b[i + 2] = Math.max(0.04, Math.min(1 - b[i], b[i + 2] + sign * d)); else b[i] = Math.max(0, Math.min(1 - b[i + 2], b[i] + sign * d));
    S.sel = { ...S.sel, box: b.map((v) => +v.toFixed(4)) };
    renderStageOverlay();
    return;
  }
  if (!S.keys) return;                                   // single-key shortcuts are switched off
  if (k === "j" || k === "J" || (k === "ArrowLeft" && !onControl)) { e.preventDefault(); stepShot(-1); return; }
  if (k === "l" || k === "L" || (k === "ArrowRight" && !onControl)) { e.preventDefault(); stepShot(1); return; }
  if (e.repeat) return;
  if (k === "n" || k === "N") { e.preventDefault(); focusComposer(); }
  else if (k === "f" || k === "F") toggleRegion();
  else if (k === "1") { S.tool = "select"; keepFocus(renderTimeline); }
  else if (k === "2") { S.tool = "range"; keepFocus(renderTimeline); }
  else if (k === "[") { S.rangeIn = S.t; keepFocus(renderTimeline); toast(`Range from ${tc(S.t)}, then press ]`, { icon: "arrows-out-line-horizontal" }); }
  else if (k === "]") {
    if (S.rangeIn == null) toast("Press [ to start a range", { icon: "info" });
    else if (Math.abs(S.t - S.rangeIn) < 0.1) toast(`The end must be after ${tc(S.rangeIn)}`, { icon: "info" });
    else setRange(Math.min(S.rangeIn, S.t), Math.max(S.rangeIn, S.t));
  }
  else if (k === "c" || k === "C") { if (S.data.proposal) { S.view = "compare"; renderAll(); } }
  else if (k === "v" || k === "V") { S.versions = !S.versions; keepFocus(() => { renderRight(); renderHeader(header); }); }
});
let rz = 0;
addEventListener("resize", () => { ui.laneW = laneWidth(); measureRuler(); tick(); clearTimeout(rz); rz = setTimeout(() => { if (S.data) keepFocus(() => { renderRight(); renderTimeline(); }); }, 120); });
new ResizeObserver(() => { ui.laneW = laneWidth(); measureRuler(); tick(); }).observe(tlHost);
if (innerHeight < 720) S.folded = true;

// ---------- start
main.replaceChildren(h("div", { class: "cols loading", "aria-busy": "true" },
  h("div", { class: "pane tpane" }, h("div", { class: "ph" }, h("b", { text: "Transcript" })), h("div", { class: "skels" }, [90, 70, 80, 60, 85, 65].map((w) => h("span", { class: "skel", style: { width: w + "%" } })))),
  h("div", { class: "pane stagepane" }, h("div", { class: "stage" }, h("div", { class: "frbox" }, h("div", { class: "frwrap novid" }, h("div", { class: "empty" }, loader(40), h("span", { text: "Opening the project" })))))),
  h("div", { class: "pane rightpane" }, h("div", { class: "skels" }, [60, 90, 75, 50, 88].map((w) => h("span", { class: "skel", style: { width: w + "%" } }))))));
(async () => {
  try {
    const st = await api("/api/state");
    document.title = `${/\s/.test(st.project.name) ? st.project.name : st.project.name.replace(/_+/g, " ")} · Luigi review`;
    setData(st);
    setTimeout(poll, 2000);
  } catch (e) {
    main.replaceChildren(h("div", { class: "empty fill" }, ic("warning-circle"), h("b", { text: "The project could not be opened" }), h("span", { text: e.message }), btn("b-g", "Try again", () => location.reload())));
  }
})();

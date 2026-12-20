// The plan step (B6.5, plan v3, shipped 8 Dec 2026 from docs/b65_ui/plan_v3). One model for every plan: a sequence
// strip of the whole ad in time, then one row per beat with what is seen (the frame, the b-roll), heard (the spoken
// line), read (the words on screen) and its timing. Edits, notes, a swapped take and removals sit on each beat; the
// side panel has Needs your eye, Sound, Cost, Your changes, a note on the whole plan and one button: Approve while
// nothing is changed, Request changes (which sends the changes to the agent) once anything is. A pending plan is the
// whole app. Prompts are never shown: a generated item is named by what it makes.
import { loader } from "/static/loader.js";
import { S, R, h, ic, api, toast, fail, media, btn, iconBtn, kbd, badge, mmss, popover, closePop, typing, reduced } from "/static/core.js";

let V = null;          // the changes the rows show: the person's edits while open, the recorded ones after a decision
const P = { data: null, sig: null, busy: false, ch: null, forPlan: null, host: null, sending: false, timer: 0, open: null, sec: {}, showCut: false, noteOpen: false, was: null,
  draft: null, later: false, down: false, mk: {}, shown: null };
const blank = () => ({ drop_beats: new Set(), drop_cutaways: new Set(), hook: "", hookText: "", texts: {}, notes: {}, note: "", sound: {} });
const FROM = { brief: "From the brief", policy: "From the brand", preference: "Saved", person: "Yours", generated: "Written by Luigi" };
const usd = (n) => `USD ${Number(n || 0).toFixed(2)}`;
const role = (r) => (String(r || "").toLowerCase() === "cta" ? "CTA" : String(r || "").charAt(0).toUpperCase() + String(r || "").slice(1));
const q = (t) => `"${t}"`;
const secs = (s) => `${Math.round(Number(s) || 0)} s`;
const mobile = () => innerWidth < 760;
const blocked = (pl) => (pl.claims || []).some((c) => c.status === "STOP");
const styleName = (id) => (((S.data && S.data.styles) || []).find((x) => x.id === id) || {}).name || (id === "standard" ? "Standard" : id);
const LAYERS = [["room_tone", "Room tone"], ["foley", "B-roll sound"], ["type_accent", "Sound on the words"]];
const brollKey = (id) => `${id}.broll`;      // a note on a beat's b-roll (plan.describe_changes words it)
const KEY = /Mac|iP(hone|ad|od)/.test(navigator.platform || navigator.userAgent || "") ? "⌘↵" : "Ctrl ↵";

export async function loadPlan(force) {
  if (P.busy) {                                    // one read at a time: a forced one waits for the read in flight, then reads again
    try { await P.busy; } catch (e) { /* that read's own catch reported it */ }
    if (!force) return;
    if (P.busy) { await P.busy; return; }          // another forced read started meanwhile: it is newer than ours would be
  }
  if (!force && P.sig === S.data.sig && P.data) return;
  const sig = S.data.sig;
  let done;
  P.busy = new Promise((r) => { done = r; });
  try { P.data = await api("/api/plan"); P.sig = sig; } catch (e) { /* the next poll asks again */ }
  P.busy = false; done();
  const id = P.data && P.data.plan && P.data.plan.id;
  if (id !== P.forPlan) { P.ch = blank(); P.forPlan = id; P.open = null; P.noteOpen = false; }
  if (S.view === "plan" && P.host) draw();
  clearTimeout(P.timer);
  if (P.data && P.data.building) P.timer = setTimeout(() => loadPlan(true), 2000);    // a build that stops changes nothing the page's signature sees
}

// ---------- the person's changes: the shape /api/plan/decide takes (plan.clean_person_changes)
function body() {
  const c = P.ch, out = {};
  if (c.drop_beats.size) out.drop_beats = [...c.drop_beats];
  if (c.drop_cutaways.size) out.drop_cutaways = [...c.drop_cutaways];
  if (c.hook) out.hook = c.hook;
  if (Object.keys(c.texts).length) out.texts = c.texts;
  const notes = Object.fromEntries(Object.entries(c.notes).filter(([, v]) => v.trim()));
  if (Object.keys(notes).length) out.notes = notes;
  if (c.note.trim()) out.note = c.note.trim();
  if (Object.keys(c.sound).length) out.sound = c.sound;
  return out;
}
const nChanges = () => changeList(P.ch, shownPlan(P.data), true).length;

const beatName = (pl, id) => { const i = pl.beats.findIndex((b) => b.id === id); return i < 0 ? "a beat" : `${role(pl.beats[i].role)} ${i + 1}`; };
function titleOwner(pl, key) {
  for (const b of pl.beats) for (const t of b.titles) if (t.key === key) return { b, t };
  return null;
}
// every change as one short line; with `undo`, each line can be taken back
function changeList(c, pl, undo) {
  if (!c || !pl) return [];
  const out = [], add = (text, back) => out.push({ text, undo: undo ? back : null });
  for (const id of c.drop_beats) add(`Removed ${beatName(pl, id)}`, () => c.drop_beats.delete(id));
  for (const id of c.drop_cutaways) add(`No b-roll on ${beatName(pl, id)}`, () => c.drop_cutaways.delete(id));
  if (c.hook) add("New opening line", () => { c.hook = ""; c.hookText = ""; });
  for (const [k, v] of Object.entries(c.texts)) {
    const o = titleOwner(pl, k), was = ((c.was || {})[k]) || (o && o.t.text) || "words";
    add(v ? `${q(was)} to ${q(v)}` : `Removed ${q(was)}`, () => delete c.texts[k]);
  }
  for (const [k, v] of Object.entries(c.notes)) if (v.trim()) add(k.endsWith(".broll") ? `Note on the b-roll of ${beatName(pl, k.slice(0, -6))}` : `Note on ${beatName(pl, k)}`, () => delete c.notes[k]);
  if (c.note.trim()) add("Your note on the plan", () => { c.note = ""; P.noteOpen = false; });
  for (const [k, l] of LAYERS) if (c.sound[k]) add(`${l} ${c.sound[k].on ? "on" : "off"}`, () => delete c.sound[k]);
  return out;
}

// ---------- the page state, from the plan and the build
function stateOf(d) {
  const cur = d.plan;
  if (!cur) return "none";
  if (P.showCut && cur.cut_plan) return "built";
  if (cur.state === "rejected") return "sent";
  if (cur.state === "approved") return cur.built_as ? "built" : d.building ? "building" : d.build && d.build.kind === "error" ? "failed" : "approved";
  if (cur.built_as || (cur.state === "beside" && !cur.can_decide && cur.current)) return "built";
  if (!cur.current) return "stale";
  return "open";
}
const CHIP = { open: "To review", approved: "Approved", building: "Making the cut", failed: "Couldn't make the cut", sent: "Changes requested", built: "Cut ready", stale: "Out of date" };

function chip(st) {
  const kids = st === "building" || st === "sent" ? [loader(12), CHIP[st]] : st === "failed" ? [ic("warning-circle"), CHIP[st]] : [CHIP[st]];
  return badge("pl-chip" + (st === "failed" ? " bd-danger" : ""), ...kids);
}

// ---------- the sequence strip: the whole ad, each beat as wide as it is long
function seqStrip(pl) {
  const all = pl.beats, T = all.reduce((t, b) => t + b.seconds, 0);
  if (!all.length || !(T > 0)) return null;        // nothing in time to draw
  const bar = h("div", { class: "pl-seq-bar", role: "group", "aria-label": "The ad in time" });
  all.forEach((b, i) => {
    const gone = V.drop_beats.has(b.id);
    bar.append(h("button", {
      type: "button", class: "pl-sg" + (gone ? " is-gone" : "") + (P.open === b.id ? " is-on" : ""), data: { id: b.id },
      style: { width: `calc(${(b.seconds / T) * 100}% - 2px)` }, "aria-label": `${role(b.role)} ${i + 1}, ${secs(b.seconds)}`, title: `${role(b.role)} ${i + 1} · ${secs(b.seconds)}`,
      on: { mouseenter: () => hot(b.id, true), mouseleave: () => hot(b.id, false), click: () => openBeat(b.id, true) },
    }, h("span", { class: "pl-sl", text: role(b.role) }), h("span", { class: "pl-sn", text: String(i + 1) })));
  });
  const ru = h("div", { class: "pl-ru", "aria-hidden": "true" });
  const step = T > 40 ? 10 : 5;
  for (let s = 0; s <= T - step / 2; s += step) ru.append(h("span", { style: { left: (s / T) * 100 + "%" }, text: mmss(s) }));
  ru.append(h("span", { style: { left: "100%" }, text: mmss(T) }));
  return h("div", { class: "pl-seq" }, bar, ru);
}
function hot(id, on) {
  if (!P.host) return;
  P.host.querySelectorAll(".pl-row").forEach((r) => r.classList.toggle("is-hot", on && r.dataset.id === id));
  P.host.querySelectorAll(".pl-sg").forEach((s) => s.classList.toggle("is-hot", on && s.dataset.id === id));
}
function openBeat(id, scroll) {
  P.open = P.open === id && !scroll ? null : id;
  draw();
  if (!scroll) return;
  const el = document.getElementById(`beat-${id}`);
  if (!el) return;
  el.scrollIntoView({ block: "center", behavior: reduced() ? "auto" : "smooth" });
  el.classList.remove("is-flash"); void el.offsetWidth; el.classList.add("is-flash");
}

// ---------- one beat: seen (frame, b-roll), heard (the line), read (words on screen), timing
const thumbSrc = (f) => media(`/thumb/${f.asset}/${f.frame}.jpg`);
function frameEl(f, label, cls) { return f ? h("img", { class: cls, src: thumbSrc(f), alt: label, loading: "lazy", decoding: "async", draggable: "false" }) : h("span", { class: cls + " pl-none" }); }

function claimTags(b, claims) {
  return claims.map((c) => h("button", { type: "button", class: "pl-tag is-warn" + (c.status === "STOP" ? " is-stop" : ""), on: { click: () => openBeat(b.id, false) } },
    ic(c.status === "STOP" ? "warning-circle" : "warning"), c.status === "STOP" ? "Blocked" : "Check claim"));
}

function titleRow(t, can, b) {
  const c = V, gone = t.key in c.texts && c.texts[t.key] === null;
  const row = h("div", { class: "pl-t" + (gone ? " is-struck" : "") + (t.origin === "generated" ? " is-luigi" : "") }, ic("text-t"));
  if (can && t.key && !t.fixed && !gone) {
    const inp = h("input", { class: "pl-in", type: "text", value: t.key in c.texts ? (c.texts[t.key] || "") : t.text, maxlength: "120", "aria-label": `Words on screen, ${b ? role(b.role) : "end title"}`, title: FROM[t.origin] || null });
    inp.addEventListener("input", () => { const v = inp.value.trim(); if (v === t.text) delete c.texts[t.key]; else c.texts[t.key] = v || null; footer(); });   // committed as typed: nothing is redrawn under the pointer
    row.append(inp, strikeBtn(false, q(t.text), () => { c.texts[t.key] = null; draw(); }));
  } else {
    const shown = t.key in c.texts && c.texts[t.key] ? c.texts[t.key] : t.text;
    row.append(h("span", { class: "pl-tt", text: shown, title: FROM[t.origin] || null }));
    if (can && t.key) row.append(strikeBtn(gone, q(t.text), () => { if (gone) delete c.texts[t.key]; else c.texts[t.key] = null; draw(); }));
  }
  return row;
}

function strikeBtn(on, what, act) {
  return on ? h("button", { type: "button", class: "pl-link", on: { click: act } }, "Put back")
    : iconBtn("minus-circle", `Remove ${what}`, act, { class: "b b-i pl-ib" });
}

function swapMenu(trigger, pl) {
  const c = P.ch, alts = (pl.alternatives && pl.alternatives.hook) || [];
  const pick = (line, text) => { c.hook = line; c.hookText = text; closePop(); draw(); };
  popover(trigger, h("div", { class: "menu pl-menu", role: "menu" }, h("p", { class: "pl-mh", text: "Other takes from the footage" }),
    c.hook ? h("button", { type: "button", class: "mi", role: "menuitem", on: { click: () => pick("", "") } }, ic("arrow-counter-clockwise"), "Keep the first line") : null,
    alts.filter((a) => a.line !== c.hook).map((a) => h("button", { type: "button", class: "mi", role: "menuitem", on: { click: () => pick(a.line, a.text) } }, h("span", { text: a.text })))),
  { class: "pl-pop", label: "Swap take" });
}

// a note in a popover: an open draft is kept (Save, Cmd+Enter, or a click elsewhere keeps it; only Cancel drops it), so
// the shortcut never approves a plan with a note still being written
function notePop(trigger, key, label, f) {
  const c = P.ch, cur = c.notes[key] || "";
  const ta = h("textarea", { class: "pl-fld", rows: "3", maxlength: "600", placeholder: "What should change?", "aria-label": `Note on ${label}` });
  ta.value = cur;
  const idle = () => dispatchEvent(new Event("luigi-plan-idle"));     // a redraw put off while the note was open can run now
  const keep = () => { const v = ta.value.trim(); if (v) c.notes[key] = v; else delete c.notes[key]; P.draft = null; refreshRow(beatOf(key)); footer(); idle(); };
  const save = () => { keep(); closePop(); };
  const drop = () => { P.draft = null; closePop(); idle(); };
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.repeat) { e.preventDefault(); save(); approveKey(); } });
  const pop = popover(trigger, h("div", { class: "pl-notep" }, h("p", { class: "pl-noteh" }, f ? frameEl(f, "", "pl-noteimg") : null, h("b", { text: label })), ta,
    h("p", { class: "pl-hint pl-keyh" }, kbd(KEY), "Save and request changes"),
    h("div", { class: "pl-btns" }, cur ? btn("b-q", "Delete", () => { ta.value = ""; save(); }) : null, h("span", { class: "sp" }), btn("b-g", "Cancel", drop), btn("b-p", "Save", save))),
  { class: "pl-pop", label: `Note on ${label}`, onClose: () => { if (P.draft && P.draft.ta === ta) keep(); } });
  if (!pop) return;
  P.draft = { ta, keep };
  requestAnimationFrame(() => ta.focus());
}
const beatOf = (key) => (P.mk[key] ? key : String(key).replace(/\.broll$/, ""));     // beat ids may hold dots
// an open draft counts: it is kept before anything is sent
function commitDrafts() { if (P.draft) { const d = P.draft; d.keep(); closePop(); } }

function beatRow(b, i, pl, can, claims, at) {
  const c = V, gone = c.drop_beats.has(b.id), broll = b.cutaway, brOff = broll && c.drop_cutaways.has(b.id), open = P.open === b.id && !gone;
  const name = `${role(b.role)} ${i + 1}`;
  const f = b.frames[Math.floor(b.frames.length / 2)] || b.frames[0];
  const nNotes = [b.id, brollKey(b.id)].filter((k) => (c.notes[k] || "").trim()).length;
  const media_ = h("div", { class: "pl-media" }, h("div", { class: "pl-th pl-f" }, frameEl(f, `${name}, a frame`, "pl-img"), (c.notes[b.id] || "").trim() ? h("span", { class: "pl-nb", title: "Your note" }, ic("chat-circle-text")) : null),
    broll ? h("div", { class: "pl-th pl-b" + (brOff ? " is-off" : "") }, frameEl(broll, `B-roll over ${name}`, "pl-img"),
      (c.notes[brollKey(b.id)] || "").trim() ? h("span", { class: "pl-nb", title: "Your note" }, ic("chat-circle-text")) : null,
      can && !gone ? h("div", { class: "pl-tact" },
        brOff ? null : h("button", { type: "button", "aria-label": `Note on the b-roll of ${name}`, title: "Note", on: { click: (e) => notePop(e.currentTarget, brollKey(b.id), `B-roll, ${name}`, broll) } }, ic("chat-circle-text")),
        h("button", { type: "button", "aria-label": brOff ? `Put the b-roll back on ${name}` : `Remove the b-roll from ${name}`, title: brOff ? "Put back" : "Remove",
          on: { click: () => { if (brOff) c.drop_cutaways.delete(b.id); else c.drop_cutaways.add(b.id); draw(); } } }, ic(brOff ? "arrow-counter-clockwise" : "x"))) : null) : null);
  const hook = i === 0 && c.hook ? c.hookText : null;
  const line = hook || b.line.text;
  const luigi = !hook && b.line.origin === "generated";
  const gen = (pl.generate || []).filter((g) => g.beat === b.id);
  const tags = [
    luigi ? h("span", { class: "pl-tag is-warn", title: FROM.generated }, ic("pencil-simple"), "Written") : null,
    hook ? h("span", { class: "pl-tag" }, ic("arrows-clockwise"), "Swapped take") : null,
    ...claimTags(b, claims),
    ...gen.map((g) => h("span", { class: "pl-tag", title: g.what }, ic("sparkle"), g.estimate_usd > 0 ? `${cap1(g.what)} · ${usd(g.estimate_usd)}` : cap1(g.what))),
    nNotes ? h("button", { type: "button", class: "pl-tag", on: { click: () => openBeat(b.id, false) } }, ic("chat-circle-text"), nNotes === 1 ? "1 note" : `${nNotes} notes`) : null,
  ].filter(Boolean);
  const words = h("div", { class: "pl-body" },
    h("div", { class: "pl-cap" }, h("b", { class: "pl-role", text: role(b.role) }), h("span", { class: "pl-time", text: `${mmss(at)}–${mmss(at + b.seconds)}` })),
    h("p", { class: "pl-line" + (luigi ? " is-luigi" : "") }, line || h("span", { class: "pl-mut", text: "No words" })),
    b.titles.filter((t) => t.role !== "cta").map((t) => titleRow(t, can && !gone, b)),
    tags.length ? h("div", { class: "pl-tags" }, tags) : null,
    gone ? h("p", { class: "pl-gone" }, "Removed from the cut", can ? h("button", { type: "button", class: "pl-link", on: { click: () => { c.drop_beats.delete(b.id); draw(); } } }, "Put back") : null) : null);
  const alts = i === 0 && ((pl.alternatives && pl.alternatives.hook) || []).length;
  const acts = h("div", { class: "pl-acts" },
    can && alts && !gone ? iconBtn("arrows-clockwise", "Swap take", (e) => swapMenu(e.currentTarget, pl), { class: "b b-i pl-ib", "aria-haspopup": "menu" }) : null,
    can && !gone ? iconBtn("chat-circle-text", `Note on ${name}`, (e) => notePop(e.currentTarget, b.id, name, f), { class: "b b-i pl-ib" }) : null,
    can ? iconBtn(gone ? "arrow-counter-clockwise" : "minus-circle", gone ? `Put ${name} back` : `Remove ${name}`, () => { if (gone) c.drop_beats.delete(b.id); else { c.drop_beats.add(b.id); if (P.open === b.id) P.open = null; } draw(); }, { class: "b b-i pl-ib" }) : null,
    !gone ? iconBtn("caret-down", open ? "Less" : "More", () => openBeat(b.id, false), { class: "b b-i pl-ib pl-more", "aria-expanded": String(open) }) : null);
  return h("li", { class: "pl-row" + (gone ? " is-gone" : "") + (open ? " is-open" : ""), id: `beat-${b.id}`, data: { id: b.id }, "aria-label": `${i + 1}, ${role(b.role)}`,
    on: { mouseenter: () => hot(b.id, true), mouseleave: () => hot(b.id, false) } },
  h("div", { class: "pl-main" }, h("span", { class: "pl-n", text: String(i + 1) }), media_, words, acts),
  h("div", { class: "pl-det" }, h("div", {}, open ? detail(b, i, pl, can, claims) : h("div", { class: "pl-det-in" }))));
}
const cap1 = (s) => String(s || "").charAt(0).toUpperCase() + String(s || "").slice(1);

// More: only the parts this beat has, each where it can be changed
function detail(b, i, pl, can, claims) {
  const c = V, box = h("div", { class: "pl-det-in" });
  const prop = (k, ...v) => box.append(h("div", { class: "pl-prop" }, h("span", { class: "pl-k", text: k }), h("div", { class: "pl-v" }, ...v)));
  const alts = i === 0 ? ((pl.alternatives && pl.alternatives.hook) || []) : [];
  if (alts.length) prop("Spoken", h("p", { class: "pl-said", text: (c.hook ? c.hookText : b.line.text) || "No words" }),      // only where there is another take
    can ? h("div", { class: "pl-mini" }, btn("b-g", [ic("arrows-clockwise"), "Swap take"], (e) => swapMenu(e.currentTarget, pl))) : null);
  for (const cl of claims) {
    const own = b.titles.find((t) => t.text === cl.text && t.key);
    const off = own && c.texts[own.key] === null;
    prop("Claim", h("p", { class: "pl-said" }, h("span", { class: "pl-tag is-warn" + (cl.status === "STOP" ? " is-stop" : "") }, ic(cl.status === "STOP" ? "warning-circle" : "warning"), cl.status === "STOP" ? "Blocked" : "Check claim"), " ", cl.text),
      cl.short ? h("p", { class: "pl-hint", text: cl.short.replace(/\.$/, "") }) : null,
      can && own && !own.fixed ? h("div", { class: "pl-mini" }, btn("b-g", [ic(off ? "arrow-counter-clockwise" : "minus-circle"), off ? "Put the words back" : "Remove the words"], () => { if (off) delete c.texts[own.key]; else c.texts[own.key] = null; draw(); })) : null);
  }
  if (b.cutaway) {
    const off = c.drop_cutaways.has(b.id);
    prop("B-roll", h("div", { class: "pl-mini" }, frameEl(b.cutaway, "B-roll", "pl-img pl-bimg" + (off ? " is-off" : "")), h("span", { class: "pl-hint", text: off ? "Removed" : secs(b.cutaway.seconds) }),
      can ? btn("b-g", off ? "Put back" : "Remove", () => { if (off) c.drop_cutaways.delete(b.id); else c.drop_cutaways.add(b.id); draw(); }) : null));
  }
  if (can) {
    const ta = h("textarea", { class: "pl-fld", rows: "2", maxlength: "600", placeholder: "What should change?", "aria-label": `Note on ${role(b.role)} ${i + 1}` });
    ta.value = c.notes[b.id] || "";
    ta.addEventListener("input", () => { const v = ta.value.trim(); if (v) c.notes[b.id] = v; else delete c.notes[b.id]; footer(); });
    ta.addEventListener("focusout", (e) => afterPointer(() => refreshRow(b.id, e.relatedTarget)));
    prop("Note", ta);
  } else if ((c.notes[b.id] || "").trim()) prop("Note", h("p", { class: "pl-said", text: c.notes[b.id] }));
  return box;
}

function endRow(ts, n, can) {
  return h("li", { class: "pl-row pl-end", "aria-label": "End title" }, h("div", { class: "pl-main" }, h("span", { class: "pl-n" }), h("div", { class: "pl-media" }, h("div", { class: "pl-th pl-f pl-pend" }, ic("text-t"))),
    h("div", { class: "pl-body" }, h("div", { class: "pl-cap" }, h("b", { class: "pl-role", text: "End title" })), ts.map((t) => titleRow(t, can, null))), h("div")));
}

// ---------- the side panel: one line per part, each opens in place
function sec(id, icon, k, v, inner, opts = {}) {
  if (!inner) return h("section", { class: "pl-sec" }, h("div", { class: "pl-sec-h" }, ic(icon), h("span", { class: "pl-k", text: k }), h("span", { class: "pl-v", text: v })));
  const open = P.sec[id] != null ? P.sec[id] : !!opts.open;
  return h("section", { class: "pl-sec" + (open ? " is-open" : "") },
    h("button", { type: "button", class: "pl-sec-h", "aria-expanded": String(open), on: { click: () => { P.sec[id] = !open; panel(); } } },
      ic(icon), h("span", { class: "pl-k", text: k }), h("span", { class: "pl-v" + (opts.warn ? " is-warn" : ""), text: v }), opts.count ? h("span", { class: "pl-cnt", text: String(opts.count) }) : null, ic("caret-right", "pl-car")),
    h("div", { class: "pl-sec-b" }, h("div", {}, h("div", { class: "pl-sec-in" }, open ? inner() : null))));
}

function soundState(pl) {
  const d = (pl.sound && pl.sound.design) || {};
  return LAYERS.filter(([k]) => d[k]).map(([k, l]) => ({ k, l, base: !!d[k].on, on: V.sound[k] ? !!V.sound[k].on : !!d[k].on }));
}
function soundLine(pl) {
  const music = /music/.test((pl.sound && pl.sound.summary) || "");
  const bits = ["Voice", ...soundState(pl).filter((x) => x.on).map((x) => x.l.toLowerCase())];
  return bits.join(", ") + (music ? ", music" : ". No music");
}
function soundPanel(pl, can) {
  const box = h("div", {});
  const music = /music/.test((pl.sound && pl.sound.summary) || "");
  box.append(h("div", { class: "pl-ctl" }, h("span", { text: "Music" }), h("span", { class: "pl-mut", text: music ? "Music bed" : "None in the project" })));
  for (const x of soundState(pl)) {
    const sw = h("button", { type: "button", class: "sw", role: "switch", "aria-checked": String(x.on), "aria-label": x.l, disabled: can ? null : true,
      on: { click: () => { const on = !x.on; if (on === x.base) delete V.sound[x.k]; else V.sound[x.k] = { on }; draw(); } } });
    box.append(h("div", { class: "pl-ctl" }, h("span", { text: x.l }), sw));
  }
  return box;
}

function costBlock(pl, spend, stopped) {
  const gen = pl.generate || [];
  if (!gen.length && !(pl.estimate_usd > 0)) return spend.spent_usd > 0 ? sec("cost", "stack", "Cost", `${usd(spend.spent_usd)} spent`, null) : null;
  const over = stopped || (pl.estimate_usd > 0 && pl.estimate_usd > spend.limit_usd - spend.spent_usd);
  const where = (g) => { const i = pl.beats.findIndex((b) => b.id === g.beat); return i < 0 ? "" : ` · ${role(pl.beats[i].role)} ${i + 1}`; };
  return sec("cost", "stack", "Cost", over ? "Over limit" : pl.estimate_usd > 0 ? usd(pl.estimate_usd) : "No cost", () => h("div", { id: "pl-cost" },
    spend.spent_usd > 0 ? h("div", { class: "pl-li" }, h("span", { class: "grow", text: "Spent so far" }), h("span", { class: "pl-num", text: usd(spend.spent_usd) })) : null,
    gen.map((g) => h("div", { class: "pl-li" }, h("span", { class: "grow", text: cap1(g.what) + where(g) }), h("span", { class: "pl-num", text: g.estimate_usd > 0 ? usd(g.estimate_usd) : "No cost" }))),
    pl.estimate_usd > 0 ? h("div", { class: "pl-li pl-tot" }, h("span", { class: "grow", text: "To spend" }), h("span", { class: "pl-num", text: usd(pl.estimate_usd) })) : null,
    h("p", { class: "pl-hint", text: over ? `Over the limit: ${usd(Math.max(0, spend.limit_usd - spend.spent_usd))} left` : "Asks before paying" })), { warn: over, open: over });
}

function decide(action) {
  const cur = P.data.plan;
  if (P.sending) return;
  P.sending = true;
  const btns = P.host.querySelectorAll(".pl-foot .b");
  btns.forEach((b) => b.classList.add("is-pending"));
  api("/api/plan/decide", { id: cur.id, action, changes: body(), seen: P.shown }).then(async (r) => {
    P.noteOpen = false;
    toast(action === "reject" ? "Changes sent" : r.result.building ? "Approved. Building." : "Approved", { ok: true });
    R.setData(r.state);
    try { await loadPlan(true); } finally { P.sending = false; }           // a second press before the new state is drawn sends nothing
    const a = document.activeElement;                                       // decided: the drafts are sent, so the page is drawn now
    if (a && P.host && P.host.contains(a)) a.blur();
    draw(true);
  }).catch(async (x) => {
    btns.forEach((b) => b.classList.remove("is-pending"));
    fail(x);                                                                // the changes stay; the plan is read again (it may have changed)
    try { await loadPlan(true); } finally { P.sending = false; }
    if (x.status === 409) draw(true);                                       // shown now, drafts kept: the next press is on the plan on screen
  });
}
// one button: Approve while nothing is changed, Request changes once anything is (Ravindra, 8 Dec 2026). Both labels sit
// in one grid cell, so the button keeps the width of the longer one and nothing moves when it changes.
const primaryMode = () => (nChanges() ? "send" : "approve");
function primaryAct() {
  const d = P.data;
  if (P.sending) return;
  commitDrafts();
  if (primaryMode() === "send") decide("reject");
  else if (!blocked(shownPlan(d))) decide("approve");
}
function primary() {
  const b = h("button", { type: "button", class: "b b-p b-lg pl-swap", data: { mode: P.was || primaryMode() }, on: { click: primaryAct } },
    h("span", { class: "pl-lab", data: { for: "approve" }, "aria-hidden": "true" }, "Approve", kbd(KEY)),
    h("span", { class: "pl-lab", data: { for: "send" }, "aria-hidden": "true" }, "Request changes", kbd(KEY)));
  return syncPrimary(b);
}
// the button is changed in place, never replaced: a redraw between press and release would swallow the click
function syncPrimary(b) {
  const mode = primaryMode(), n = nChanges();
  const stop = mode === "approve" && blocked(shownPlan(P.data));
  b.disabled = stop;
  b.title = stop ? "A claim is blocked. Remove it or add a note, then request changes: Luigi plans again." : "";
  b.setAttribute("aria-label", mode === "send" ? `Request changes (${n})` : "Approve");
  if (b.dataset.mode !== mode) requestAnimationFrame(() => requestAnimationFrame(() => { b.dataset.mode = mode; }));
  P.was = mode;
  return b;
}
export function approveKey() {        // Cmd+Enter on the plan presses the label shown, after keeping an open draft
  const d = P.data;
  if (P.sending || !(d && d.plan && stateOf(d) === "open" && d.plan.can_decide)) return false;
  commitDrafts();
  if (primaryMode() === "approve" && blocked(d.plan.plan)) return false;
  primaryAct();
  return true;
}

// a note on the whole plan, not tied to a line; writing one is a change
function noteBlock(can) {
  const c = V;
  if (!can) return c.note.trim() ? h("div", { class: "pl-blk" }, h("p", { class: "pl-k", text: "Your note" }), h("p", { class: "pl-said", text: c.note })) : null;
  if (!P.noteOpen && !c.note) return h("button", { type: "button", class: "pl-sec-h pl-addnote", on: { click: () => { P.noteOpen = true; P.noteFocus = true; panel(); } } }, ic("chat-circle-text"), h("span", { class: "pl-k", text: "Add a note" }));
  const ta = h("textarea", { class: "pl-fld pl-gnote", rows: "3", maxlength: "600", placeholder: "What should change?", "aria-label": "What should change?" });
  ta.value = c.note;
  if (P.noteFocus) requestAnimationFrame(() => { if (ta.isConnected) { ta.focus(); P.noteFocus = false; } });   // just opened: it takes focus, even across a redraw
  ta.addEventListener("input", () => { c.note = ta.value; footer(); });
  ta.addEventListener("keydown", (e) => { if (e.key === "Escape" && !c.note.trim()) { e.preventDefault(); e.stopPropagation(); P.noteOpen = false; panel(); } });
  ta.addEventListener("focusout", () => { if (!c.note.trim()) afterPointer(() => { if (!c.note.trim() && document.activeElement !== ta) { c.note = ""; P.noteOpen = false; panel(); } }); });   // a written note just stays
  return h("div", { class: "pl-blk" }, ta);
}

function actions(st, d) {
  const cur = d.plan;
  if (st === "stale") return [btn("b-p b-lg", "Ask for a new plan", () => decide("reject"))];
  if (st === "failed") return [btn("b-p b-lg", [ic("arrow-clockwise"), "Try again"], (e) => build(e.currentTarget))];
  if (st === "approved" && cur.builtin && !["question", "approval", "answer"].includes((d.build || {}).kind)) return [btn("b-p", [ic("play"), (d.build || {}).kind === "stopped" ? "Build again" : "Build"], (e) => build(e.currentTarget), { class: "b b-p b-lg" })];
  if (st === "built" && cur.built_as) return [btn("b-g b-lg", ["Open the cut", ic("arrow-right")], () => { S.view = "review"; R.all(); })];
  if (st !== "open" || !cur.can_decide) return null;
  return [primary()];
}
function footer() {
  const side = P.host && P.host.querySelector(".pl-side");
  if (!side) return;
  const old = side.querySelector(".pl-foot");
  const st = stateOf(P.data), keepBtn = old && old.querySelector(".pl-swap");
  if (keepBtn && st === "open" && P.data.plan.can_decide) syncPrimary(keepBtn);
  else {
    const a = actions(st, P.data);
    const el = a ? h("div", { class: "pl-foot" }, a) : null;
    if (old && el) old.replaceWith(el); else if (old) old.remove(); else if (el) side.append(el);
    P.host.querySelector(".pl").classList.toggle("has-bar", !!a);
  }
  const ch = side.querySelector("[data-sec=changes]");
  if (ch) ch.replaceWith(changesSec(P.data));
  else { const s = changesSec(P.data); if (s) side.insertBefore(s, side.querySelector(".pl-addnote, .pl-blk:has(.pl-gnote)") || side.querySelector(".pl-foot")); }
}
function changesSec(d) {
  const st = stateOf(d), can = st === "open" && d.plan.can_decide;
  const list = changeList(V, shownPlan(d), can);
  if (!list.length) return null;
  const s = sec("changes", "note-pencil", "Your changes", String(list.length), () => h("ul", { class: "pl-chl" }, list.map((x) => h("li", { class: "pl-li" }, h("span", { class: "grow", text: x.text }),
    x.undo ? h("button", { type: "button", class: "pl-link", on: { click: () => { x.undo(); draw(); } } }, "Undo") : null))), { open: !can });
  s.dataset.sec = "changes";
  return s;
}

// an approved plan with no cut: what it waits for, as the fact
function waitsFor(d, cur) {
  const b = d.build || {};
  if (b.kind === "question") return b.questions.map((x) => h("div", { class: "pl-q" }, h("p", { text: x.question }),
    h("div", { class: "pl-mini" }, x.options.map((o) => btn("b-g", o, (e) => answer(e.currentTarget, x.id, o))))));
  if (b.kind === "spend") {
    const left = Math.max(0, d.spend.limit_usd - d.spend.spent_usd);
    return [h("div", { class: "pl-li" }, h("span", { class: "grow", text: "Left to spend" }), h("span", { class: "pl-num", text: usd(left) }))];
  }
  if (b.kind === "approval") return [h("p", { class: "pl-mut", text: "Waiting for your approval" }), h("div", { class: "pl-mini" }, btn("b-g", "Review it", toAgents))];
  if (b.kind === "answer") return [h("p", { class: "pl-mut", text: "Waiting for your answer" })];
  if (b.kind === "stopped") return [h("p", { class: "pl-mut", text: b.message ? `Stopped: ${b.message}` : "Stopped" })];
  return [h("p", { class: "pl-mut", text: cur.builtin ? "Not built yet" : "Waiting for the agent to start the cut" })];
}
function build(el) {
  if (el) el.classList.add("is-pending");
  api("/api/plan/build", {}).then((r) => {
    if (r.building) toast("Making the cut", { icon: "arrow-clockwise" }); else toast(r.why || "Nothing started", { icon: "info" });
    loadPlan(true);
  }).catch((x) => { fail(x); loadPlan(true); });
}
function answer(el, id, choice) {
  el.classList.add("is-pending");
  api("/api/question", { id, choice }).then(() => build(null)).catch((x) => { el.classList.remove("is-pending"); fail(x); });
}

// what happened, only when there is something to say
function callout(st, d) {
  const cur = d.plan, ch = cur.changes || {};
  if (st === "building") return h("div", { class: "pl-call" }, h("h2", {}, loader(20), "Making the cut"), h("div", { class: "pl-bar", role: "progressbar", "aria-label": "Making the cut" }, h("span", {})));
  if (st === "sent") return h("div", { class: "pl-call" }, h("h2", { text: "You asked for changes" }), ch.note ? h("p", { class: "pl-quote", text: ch.note }) : null,
    h("p", { class: "pl-row2" }, loader(20), "Sent to the agent. Its new plan replaces this one."));
  if (st === "failed") return h("div", { class: "pl-call is-danger" }, h("h2", {}, ic("warning-circle"), "Couldn't make the cut"), h("p", { text: d.build.message || "The build stopped" }));
  if (st === "stale") return h("div", { class: "pl-call" }, h("h2", { text: "Out of date" }), h("p", { text: "The project changed after this plan was made." }));
  if (st === "approved") return h("div", { class: "pl-call" }, h("h2", {}, ic("check"), "Approved"), ...waitsFor(d, cur));
  if (st === "built") return h("div", { class: "pl-call" }, h("h2", {}, ic("check"), "Cut ready"), h("p", { text: "This plan is built. Changes to the cut are made on the cut." }));
  return null;
}

function panel() {
  const side = P.host && P.host.querySelector(".pl-side");
  if (!side) return;
  const d = P.data, st = stateOf(d), pl = shownPlan(d), can = st === "open" && d.plan.can_decide;
  const eye = [];
  for (const c of pl.claims || []) {
    if (c.status !== "WATCH" && c.status !== "STOP") continue;
    const b = pl.beats.find((x) => x.id === c.beat);
    eye.push({ label: b ? role(b.role) : q(c.text), what: c.short ? c.short.replace(/\.$/, "") : c.status === "STOP" ? "Blocked" : "Check claim", stop: c.status === "STOP", to: b ? b.id : null });
  }
  pl.beats.forEach((b) => { if (b.line.origin === "generated" && !V.drop_beats.has(b.id)) eye.push({ label: role(b.role), what: "Words Luigi wrote", to: b.id }); });
  const quiet = ["building", "sent"].includes(st);
  const eyeSec = eye.length && !quiet ? sec("eye", "eye", "Needs your eye", eye[0].what, () => h("div", {}, eye.map((e) => h("button", { type: "button", class: "pl-li pl-jump", on: { click: () => (e.to ? openBeat(e.to, true) : null) } },
    h("span", { class: "pl-dot" + (e.stop ? " is-stop" : ""), "aria-hidden": "true" }), h("span", { class: "grow", text: e.what }), h("span", { class: "pl-r", text: e.label })))), { count: eye.length, open: !mobile() }) : null;
  const caps = can && d.plan.caption_style ? sec("caps", "closed-captioning", "Captions", styleName(d.plan.caption_style), null) : null;
  const cost = st === "sent" ? null : costBlock(pl, d.spend, st === "approved" && (d.build || {}).kind === "spend");
  const parts = [callout(st, d), eyeSec, sec("sound", "music-notes", "Sound", soundLine(pl), () => soundPanel(pl, can)), caps, cost, changesSec(d), noteBlock(can)].filter(Boolean);
  const foot = side.querySelector(".pl-foot");                       // the button stays where it is (see syncPrimary)
  [...side.children].forEach((x) => { if (x !== foot) x.remove(); });
  if (foot) foot.before(...parts); else side.append(...parts);
  footer();
}

const shownPlan = (d) => (P.showCut && d.plan.cut_plan ? d.plan.cut_plan.plan : d.plan.plan);

// a redraw waits while the person is typing in the plan (or has a note open) and until a press is released: a poll never
// wipes a draft, and the button is never replaced under the pointer
function busyHere() {
  const a = document.activeElement;
  return !!(P.draft || (a && P.host && P.host.contains(a) && (a.tagName === "TEXTAREA" || a.tagName === "INPUT")));
}
function afterPointer(fn) {
  if (!P.down) { requestAnimationFrame(fn); return; }
  addEventListener("pointerup", () => setTimeout(fn, 0), { once: true, capture: true });
}
function later() {
  if (P.later) return;
  P.later = true;
  const go = () => { if (busyHere()) return; P.host && P.host.removeEventListener("focusout", wait); removeEventListener("luigi-plan-idle", wait); P.later = false; draw(); };
  const wait = () => afterPointer(go);
  P.host.addEventListener("focusout", wait);
  addEventListener("luigi-plan-idle", wait);
}
function draw(force) {
  const host = P.host, d = P.data;
  if (!host) return;
  if (!force && host.firstChild && busyHere()) { later(); return; }
  const was = host.querySelector(".pl-scroll"), top = was ? was.scrollTop : 0;     // a redraw keeps the reader's place
  const focus = document.activeElement && host.contains(document.activeElement) && document.activeElement.getAttribute("aria-label");
  drawNow(host, d);
  const now = host.querySelector(".pl-scroll");
  if (now && top) now.scrollTop = top;
  if (focus) { const el = [...host.querySelectorAll("[aria-label]")].find((e) => e.getAttribute("aria-label") === focus); el && el.focus({ preventScroll: true }); }
}
function skeleton() {
  const sk = (w, hh) => h("div", { class: "pl-sk", style: { width: w, height: hh + "px" } });
  return h("div", { class: "pl-scroll" }, h("div", { class: "pl", "aria-busy": "true" }, h("header", { class: "pl-hd" }, h("h1", { text: "Plan" }), badge("pl-chip", loader(12), "Loading the plan")),
    h("div", { class: "pl-grid" }, h("div", {}, sk("100%", 40), h("div", { class: "pl-skrows" }, [0, 1, 2, 3].map(() => h("div", { class: "pl-skrow" }, h("span"), sk("72px", 128), h("div", { class: "pl-skl" }, sk("30%", 12), sk("90%", 16), sk("70%", 16)))))),
      h("div", { class: "pl-side pl-skside" }, sk("60%", 14), sk("80%", 14), sk("100%", 44)))));
}
function drawNow(host, d) {
  if (!d) { host.replaceChildren(skeleton()); return; }
  const cur = d.plan;
  if (!cur) { host.replaceChildren(h("div", { class: "empty fill" }, ic("list-checks"), h("b", { text: "No plan yet" }))); return; }
  const st = stateOf(d), can = st === "open" && cur.can_decide;
  P.shown = cur.version;                  // the plan on screen: a decision names it, and is refused if the plan changed since
  let pl = shownPlan(d);
  V = can ? P.ch : recorded(cur, pl, st);
  if (!can && !P.showCut && pl.shown_beats && pl.shown_beats.length) pl = { ...pl, beats: pl.shown_beats };    // approved: the beats as they were shown, removed ones included
  const claimsBy = {};
  for (const c of pl.claims || []) if (c.status === "WATCH" || c.status === "STOP") (claimsBy[c.beat] = claimsBy[c.beat] || []).push(c);
  const live = pl.beats.filter((b) => !V.drop_beats.has(b.id));
  const ends = pl.beats.flatMap((b) => b.titles.filter((t) => t.role === "cta"));
  const why = st === "open" ? cur.why || [] : [];
  const head = h("header", { class: "pl-hd" }, h("h1", { text: "Plan" }), chip(st), why.map((w) => badge("pl-why", w)), h("span", { class: "pl-meta", text: `${live.length} beats · ${secs(live.reduce((n, b) => n + b.seconds, 0))}` }),
    cur.cut_plan ? h("button", { type: "button", class: "pl-link pl-hdl", on: { click: () => { P.showCut = !P.showCut; draw(); } } }, P.showCut ? "Back to the new plan" : "See the cut's plan") : null);
  let at = 0;
  P.mk = {};
  const rows = h("ol", { class: "pl-beats" }, pl.beats.map((b, i) => { const t = at, mk = () => beatRow(b, i, pl, can, claimsBy[b.id] || [], t); P.mk[b.id] = mk; if (!V.drop_beats.has(b.id)) at += b.seconds; return mk(); }),
    ends.length ? endRow(ends, pl.beats.length + 1, can) : null);
  const side = h("aside", { class: "pl-side", id: "pl-side", "aria-label": "Decision" });
  host.replaceChildren(h("div", { class: "pl-scroll", data: { sk: "plan" } }, h("div", { class: "pl" + (st === "sent" ? " is-sent" : ""), data: { st } }, head,
    h("div", { class: "pl-grid" }, h("section", { class: "pl-left", "aria-label": "Beats" }, seqStrip(pl), rows), side))));
  panel();
}
// one beat drawn again in place (its note marks), keeping focus where it went
function refreshRow(id, to) {
  const old = id && document.getElementById(`beat-${id}`), mk = P.mk[id];
  if (!old || !mk) return;
  const a = document.activeElement, keep = (to && old.contains(to) ? to : a && old.contains(a) ? a : null);
  if (keep && (keep.tagName === "TEXTAREA" || keep.tagName === "INPUT")) return;      // still writing in this beat
  const label = keep && keep.getAttribute("aria-label");
  const el = mk();
  old.replaceWith(el);
  if (label) { const f = [...el.querySelectorAll("[aria-label]")].find((x) => x.getAttribute("aria-label") === label); f && f.focus({ preventScroll: true }); }
}
// read-only states show what the person changed, as recorded with the plan
function recorded(cur, pl, st) {
  const ch = (P.showCut ? {} : cur.changes) || {};
  const hook = ch.hook && st !== "sent" ? ((cur.plan.beats || [])[0] || { line: {} }).line.text : "";
  return { drop_beats: new Set(ch.drop_beats || []), drop_cutaways: new Set(ch.drop_cutaways || []), hook: ch.hook || "", hookText: hook || "", texts: { ...(ch.texts || {}) },
    was: ch.was || {}, notes: { ...(ch.notes || {}) }, note: ch.note || "", sound: { ...(ch.sound || {}) } };
}

export function renderPlan(main) {
  if (P.host && main.firstElementChild === P.host) { draw(); loadPlan(); return; }    // the app redrew around the plan: it stays, drafts and focus with it
  P.host = h("div", { class: "pl-wrap" });
  main.replaceChildren(P.host);
  draw(true);
  loadPlan();
}
// the app shows only the plan while there is no cut to review yet (B6.5 plan v2)
export const planOnly = () => { const p = S.data && S.data.plan; return !!(p && p.state === "waiting" && !S.data.proposal && !(S.data.timeline && S.data.timeline.duration > 0) && S.leftPlan !== p.id); };
// to the Agents tab: approvals, questions and spend requests. Leaving a waiting plan is remembered for that plan only.
export function toAgents() { S.leftPlan = S.data.plan && S.data.plan.id; S.tab = "agents"; S.versions = false; S.view = "review"; R.all(); }
export function asksBtn() {
  const n = (S.data && S.data.asks) || 0;
  return n ? h("button", { type: "button", class: "b b-g", title: "Approvals, questions and spend requests", data: { fk: "h:asks" }, on: { click: toAgents } }, ic("hourglass-medium"), "Agents", h("span", { class: "cntb", text: String(n) })) : null;
}
export const planWaiting = () => !!(S.data && S.data.plan && S.data.plan.state === "waiting");
export function planButton(go) {
  const p = S.data && S.data.plan;
  return h("button", { type: "button", class: "b b-g", "aria-pressed": String(S.view === "plan"), title: "Plan", data: { fk: "h:plan" }, on: { click: go } },
    ic("list-checks"), "Plan", p && p.state === "waiting" ? h("span", { class: "cntb pl-cntb", text: "1" }) : null);
}
addEventListener("pointerdown", () => { P.down = true; }, true);
addEventListener("pointerup", () => { P.down = false; }, true);
addEventListener("pointercancel", () => { P.down = false; }, true);
document.addEventListener("keydown", (e) => {
  if (S.view !== "plan" || e.defaultPrevented) return;
  const mine = typing(e) && e.target.closest && e.target.closest(".pl-wrap, .pl-notep");      // the plan's own fields: the shortcut works there too
  if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && !e.repeat && (!typing(e) || mine) && !document.querySelector("dialog[open]")) { if (approveKey()) e.preventDefault(); return; }
  if (e.key === "Escape" && P.open && !typing(e)) { e.preventDefault(); P.open = null; draw(); }
});

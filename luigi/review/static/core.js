// Shared pieces of the review page: DOM builder, icons, the API call, state, toasts and popovers.
// The page's Content-Security-Policy allows no inline style or script, so styles are always set through the DOM.
import { ICONS } from "/static/icons.js";

export const TOKEN = document.querySelector('meta[name="luigi-token"]').content;

export const S = {
  open: new Set(),          // disclosures the reader opened; they stay open across re-renders
  data: null,          // {project, timeline, notes, versions, proposal, job} from /api/state
  tl: null,            // the timeline on screen (the head, or an older version being viewed)
  view: "review",      // review | compare | finish
  tab: "changes",      // changes | agents | transcript (narrow screens)
  sel: null,           // the current target: {kind: shot|range|caption|region, ...}
  tool: "select",      // select | range
  region: false,       // drawing a box on the frame
  versions: false,     // the versions pane is open
  editing: null,       // caption id being edited inline
  zoom: 1,
  folded: false,
  t: 0,
  safe: false,
  dead: false,
  seenJobs: new Set(),
  rangeIn: null,       // "[" pressed: where a keyboard range starts
  keys: true,          // single-key shortcuts (can be turned off in the shortcuts list)
  editDraft: "",
  pending: [],         // fixes made here that are not in a preview yet: [{kind, id, text | out | preset, was, label, notes}]
  cmp: null,           // {a, b}: two versions picked to compare (null: the waiting change against the version it sits on)
  cmpData: null,
  zone: "",            // which platform's safe zones are drawn over the picture ("" for none)
  theme: "",           // "light" | "dark" | "" (follow the system)
  layout: {},          // sizes the reader dragged: {left, right, tl}
  live: true,          // captions drawn live over the caption-free picture (false: the rendered captions)
  openRow: null,       // the row of the Changes list whose details are open
  sections: {},        // which folded sections of the Changes list this reader opened: {closed, versions}
  noteEdit: null,      // the note being reworded
  noteDraft: null,     // its words as typed so far (kept across re-renders)
};
// A link Luigi opened on one item (`#agents`, `#plan`, `#compare`) starts there (3 Dec 2026: never point at a page without opening it).
{ const want = (location.hash || "").slice(1); if (want === "agents" || want === "changes") S.tab = want; else if (want === "plan" || want === "compare") S.view = want; }
try { S.zone = localStorage.getItem("luigi.zone") || ""; S.theme = localStorage.getItem("luigi.theme") || ""; S.layout = JSON.parse(localStorage.getItem("luigi.layout") || "{}") || {}; } catch (e) { /* private window */ }
export const save = (k, v) => { try { if (v === "" || v == null) localStorage.removeItem(k); else localStorage.setItem(k, typeof v === "string" ? v : JSON.stringify(v)); } catch (e) { /* private window */ } };
// theme: the system's unless the reader chose; the choice is remembered
const sysDark = matchMedia("(prefers-color-scheme: dark)");
export const isDark = () => (S.theme ? S.theme === "dark" : sysDark.matches);
export function applyTheme() { document.documentElement.dataset.theme = isDark() ? "dark" : "light"; }
// the switch in the header: light to dark and back, as one cross-fade
export function toggleTheme(after) {
  const flip = () => { S.theme = isDark() ? "light" : "dark"; save("luigi.theme", S.theme); applyTheme(); after && after(); };
  if (document.startViewTransition && !reduced()) document.startViewTransition(flip); else flip();
}
// a panel that has just opened: one short entrance, never replayed by a re-render of the same panel
export function enter(el, key, slot) {
  if (enter.seen[slot] !== key) { enter.seen[slot] = key; if (!enter.first[slot]) enter.first[slot] = true; else el.classList.add("enter"); }
  return el;
}
enter.seen = {}; enter.first = {};
applyTheme();
sysDark.addEventListener("change", () => { if (!S.theme) { applyTheme(); R.header && R.header(); } });
try { const v = JSON.parse(localStorage.getItem("luigi.sections") || "{}"); S.sections = v && typeof v === "object" && !Array.isArray(v) ? { closed: v.closed === true, versions: v.versions === true } : {}; } catch (e) { /* private window */ }
try { S.live = localStorage.getItem("luigi.live") !== "off"; } catch (e) { /* private window */ }
try { S.keys = localStorage.getItem("luigi.keys") !== "off"; } catch (e) { /* private window */ }
export const R = {};   // render functions registered by the other modules
export const curly = (s) => String(s).replace(/"([^"]*)"/g, "\u201c$1\u201d");   // quoted words on screen use proper quote marks

export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k === "style") for (const [p, x] of Object.entries(v)) el.style.setProperty(p, x);
    else if (k === "on") for (const [e, fn] of Object.entries(v)) el.addEventListener(e, fn);
    else if (k === "data") for (const [d, x] of Object.entries(v)) el.dataset[d] = x;
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, v);
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}

const svgNS = "http://www.w3.org/2000/svg";
const iconCache = {};
export function ic(name, cls) {
  if (!iconCache[name]) {
    const t = document.createElement("template");
    t.innerHTML = `<svg xmlns="${svgNS}" class="icon" viewBox="0 0 256 256" aria-hidden="true" focusable="false">${ICONS[name] || ""}</svg>`;
    iconCache[name] = t.content.firstChild;
  }
  const n = iconCache[name].cloneNode(true);
  if (cls) n.classList.add(cls);
  return n;
}

export const tc = (s) => {
  s = Math.max(0, Number(s) || 0);
  const tenths = Math.round(s * 10);
  return `${Math.floor(tenths / 600)}:${String(Math.floor(tenths / 10) % 60).padStart(2, "0")}.${tenths % 10}`;
};
export const clock = (iso) => {
  const d = new Date(iso);
  return isNaN(d) ? "" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
};
export const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
export const media = (url) => `${url}?t=${encodeURIComponent(TOKEN)}`;
export const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body === undefined
      ? { headers: { "X-Luigi-Token": TOKEN } }
      : { method: "POST", headers: { "X-Luigi-Token": TOKEN, "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) {
    S.dead = true;
    R.banners && R.banners();
    throw new Error("Luigi review has stopped answering.");
  }
  let data = {};
  try { data = await res.json(); } catch (e) { /* an empty body is fine */ }
  const stale = res.status === 401;                    // the server was restarted: this page's key is old
  if (S.dead !== stale) { S.dead = stale; R.banners && R.banners(); }
  if (!res.ok) {
    const err = new Error(data.error || "That did not work.");
    err.code = data.code; err.status = res.status;
    throw err;
  }
  return data;
}

// ---------- toasts, after Sonner (emilkowal.ski): small, one short line, stacked in the bottom right corner above the
// timeline (never over the transcript or the transport), gone by themselves, dismissed by a click or a
// swipe, with a button only where there is something to take back or open. The host exists from the start so
// screen readers hear the first one; errors are alerts.
const toastHost = h("ol", { class: "toasts", "aria-live": "polite", "aria-label": "Notifications" });
document.body.append(toastHost);
const liveToasts = () => [...toastHost.children].filter((e) => !e.classList.contains("out"));
const restack = () => { let y = 0; liveToasts().reverse().forEach((e, i) => { e.style.setProperty("--i", String(i)); e.style.setProperty("--y", y + "px"); y += e.offsetHeight + 8; e.classList.toggle("front", i === 0); e.classList.toggle("deep", i > 2); e.setAttribute("aria-hidden", String(i > 2)); }); };
let stackOpen = false, leaveT = 0;
// the stack opens while the pointer or the keyboard is on it, and nothing in it times out meanwhile
const holdAll = () => { clearTimeout(leaveT); stackOpen = true; toastHost.classList.add("open"); for (const e of toastHost.children) e._hold && e._hold(); };
const armAll = () => { stackOpen = false; toastHost.classList.remove("open"); for (const e of liveToasts()) e._arm && e._arm(); };
const leaveSoon = () => { clearTimeout(leaveT); leaveT = setTimeout(() => { if (!toastHost.querySelector(".toast:hover") && !toastHost.contains(document.activeElement)) armAll(); }, 140); };   // the gaps between opened toasts are crossed without the stack shutting
export function toast(text, opts = {}) {
  text = String(text).replace(/\.$/, "");
  const twin = liveToasts().find((e) => (opts.id ? e._id === opts.id : e._text === text && !e._run));     // the same thing said again replaces the first, it does not stack
  if (twin) twin.remove();
  const el = h("li", { class: "toast" + (opts.bad ? " bad" : opts.ok ? " ok" : ""), role: opts.bad ? "alert" : null }, ic(opts.bad ? "warning-circle" : opts.icon || (opts.ok ? "check-circle" : "info")), h("span", { text }));
  el._id = opts.id || null; el._text = text;
  let timer;
  const close = (dir) => {
    if (el.classList.contains("out")) return;
    clearTimeout(timer);
    const hadFocus = el.contains(document.activeElement);
    if (dir) el.style.setProperty("--x", dir * 120 + "px");
    el.classList.add("out"); restack();
    setTimeout(() => el.remove(), reduced() ? 0 : 160);
    if (!liveToasts().length) armAll(); else if (stackOpen) leaveSoon();
    if (hadFocus && document.activeElement) document.activeElement.blur();
  };
  if (opts.action) {
    const run = () => { close(); opts.onAction(); };
    el.append(h("button", { type: "button", data: { fk: "toast" }, "aria-keyshortcuts": opts.key || null, on: { click: (e) => { e.stopPropagation(); run(); } } }, opts.action, opts.key ? kbd(opts.key) : null));
    if (opts.key) { el._key = opts.key.toLowerCase(); el._run = run; }       // reachable from the keyboard without taking focus away from what the reader is doing
  }
  const arm = () => { clearTimeout(timer); timer = setTimeout(close, opts.bad ? 7000 : opts.action ? 8000 : 3500); };
  el._arm = arm; el._hold = () => clearTimeout(timer); el._at = performance.now();
  el.addEventListener("pointerenter", holdAll); el.addEventListener("pointerleave", leaveSoon);
  el.addEventListener("keydown", (e) => { if (e.key === "Escape" || e.key === "Delete") { e.stopPropagation(); close(); } });
  // a click dismisses; so does a sideways swipe
  let down = null;
  el.addEventListener("pointerdown", (e) => { if (e.target.closest("button")) return; down = { x: e.clientX, id: e.pointerId }; el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointermove", (e) => { if (down) { const dx = e.clientX - down.x; el.style.setProperty("--x", dx + "px"); el.classList.toggle("drag", Math.abs(dx) > 4); } });
  el.addEventListener("pointerup", (e) => { if (!down) return; const dx = e.clientX - down.x; down = null; el.classList.remove("drag"); if (Math.abs(dx) > 48) close(Math.sign(dx)); else if (Math.abs(dx) < 4) close(); else el.style.setProperty("--x", "0px"); });
  el.addEventListener("pointercancel", () => { down = null; el.classList.remove("drag"); el.style.setProperty("--x", "0px"); });
  toastHost.append(el);
  for (let over = liveToasts().length - 5; over > 0; over--) {       // five at most: a plain message goes before one with a button or an error
    const all = liveToasts().slice(0, -1), pick = all.find((e) => !e.querySelector("button") && !e.classList.contains("bad")) || all[0];
    pick && pick.remove();
  }
  restack();
  if (stackOpen) el._hold(); else arm();                             // arriving under the pointer, it waits like the rest
  return close;
}
toastHost.addEventListener("focusin", holdAll); toastHost.addEventListener("focusout", leaveSoon);
export function clearToasts() { toastHost.replaceChildren(); armAll(); }
// a plain message about a moment that has passed (no action on it) goes when the page moves on
export function dropStale() { if (stackOpen) return; for (const el of liveToasts()) if (!el.querySelector("button") && !el.classList.contains("bad") && performance.now() - (el._at || 0) > 1200) el.remove(); restack(); }
// The key of a toast on screen (Z for Undo): the newest one showing that has it. True when it was used.
export function toastShortcut(k) { const el = liveToasts().reverse().find((e) => !e.classList.contains("deep") && e._key === k.toLowerCase()); if (!el) return false; el._run(); return true; }
export const fail = (e) => { toast(e.message || "That did not work.", { bad: true }); if (e.status === 409 && R.reload) R.reload(); };

// Re-rendering replaces nodes. Keep the reader where they were: the same control focused, the same lists scrolled.
export function keepFocus(fn) {
  const a = document.activeElement;
  const key = a && a !== document.body ? (a.dataset && a.dataset.fk) || (a.id ? "#" + a.id : null) : null;
  const scrolls = [...document.querySelectorAll("[data-sk]")].map((e) => [e.dataset.sk, e.scrollTop]);
  fn();
  for (const [k, v] of scrolls) { const e = document.querySelector(`[data-sk="${k}"]`); if (e) e.scrollTop = v; }
  if (key && (!document.activeElement || document.activeElement === document.body || !document.activeElement.isConnected)) {
    const e = key[0] === "#" ? document.getElementById(key.slice(1)) : document.querySelector(`[data-fk="${CSS.escape(key)}"]`);
    if (e) e.focus({ preventScroll: true });
  }
}

// ---------- popover: one open at a time, opens from its trigger, closes on Escape or a click outside
let openPop = null;
export function closePop() {
  if (!openPop) return;
  const { el, trigger, onClose } = openPop;
  openPop = null;
  el.removeAttribute("data-open");
  trigger && trigger.setAttribute("aria-expanded", "false");
  setTimeout(() => el.remove(), reduced() ? 0 : 130);
  onClose && onClose();
}
export function popover(trigger, content, opts = {}) {
  if (openPop && openPop.trigger === trigger) { closePop(); return null; }
  closePop();
  const el = h("div", { class: "popover " + (opts.class || ""), role: opts.role || "dialog", "aria-label": opts.label || null }, content);
  document.body.append(el);
  const r = trigger.getBoundingClientRect();
  const w = el.offsetWidth, hgt = el.offsetHeight;
  const right = Math.max(8, innerWidth - r.right);
  const below = r.bottom + 8 + hgt <= innerHeight - 8 || r.top < hgt + 16;
  const under = opts.below ? opts.below.getBoundingClientRect().bottom : 0;      // never on top of the banner's own buttons
  if (opts.left) el.style.left = Math.max(8, Math.min(r.left, innerWidth - w - 8)) + "px";      // opens from the trigger's left edge
  else el.style.right = (opts.dock != null ? opts.dock : Math.min(right, Math.max(8, innerWidth - w - 8))) + "px";
  el.style.top = (below ? Math.max(r.bottom, under) + 8 : r.top - hgt - 8) + "px";
  el.style.transformOrigin = `calc(100% - ${Math.min(r.width / 2, 40)}px) ${below ? "top" : "bottom"}`;
  const top = parseFloat(el.style.top);
  const floor = opts.above ? opts.above.getBoundingClientRect().top : innerHeight;    // never over what it is about (the transport and the timeline)
  el.style.maxHeight = Math.max(200, (below ? Math.min(floor, innerHeight) - top - 8 : r.top - 16)) + "px";
  trigger.setAttribute("aria-expanded", "true");
  openPop = { el, trigger, onClose: opts.onClose };
  requestAnimationFrame(() => el.setAttribute("data-open", ""));
  const first = el.querySelector("button, [href], input, [tabindex]");
  first && first.focus({ preventScroll: true });
  return el;
}
export const popIsOpen = (trigger) => !!openPop && openPop.trigger === trigger;
export const popEl = () => openPop && openPop.el;
document.addEventListener("pointerdown", (e) => {
  if (openPop && !openPop.el.contains(e.target) && !openPop.trigger.contains(e.target)) closePop();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && openPop) { const t = openPop.trigger; e.stopPropagation(); e.preventDefault(); closePop(); t && t.focus(); }
}, true);

export const btn = (cls, label, onClick, extra = {}) =>
  h("button", { type: "button", class: "b " + cls, on: { click: onClick }, ...extra }, label);
export const iconBtn = (name, label, onClick, extra = {}) =>
  h("button", { type: "button", class: "b b-i", "aria-label": label, title: label, on: { click: onClick }, ...extra }, ic(name));
// a toggle's icon is outlined when off and filled when on, wherever a filled drawing exists
export const icT = (name, on) => ic(on && ICONS[name + "-fill"] ? name + "-fill" : name);
// A divider between two panels: drag it, or focus it and use the arrow keys; a double click puts it back.
export function splitter(axis, opts) {
  const el = h("div", { class: "split split-" + axis, role: "separator", tabindex: "0", "aria-orientation": axis === "x" ? "vertical" : "horizontal", "aria-label": opts.label, title: "Drag to resize. Double click to reset." });
  const clamp = (v) => Math.round(Math.max(opts.min(), Math.min(opts.max(), v)));
  const put = (v, done) => { const x = clamp(v); el.setAttribute("aria-valuenow", String(x)); opts.set(x, done); };
  let drag = null;
  el.addEventListener("pointerdown", (e) => { if (e.button !== 0) return; e.preventDefault(); el.focus({ preventScroll: true }); el.setPointerCapture(e.pointerId); drag = { p: axis === "x" ? e.clientX : e.clientY, v: opts.get() }; el.classList.add("on"); });
  el.addEventListener("pointermove", (e) => { if (drag) put(drag.v + ((axis === "x" ? e.clientX : e.clientY) - drag.p) * (opts.dir || 1)); });
  for (const ev of ["pointerup", "pointercancel", "lostpointercapture"]) el.addEventListener(ev, () => { if (!drag) return; drag = null; el.classList.remove("on"); put(opts.get(), true); });
  el.addEventListener("keydown", (e) => {
    const d = { ArrowLeft: -16, ArrowRight: 16, ArrowUp: -16, ArrowDown: 16 }[e.key];
    if (d == null || (axis === "x") !== (e.key === "ArrowLeft" || e.key === "ArrowRight")) return;
    e.preventDefault(); e.stopPropagation(); put(opts.get() + d * (opts.dir || 1), true);
  });
  el.addEventListener("dblclick", () => opts.reset());
  return el;
}
export const kbd = (k) => h("span", { class: "kbd", text: k });
export const badge = (cls, ...kids) => h("span", { class: "bd " + cls }, kids);
export const typing = (e) => {
  const t = e.target;
  return t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable);
};

// ---------- tooltips: wait 300ms the first time, then follow at once along the same toolbar (no animation after
// the first). Any element with a title gets one; the title moves to data-tip so the browser does not show its own.
let tipEl = null, tipTimer = 0, tipFor = null, tipWarm = 0;
function hideTip() {
  clearTimeout(tipTimer);
  if (tipEl) { tipEl.remove(); tipEl = null; tipWarm = performance.now(); }
  tipFor = null;
}
export function tipCheck() { if (tipFor && !tipFor.isConnected) hideTip(); }   // its control was re-rendered away
function showTip(target) {
  const text = target.dataset.tip;
  if (!text || !target.isConnected) return;
  const m = text.match(/^(.*?)\s*\(([^()]{1,12})\)$/);
  const warm = performance.now() - tipWarm < 400;
  tipEl = h("div", { class: "tip float" + (warm ? " instant" : ""), role: "tooltip" }, m ? [m[1], kbd(m[2])] : text);
  document.body.append(tipEl);
  const r = target.getBoundingClientRect(), w = tipEl.offsetWidth, hh = tipEl.offsetHeight;
  const above = r.top - hh - 8 >= 4;
  if (target.dataset.tipside === "left" && r.left - w - 8 >= 4) {                  // beside the control, so it does not cover the row above
    tipEl.style.left = r.left - w - 8 + "px";
    tipEl.style.top = r.top + r.height / 2 - hh / 2 + "px";
    tipEl.style.transformOrigin = "100% 50%";
  } else {
    tipEl.style.left = Math.max(6, Math.min(innerWidth - w - 6, r.left + r.width / 2 - w / 2)) + "px";
    tipEl.style.top = (above ? r.top - hh - 8 : r.bottom + 8) + "px";
    tipEl.style.transformOrigin = above ? "50% 100%" : "50% 0";
  }
  requestAnimationFrame(() => tipEl && tipEl.setAttribute("data-open", ""));
}
function armTip(e) {
  const t = e.target.closest && e.target.closest("[title], [data-tip]");
  if (!t) return;
  if (t.hasAttribute("title")) { t.dataset.tip = t.getAttribute("title"); t.removeAttribute("title"); }
  if (t === tipFor) return;
  hideTip();
  tipFor = t;
  if (performance.now() - tipWarm < 400) showTip(t); else tipTimer = setTimeout(() => showTip(t), 300);
}
if (matchMedia("(hover: hover) and (pointer: fine)").matches) {
  document.addEventListener("pointerover", armTip);
  document.addEventListener("pointerout", (e) => { if (tipFor && !tipFor.contains(e.relatedTarget)) hideTip(); });
}
document.addEventListener("focusin", (e) => { if (e.target.matches && e.target.matches(":focus-visible")) armTip(e); });
document.addEventListener("focusout", hideTip);
document.addEventListener("pointerdown", hideTip, true);
document.addEventListener("keydown", hideTip, true);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); }, true);
addEventListener("scroll", hideTip, true);

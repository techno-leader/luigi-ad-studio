// Luigi review: live captions. The viewer plays the render's caption-free picture and this module draws the captions
// over it, from the project's own words and the numbers the engine sets each style with (font file, size, colours,
// position, how the spoken word shows). A change of words or of style therefore shows at once, with no render.
// What is exact and what is drawn by eye is said on the page (the chip beside the picture, the style tiles).
// Everything is laid out on the engine's own 1080-wide frame and scaled to the picture with one transform.
import { S, h, media } from "/static/core.js";

const fonts = new Map();              // "Family|i" -> the CSS family name, once its file is asked for
let cfg = null;                       // what the page tells us: {text(line), style(), canEdit(), commit(line, text), playing()}
let layer = null, canvas = null, block = null, ro = null;
let shown = { key: null, li: -2, wi: -2, line: null }, words = [], spans = [], editing = null;
// The engine's own pages for the captions as they stand (style and unsent words included): which words share a page,
// when, at what size, broken where. Asked from the server whenever the style or the words change; until the answer
// is here, and while a caption is being typed, the page lays the words out itself.
const layouts = new Map();            // key -> pages | "wait" | "none"
let layKey = "";
function pagesNow() {
  const st = cfg.style(), texts = cfg.texts ? cfg.texts() : {};
  layKey = `${S.tl.revision}|${st.id}|${JSON.stringify(texts)}`;
  const have = layouts.get(layKey);
  if (have === undefined && cfg.layout) {
    const key = layKey;
    layouts.set(key, "wait");
    if (layouts.size > 40) layouts.delete(layouts.keys().next().value);
    cfg.layout(st.id, texts).then((r) => { layouts.set(key, r.pages); lastGood = { style: st.id, pages: r.pages }; if (key === layKey) refresh(); },
      (e) => { layouts.set(key, "none"); if (!e || e.status !== 400) setTimeout(() => { if (layouts.get(key) === "none") layouts.delete(key); }, 5000); });      // a refusal stands; anything else is asked again
  }
  if (Array.isArray(have)) return have;
  return have !== "none" && lastGood && lastGood.style === st.id ? lastGood.pages : null;       // while the answer for changed words is on its way, the pages just shown stay (no flicker)
}
let lastGood = null;

const strip = (w) => w.replace(/[.,;:]+(?=["')\]]*$)/, "");
function face(family, italic) {
  const info = (S.data.live.fonts || {})[family];
  if (!info) return "sans-serif";
  const it = !!(italic && info.italic), key = family + (it ? "|i" : ""), name = "lg-" + family;
  if (!fonts.has(key)) {
    fonts.set(key, name);
    try {
      const ff = new FontFace(name, `url("${media(it ? info.italic : info.upright)}")`, { style: it ? "italic" : "normal", weight: "100 900" });
      document.fonts.add(ff);
      ff.load().then(() => refresh(), () => {});                 // drawn in the fallback until the file is here
    } catch (e) { /* no FontFace: the fallback stays */ }
  }
  return `"${name}", sans-serif`;
}
// the words of a line with their times. Changed words have no times of their own yet: they share the caption's time
// by length, which is what a reader sees until the render sets them.
function wordsOf(line, text) {
  if (text === line.text && line.words.length) return line.words.map((w) => ({ w: w.w, a: w.a, b: w.b }));
  const parts = text.split(/\s+/).filter(Boolean), total = parts.reduce((n, p) => n + p.length + 1, 0) || 1;
  let at = line.a;
  return parts.map((p) => { const d = ((p.length + 1) / total) * (line.b - line.a); const o = { w: p, a: at, b: at + d }; at += d; return o; });
}
const lineAt = (t) => S.tl.lines.findIndex((l, i, all) => t >= l.a - (i && all[i - 1].b > l.a - 0.02 ? 0.001 : 0.02) && t < l.b - 0.001);

export function available() { return !!(S.tl && S.tl.video && S.tl.video.clean && S.data.live && S.data.live.standard); }
export function mount(config) {
  cfg = config;
  if (ro) ro.disconnect();
  canvas = h("div", { class: "capcv" });
  layer = h("div", { class: "capov", "aria-hidden": "true" }, canvas);
  const [cw, ch] = S.tl.video.canvas || [1080, 1920];
  canvas.style.width = cw + "px"; canvas.style.height = ch + "px";
  ro = new ResizeObserver(() => { if (layer.clientWidth) canvas.style.transform = `scale(${layer.clientWidth / cw})`; });
  ro.observe(layer);
  shown = { key: null, li: -2, wi: -2 }; block = null; editing = null;
  return layer;
}
export function refresh() { shown.key = null; if (layer && layer.isConnected) tick(S.t); }
export const isEditing = () => !!editing;

function place() {                     // where the engine puts the block: its style's height, kept inside the safe area
  if (!block) return;
  const d = cfg.style().draw, v = S.tl.video, [, ch] = v.canvas || [1080, 1920], [, y0, , y1] = v.safe || [0, 0, 1080, ch];
  const hgt = block.offsetHeight, padv = d.tablet ? 0.35 * d.px : 0;
  const cy = d.y_of === "safe" ? y0 + (y1 - y0) * d.y : d.y * ch;
  block.style.top = Math.round(Math.min(Math.max(cy - hgt / 2, y0 + padv), y1 - hgt - padv)) + "px";
}
function build(line, li, pg) {
  const st = cfg.style(), d = st.draw, v = S.tl.video, text = cfg.text(line);
  const [cw] = v.canvas || [1080, 1920], [x0, , x1] = v.safe || [0, 0, cw, 0];
  const page = pg ? null : st.rendered && text === line.text ? (v.pages || {})[line.id] : null;       // as the engine set this very page, when nothing about it has changed
  const px = pg ? pg.px : page ? page.px : d.px, maxw = (x1 - x0 - 2 * d.pad) * d.width;
  words = pg ? pg.words : wordsOf(line, text);
  const weak = d.two_tier ? new Set(S.data.live.weak || []) : null;
  spans = words.map((w) => {
    const t = !pg && d.punctuation === "strip" ? strip(w.w) : w.w;
    const el = h("span", { class: "cw" + (weak && weak.has(t.toLowerCase().replace(/[.,!?]/g, "")) ? " weak" : ""), text: t });
    if (el.classList.contains("weak")) el.style.fontFamily = face("Open Sans", true);
    if (d.stroke) { el.style.setProperty("-webkit-text-stroke", `${2 * d.stroke}px ${d.stroke_colour}`); }      // the outline grows outwards over the gap, as the engine draws it: the words keep their own spacing
    return el;
  });
  let kids = [];
  const counts = pg ? pg.lines.map((l) => l.length) : page && page.lines ? page.lines.map((s) => s.split(" ").filter(Boolean).length) : null;
  if (counts && counts.reduce((a, b) => a + b, 0) === spans.length) {                      // the engine's own line breaks
    let k = 0;
    kids = counts.map((n) => { const row = h("span", { class: "cl" }); for (let i = 0; i < n; i++) row.append(spans[k++], i < n - 1 ? " " : ""); return row; });
  } else spans.forEach((el, i) => kids.push(el, i < spans.length - 1 ? " " : ""));
  const inner = h("span", { class: "capin" }, kids);
  block = h("div", { class: `capbk m-${d.mode}` + (d.tablet ? " tablet" : "") + (!pg && d.hook_single > 0 && line.a < d.hook_single && spans.length > 1 ? " single" : "") + (counts ? " set" : "") + (cfg.canEdit() ? " can" : "") }, inner);
  const s = block.style;
  s.left = Math.round((x0 + x1) / 2 - maxw / 2) + "px"; s.width = Math.round(maxw) + "px";
  s.fontFamily = face(d.family, d.italic); s.fontSize = px + "px"; s.fontWeight = String(d.weight); s.fontStyle = d.italic ? "italic" : "normal";
  s.lineHeight = String(d.lh || d.line_height); s.letterSpacing = d.tracking ? d.tracking / 1000 + "em" : "normal";
  s.textTransform = d.case === "upper" ? "uppercase" : d.case === "lower" ? "lowercase" : "none";
  s.color = d.colour;
  s.setProperty("--cap-hi", d.hi); s.setProperty("--cap-box-text", d.box_text); s.setProperty("--cap-tablet", d.tablet || "transparent");
  s.setProperty("--cap-w-act", String(Math.min(800, d.weight + 200)));
  const shade = d.y_of === "safe" || !d.stroke ? d.shadow : 0;                            // the engine sets a preset's shadow from the picture behind it: drawn here at the style's own ceiling
  if (shade > 0 && !d.tablet) s.filter = `drop-shadow(0 5px 10px rgba(0,0,0,${shade.toFixed(2)}))`;
  if (cfg.playing() && d.in !== "cut") { block.classList.add("in-" + d.in); spans.forEach((el, i) => el.style.setProperty("--i", String(i))); }
  else if (d.in === "word_build") block.classList.add("in-word_build");
  canvas.replaceChildren(block);
  place();
  shown.li = li; shown.line = line; shown.wi = -2;
}
export function tick(t) {
  if (!layer || !cfg || editing || !layer.isConnected || !available()) return;      // a late answer for a picture that is no longer on screen draws nothing
  const lines = S.tl.lines, st = cfg.style();
  let li = lineAt(t), line = li >= 0 ? lines[li] : null, pg = null;
  const pages = pagesNow();
  if (pages && !(line && cfg.drafting && cfg.drafting(line))) {      // the engine's pages decide what is on screen, unless this caption is being typed right now
    pg = pages.find((p) => t >= p.a - 0.001 && t < p.b - 0.001) || null;
    if (pg) { li = lines.findIndex((l) => l.id === pg.cap); if (li < 0) li = lines.findIndex((l) => pg.a < l.b); line = li >= 0 ? lines[li] : null; }
    else line = null;
  }
  const key = line ? `${line.id}\n${pg ? "page " + pg.a : cfg.text(line)}\n${st.id}\n${cfg.canEdit()}\n${pg ? layKey : ""}` : "";
  if (key !== shown.key) {
    shown.key = key;
    if (!line) { canvas.replaceChildren(); block = null; shown.li = -1; shown.line = null; return; }
    build(line, li, pg);
  }
  if (!line) return;
  let wi = -1;
  for (let i = 0; i < words.length; i++) if (words[i].a <= t + 1e-6) wi = i;                // the last word begun: the active one until the next begins
  if (wi !== shown.wi) {
    shown.wi = wi;
    spans.forEach((el, i) => { el.classList.toggle("act", i === wi); el.classList.toggle("said", i <= wi); });
  }
}
// ---------- editing on the picture: click the caption, type, Enter. The words on the frame are the field.
export function hit(x, y) {
  if (!block || editing || !cfg.canEdit()) return null;
  const r = block.firstChild.getBoundingClientRect();
  return x >= r.left - 6 && x <= r.right + 6 && y >= r.top - 6 && y <= r.bottom + 6 ? shown.line : null;
}
export function hover(on) { if (block) block.classList.toggle("hov", !!on); }
export function edit(id, draft) {
  const line = S.tl.lines.find((l) => l.id === id);
  if (!line || editing) return;
  if (!block || shown.line !== line) {                    // the caption asked for, not whichever is on screen: go to where its words are
    const pages = pagesNow(), pg = pages && pages.find((p) => p.cap === id);
    shown.key = null; tick(pg ? pg.a + 0.01 : Math.min(line.b - 0.02, Math.max(S.t, line.a + 0.001)));
  }
  if (!block || shown.line !== line) return;
  const was = cfg.text(line);
  const field = h("span", { class: "capedit", role: "textbox", "aria-label": "Caption text", spellcheck: "false", data: { fk: "capedit" } });
  field.setAttribute("contenteditable", "plaintext-only");
  if (field.contentEditable !== "plaintext-only") field.setAttribute("contenteditable", "true");
  field.textContent = draft == null ? was : draft;
  const d = cfg.style().draw;
  if (d.stroke) field.style.setProperty("-webkit-text-stroke", `${2 * d.stroke}px ${d.stroke_colour}`);
  block.firstChild.replaceChildren(field);
  block.className = block.className.replace(/\b(single|set|in-\S+|hov)\b/g, "") + " editing";
  layer.classList.add("editing"); layer.removeAttribute("aria-hidden");
  editing = { id, was };
  const hint = h("div", { class: "hint", text: "Enter to save, Esc to cancel" });
  layer.append(hint);
  place();
  let done = false;
  const end = (save) => {
    if (done) return; done = true;
    const text = field.textContent.trim().replace(/\s+/g, " ");
    editing = null; hint.remove(); layer.classList.remove("editing"); layer.setAttribute("aria-hidden", "true");
    shown.key = null;
    if (save && text && text !== was) cfg.commit(line, text.slice(0, 200)); else tick(S.t);
    cfg.ended && cfg.ended();
  };
  field.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.isComposing || e.keyCode === 229) return;                 // the keys belong to the input method while it composes
    if (e.key === "Enter") { e.preventDefault(); end(true); }
    else if (e.key === "Escape") { e.preventDefault(); end(false); }
  });
  field.addEventListener("beforeinput", (e) => { if (e.inputType && e.inputType.startsWith("insert") && !e.isComposing && field.textContent.length >= 200 && getSelection().isCollapsed) e.preventDefault(); });   // a caption is 200 characters at most
  field.addEventListener("input", place);
  field.addEventListener("paste", (e) => { e.preventDefault(); document.execCommand("insertText", false, (e.clipboardData.getData("text/plain") || "").replace(/\s+/g, " ").slice(0, 200)); });
  field.addEventListener("blur", () => end(true));
  for (const ev of ["pointerdown", "click"]) field.addEventListener(ev, (e) => e.stopPropagation());
  field.focus();
  const sel = getSelection(); sel.selectAllChildren(field); sel.collapseToEnd();
}

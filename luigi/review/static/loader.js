// The loading mark: the vendored ldrs grid (ldrs-grid.js, MIT), drawn in the text colour of where it sits so it
// follows the theme, and still under "reduce motion" (the dots stop jumping and the grid only breathes).
import grid from "/static/ldrs-grid.js";

const QUIET = "@media (prefers-reduced-motion:reduce){.dot{animation:none!important}.container{animation:lu-breathe 2.4s ease-in-out infinite}@keyframes lu-breathe{50%{opacity:.4}}}";

// The page's policy allows no inline <style>, and the ldrs element puts its CSS in one. So the element draws into a
// stand-in, and its CSS goes in as a constructed stylesheet (which the policy allows); the vendored file is untouched.
// One sheet per distinct CSS (size, speed) is shared by every loader, and a loader moved in the page is not redrawn.
const SHEETS = new Map();
function sheetFor(css) {
  let sh = SHEETS.get(css);
  if (!sh) { sh = new CSSStyleSheet(); sh.replaceSync(css + QUIET); SHEETS.set(css, sh); }
  return sh;
}
class Grid extends grid.element {
  connectedCallback() { if (!this.drawn) this.draw(); }
  attributeChangedCallback() { if (this.isConnected && !this.drawing) this.draw(); }    // its own draw sets attributes
  draw() {
    const real = this.shadow;
    let frag = null;
    this.shadow = { replaceChildren: (f) => { frag = f; } };
    this.drawing = true;
    try {
      super.connectedCallback();
      if (!frag) return;
      const css = [...frag.querySelectorAll("style")].map((el) => { el.remove(); return el.textContent; }).join("\n");
      real.adoptedStyleSheets = [sheetFor(css)];
      real.replaceChildren(frag);
    } catch (e) {
      // a browser without constructed stylesheets (Safari before 16.4): no dots, nothing broken; the words beside it say it
    } finally { this.shadow = real; this.drawing = false; this.drawn = true; }
  }
}
if (!customElements.get("l-grid")) customElements.define("l-grid", Grid);

// size in px: 40 where a page or pane waits, 20 in a row, 16 in the step list, 12 in a badge or chip.
// Decorative (hidden from screen readers) by default, because words beside it already say what is happening; give a
// label only where it stands alone.
export function loader(size = 20, label = "") {
  const el = document.createElement("l-grid");
  el.setAttribute("size", String(size));
  el.setAttribute("speed", "1.5");
  el.setAttribute("color", "currentColor");
  if (label) { el.setAttribute("role", "img"); el.setAttribute("aria-label", label); }
  else el.setAttribute("aria-hidden", "true");
  el.className = "ldr";
  return el;
}

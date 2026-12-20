/* Luigi motion runtime for HyperFrames compositions (our own code).
 *
 * Reads the resolved motion spec (window.LUIGI_SPEC, written by luigi/edit/motion/hyperframes.py), builds one
 * absolutely positioned element per layer, and one paused GSAP timeline whose tweens use Luigi's own ease functions,
 * so the curve is the one Python evaluates (luigi/edit/motion/eases.py; tests compare the two in node).
 * Works without a browser too: module.exports exposes the evaluator for the cross-check.
 */
(function (root) {
  "use strict";
  var BISECT = 48;

  function bezierEval(x1, y1, x2, y2, u) {
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    var lo = 0, hi = 1;
    for (var i = 0; i < BISECT; i++) {
      var mid = (lo + hi) / 2;
      var x = 3 * x1 * mid * Math.pow(1 - mid, 2) + 3 * x2 * mid * mid * (1 - mid) + Math.pow(mid, 3);
      if (x < u) lo = mid; else hi = mid;
    }
    var s = (lo + hi) / 2;
    return 3 * y1 * s * Math.pow(1 - s, 2) + 3 * y2 * s * s * (1 - s) + Math.pow(s, 3);
  }

  var POWER = { power0: 1, power1: 2, power2: 3, power3: 4, power4: 5, quad: 2, cubic: 3, quart: 4, quint: 5 };

  function out(fam, u, a) {
    if (fam in POWER) return 1 - Math.pow(1 - u, POWER[fam]);
    if (fam === "sine") return Math.sin(u * Math.PI / 2);
    if (fam === "expo") return u >= 1 ? 1 : 1 - Math.pow(2, -10 * u);
    if (fam === "circ") return Math.sqrt(Math.max(0, 1 - Math.pow(u - 1, 2)));
    if (fam === "back") { var s = a.length ? a[0] : 1.70158; var v = u - 1; return 1 + (s + 1) * v * v * v + s * v * v; }
    if (fam === "elastic") {
      var amp = Math.max(1, a.length ? a[0] : 1), per = a.length > 1 ? a[1] : 0.3;
      if (u <= 0 || u >= 1) return u >= 1 ? 1 : 0;
      var sh = per / (2 * Math.PI) * Math.asin(1 / amp);
      return 1 + amp * Math.pow(2, -10 * u) * Math.sin((u - sh) * 2 * Math.PI / per);
    }
    if (fam === "bounce") {
      var n = 7.5625, d = 2.75;
      if (u < 1 / d) return n * u * u;
      if (u < 2 / d) { u -= 1.5 / d; return n * u * u + 0.75; }
      if (u < 2.5 / d) { u -= 2.25 / d; return n * u * u + 0.9375; }
      u -= 2.625 / d; return n * u * u + 0.984375;
    }
    throw new Error("luigi_motion: unknown ease family " + fam);
  }

  function gsapEval(fam, dir, args, u) {
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    if (dir === "out") return out(fam, u, args);
    if (dir === "in") return 1 - out(fam, 1 - u, args);
    if (u < 0.5) return (1 - out(fam, 1 - 2 * u, args)) / 2;
    return (1 + out(fam, 2 * u - 1, args)) / 2;
  }

  function springX(p, t) {
    var k = p.stiffness, c = p.damping, m = p.mass, v0 = p.velocity;
    var w0 = Math.sqrt(k / m), z = c / (2 * Math.sqrt(k * m)), x0 = -1, x;
    if (z < 1) {
      var wd = w0 * Math.sqrt(1 - z * z);
      x = Math.exp(-z * w0 * t) * (x0 * Math.cos(wd * t) + (v0 + z * w0 * x0) / wd * Math.sin(wd * t));
    } else if (z === 1) {
      x = Math.exp(-w0 * t) * (x0 + (v0 + w0 * x0) * t);
    } else {
      var r1 = -w0 * (z - Math.sqrt(z * z - 1)), r2 = -w0 * (z + Math.sqrt(z * z - 1));
      var b = (v0 - r1 * x0) / (r2 - r1), a = x0 - b;
      x = a * Math.exp(r1 * t) + b * Math.exp(r2 * t);
    }
    return 1 + x;
  }

  function springEval(p, seconds, u) {
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    var end = springX(p, seconds), s = u * u * (3 - 2 * u);
    return springX(p, u * seconds) + (1 - end) * s;
  }

  function curve(c, u, seconds) {
    if (c.kind === "bezier") return bezierEval(c.p[0], c.p[1], c.p[2], c.p[3], u);
    if (c.kind === "gsap") return gsapEval(c.family, c.dir, c.args, u);
    if (c.kind === "spring") return springEval(c.p, seconds, u);
    if (c.kind === "steps") return u >= 1 ? 1 : Math.floor(Math.max(0, u) * c.n) / c.n;
    throw new Error("luigi_motion: unresolved ease");
  }

  function lin(a, b, p) {
    if (Array.isArray(a)) return a.map(function (x, i) { return x + (b[i] - x) * p; });
    return a + (b - a) * p;
  }

  function value(keys, t) {
    if (t <= keys[0].t) return keys[0].v;
    for (var i = 1; i < keys.length; i++) {
      var a = keys[i - 1], b = keys[i];
      if (t < b.t) {
        if (b.hold) return a.v;
        var seg = b.t - a.t;
        return lin(a.v, b.v, curve(b.ease, seg > 0 ? (t - a.t) / seg : 1, seg));
      }
    }
    return keys[keys.length - 1].v;
  }

  var api = { bezierEval: bezierEval, gsapEval: gsapEval, springEval: springEval, curve: curve, value: value };

  /* ------------------------------------------------------------------ DOM and timeline (browser only) */
  var IDENT = { opacity: 1, x: 0, y: 0, scale: 1, scale_x: 1, scale_y: 1, rotate: 0, blur: 0 };

  function css(el, st, W, H, ref) {
    el.style.opacity = st.opacity;
    var s = st.scale;
    el.style.transform = "translate(" + (st.x * W) + "px," + (st.y * H) + "px) rotate(" + st.rotate + "deg) scale(" +
      (s * st.scale_x) + "," + (s * st.scale_y) + ")";
    el.style.filter = st.blur > 0 ? "blur(" + (st.blur * W / 1080) + "px)" : "none";
  }

  function build(spec, doc) {
    var W = spec.width, H = spec.height;
    var stage = doc.getElementById("luigi-stage");
    var els = [];
    spec.layers.forEach(function (L, idx) {
      /* model and sprite layers are drawn by luigi_three.js on one WebGL canvas (P8.4) */
      if (L.kind === "none" || L.kind === "plate" || L.kind === "model" || L.kind === "sprite") return;
      var el = doc.createElement("div");
      el.id = "L_" + L.id;
      el.className = "luigi-layer";
      el.style.zIndex = String(idx + 1);
      var box = L.box || [0, 0, 1, 1], st = L.style || {};
      el.style.left = box[0] * W + "px"; el.style.top = box[1] * H + "px";
      el.style.width = box[2] * W + "px"; el.style.height = box[3] * H + "px";
      el.style.transformOrigin = (st.origin || "50% 50%");
      if (L.kind === "text") {
        el.textContent = L.text || "";
        el.style.fontFamily = st.font ? "'" + st.font + "'" : "serif";
        el.style.fontSize = (st.size || 0.04) * H + "px";
        el.style.fontWeight = st.weight || 400;
        el.style.fontStyle = st.italic ? "italic" : "normal";
        el.style.color = st.color || "#ffffff";
        el.style.textAlign = st.align || "center";
        el.style.lineHeight = st.leading || 1.1;
        el.style.letterSpacing = (st.tracking || 0) + "em";
        if (st.wrap) el.style.textWrap = st.wrap;  /* P8.4: "balance" evens the lines of a headline (opt-in) */
        el.style.display = "flex"; el.style.alignItems = "center";
        el.style.justifyContent = st.align === "left" ? "flex-start" : st.align === "right" ? "flex-end" : "center";
      } else if (L.kind === "rect") {
        el.style.background = st.fill || "#ffffff";
        el.style.borderRadius = (st.radius || 0) * Math.min(box[2] * W, box[3] * H) + "px";
        if (st.stroke) el.style.border = (st.stroke_width || 0.004) * W + "px solid " + st.stroke;
      } else if (L.kind === "image") {
        var img = doc.createElement("img");
        img.src = L.src; img.style.width = "100%"; img.style.height = "100%"; img.style.objectFit = st.fit || "contain"; if (st.position) img.style.objectPosition = st.position;
        el.appendChild(img);
      }
      stage.appendChild(el);
      els.push([L, el]);
    });
    return els;
  }

  function stateAt(L, t) {
    var st = {};
    for (var k in IDENT) st[k] = IDENT[k];
    for (var p in L.tracks) if (p in IDENT) st[p] = value(L.tracks[p], t);
    var vis = (L["in"] == null || t >= L["in"] - 1e-9) && (L.out == null || t < L.out - 1e-9);
    if (!vis) st.opacity = 0;
    return st;
  }

  function timeline(spec, els, gsap) {
    /* One proxy tween per film: GSAP owns the clock (HyperFrames seeks it), every frame sets each layer from
       Luigi's evaluator, so eases, springs and holds are exactly the Python ones. The root sets
       data-motion-blur-events="on", so HyperFrames' motion blur runs this callback while it looks for movers. */
    var clock = { t: 0 };
    var tl = gsap.timeline({ paused: true });
    function apply() {
      els.forEach(function (p) { css(p[1], stateAt(p[0], clock.t), spec.width, spec.height); });
      /* P8.4: the 3D scene (luigi_three.js) registers here and renders the same clock time */
      (root.LuigiMotionHooks || []).forEach(function (h) { h(clock.t); });
    }
    tl.to(clock, { t: spec.duration, duration: spec.duration, ease: "none", onUpdate: apply }, 0);
    apply();
    return tl;
  }

  api.build = build; api.stateAt = stateAt; api.timeline = timeline;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.LuigiMotion = api;

  if (typeof document !== "undefined" && root.LUIGI_SPEC && root.gsap) {
    var els = build(root.LUIGI_SPEC, document);
    var tl = timeline(root.LUIGI_SPEC, els, root.gsap);
    root.__timelines = root.__timelines || {};
    root.__timelines["root"] = tl;
  }
})(typeof window !== "undefined" ? window : globalThis);

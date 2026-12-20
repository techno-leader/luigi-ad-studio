/* Luigi Studio front end. All text from the server goes into the page through textContent (never innerHTML). */
(function () {
  "use strict";
  var token = document.querySelector('meta[name="luigi-token"]').getAttribute("content");
  var agentsLink = document.getElementById("agentsLink");
  if (agentsLink) agentsLink.href = "/agents?t=" + encodeURIComponent(token);
  var state = null, sel = null, poll = null;

  function el(tag, attrs, kids) {
    var n = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === "text") n.textContent = attrs[k];
      else if (k === "cls") n.className = attrs[k];
      else if (k === "on") Object.keys(attrs.on).forEach(function (e) { n.addEventListener(e, attrs.on[e]); });
      else n.setAttribute(k, attrs[k]);
    });
    (kids || []).forEach(function (c) { if (c) n.appendChild(c); });
    return n;
  }
  function api(path, body) {
    var opt = { headers: { "X-Luigi-Token": token } };
    if (body) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    return fetch(path, opt).then(function (r) { return r.json(); });
  }
  function media(p, f, name) { return "/media/" + encodeURIComponent(p) + "/" + encodeURIComponent(f) + "/" + encodeURIComponent(name) + "?t=" + encodeURIComponent(token); }
  function money(x) { return "USD " + Number(x || 0).toFixed(2); }

  function render() {
    document.getElementById("ws").textContent = state.workspace;
    var chips = document.getElementById("chips"); chips.textContent = "";
    Object.keys(state.keys).forEach(function (k) { chips.appendChild(el("span", { cls: "chip " + (state.keys[k] ? "on" : "off"), text: k + (state.keys[k] ? " present" : " missing") })); });
    Object.keys(state.providers).forEach(function (c) { chips.appendChild(el("span", { cls: "chip", text: c + ": " + state.providers[c] })); });
    var nav = document.getElementById("nav"); nav.textContent = "";
    state.projects.forEach(function (p) {
      nav.appendChild(el("h3", { text: p.title + " (" + money(p.spent) + " of " + money(p.budget) + ")" }));
      p.films.forEach(function (f) {
        var b = el("button", { cls: sel && sel.p === p.slug && sel.f === f.id ? "sel" : "", on: { click: function () { sel = { p: p.slug, f: f.id }; render(); } } },
          [el("span", { text: f.title || f.id }), el("span", { cls: "meta", text: f.style + " · " + f.duration + " s" + (f.verify ? (f.verify.pass ? " · PASS" : " · CHECK") : "") })]);
        nav.appendChild(b);
      });
    });
    if (!state.projects.length) nav.appendChild(el("p", { cls: "empty", text: "No projects yet. Run: luigi project new <slug> --brand <brand>" }));
    var st = el("div", { cls: "styles" });
    state.styles.forEach(function (s) { st.appendChild(el("div", {}, [el("b", { text: s.title }), el("div", { text: s.description })])); });
    nav.appendChild(el("h3", { text: "Styles" })); nav.appendChild(st);
    detail();
  }

  function film() {
    var out = null;
    state.projects.forEach(function (p) { if (p.slug === sel.p) p.films.forEach(function (f) { if (f.id === sel.f) out = { p: p, f: f }; }); });
    return out;
  }

  function detail() {
    var d = document.getElementById("detail"); d.textContent = "";
    if (!sel) { d.appendChild(el("p", { cls: "empty", text: "Pick a film on the left." })); return; }
    var x = film(); if (!x) return;
    var f = x.f, v = f.verify;
    var left = el("div");
    if (f.has_master) left.appendChild(el("video", { src: media(x.p.slug, f.id, f.id + (f.has_web ? "_web.mp4" : "_9x16.mp4")), controls: "", playsinline: "", preload: "metadata" }));
    else left.appendChild(el("p", { cls: "empty", text: "Not rendered yet." }));
    var right = el("div", {}, [el("h2", { text: f.title || f.id }), el("p", { cls: "angle", text: f.style + " · " + (f.angle || "") })]);
    if (v) {
      var lm = v.loudness_9x16 || {};
      var badges = el("div", { cls: "badges" }, [
        el("span", { cls: "b " + (v.pass ? "ok" : "warn"), text: v.pass ? "PASS" : "CHECK" }),
        el("span", { cls: "b", text: v.duration_s + " s" }),
        el("span", { cls: "b " + (Math.abs((lm.I || 0) + 14) <= 1 ? "ok" : "warn"), text: (lm.I || 0).toFixed(1) + " LUFS" }),
        el("span", { cls: "b " + ((lm.TP || 0) <= -1 ? "ok" : "warn"), text: "TP " + (lm.TP || 0).toFixed(1) }),
        el("span", { cls: "b " + (v.safe_zone && v.safe_zone.ok ? "ok" : "warn"), text: v.safe_zone && v.safe_zone.ok ? "type in safe band" : "type outside band" }),
        el("span", { cls: "b " + ((v.freezes_over_1_2s || v["freezes_over_1.2s"] || []).length ? "warn" : "ok"), text: ((v["freezes_over_1.2s"] || []).length ? "frozen frames" : "no frozen frames") })
      ]);
      right.appendChild(badges);
      right.appendChild(el("img", { cls: "strip", src: media(x.p.slug, f.id, f.id + "_strip.jpg"), alt: "frames across the film" }));
    }
    var prov = el("select", {}, ["", "fal", "higgsfield", "mock"].map(function (n) { return el("option", { value: n, text: n ? n : "provider: workspace order" }); }));
    var planBox = el("div");
    var row = el("div", { cls: "row" }, [prov,
      el("button", { cls: "act", text: "Plan and estimate", on: { click: function () { doPlan(prov.value, planBox); } } }),
      el("button", { cls: "act", text: "Dry run (mock, free)", on: { click: function () { make("mock", 0); } } }),
      el("button", { cls: "act primary", text: "Make film", on: { click: function () { doPlan(prov.value, planBox, true); } } })]);
    right.appendChild(row); right.appendChild(planBox);
    right.appendChild(el("pre", { cls: "log", id: "log", text: "" }));
    d.appendChild(el("div", { cls: "card film" }, [left, right]));
    showJob();
  }

  function doPlan(provider, box, andMake) {
    box.textContent = "Planning…";
    api("/api/plan?project=" + encodeURIComponent(sel.p) + "&film=" + encodeURIComponent(sel.f) + (provider ? "&provider=" + provider : "") + "&t=" + encodeURIComponent(token)).then(function (pl) {
      box.textContent = "";
      if (pl.error) { box.appendChild(el("p", { cls: "problems", text: pl.error })); return; }
      var t = el("table", {}, [el("tr", {}, [el("th", { text: "Estimate" }), el("td", { text: money(pl.estimate_total) })]),
        el("tr", {}, [el("th", { text: "To make" }), el("td", { text: pl.todo.stills + " stills, " + pl.todo.clips + " clips (" + pl.todo.cached_stills + " + " + pl.todo.cached_clips + " cached)" })]),
        el("tr", {}, [el("th", { text: "Spent / budget" }), el("td", { text: money(pl.spent_usd) + " / " + money(pl.budget_usd) })])]);
      box.appendChild(t);
      if (pl.problems.length) box.appendChild(el("ul", { cls: "problems" }, pl.problems.map(function (p) { return el("li", { text: p }); })));
      if (andMake && !pl.problems.length) {
        var amt = pl.estimate_total;
        if (amt > 0 && !window.confirm("Spend up to " + money(amt) + " on " + sel.f + "?")) return;
        make(provider, amt);
      }
    });
  }

  function make(provider, amt) {
    api("/api/make", { project: sel.p, film: sel.f, provider: provider || null, confirm_usd: amt }).then(function (r) {
      if (!r.started) { var lg = document.getElementById("log"); if (lg) lg.textContent = JSON.stringify(r, null, 1); return; }
      startPoll();
    });
  }

  function showJob() {
    api("/api/job?t=" + encodeURIComponent(token)).then(function (j) {
      var lg = document.getElementById("log"); if (!lg) return;
      lg.textContent = (j.label ? j.label + (j.running ? " (running " + j.elapsed_s + " s)" : "") + "\n" : "") + (j.log || []).join("\n") + (j.error ? "\nERROR: " + j.error : "");
      if (j.running) startPoll(); else if (poll) { clearInterval(poll); poll = null; load(); }
    });
  }
  function startPoll() { if (!poll) poll = setInterval(showJob, 2000); }
  function load() { api("/api/state?t=" + encodeURIComponent(token)).then(function (s) { state = s; render(); }); }
  load();
})();

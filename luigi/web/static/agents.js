/* Agents panel (B4): agent activity and approvals. No chat and no model: a person reads what agents did and answers their
   approval requests. Icons: Phosphor Regular (MIT), the subset B5 uses. All values from the server are set as text. */
(function () {
  "use strict";
  var ICONS = {"arrow-clockwise":["M240,56v48a8,8,0,0,1-8,8H184a8,8,0,0,1,0-16H211.4L184.81,71.64l-.25-.24a80,80,0,1,0-1.67,114.78,8,8,0,0,1,11,11.63A95.44,95.44,0,0,1,128,224h-1.32A96,96,0,1,1,195.75,60L224,85.8V56a8,8,0,1,1,16,0Z"],"warning-circle":["M128,24A104,104,0,1,0,232,128,104.11,104.11,0,0,0,128,24Zm0,192a88,88,0,1,1,88-88A88.1,88.1,0,0,1,128,216Zm-8-80V80a8,8,0,0,1,16,0v56a8,8,0,0,1-16,0Zm20,36a12,12,0,1,1-12-12A12,12,0,0,1,140,172Z"],"caret-up-down":["M181.66,170.34a8,8,0,0,1,0,11.32l-48,48a8,8,0,0,1-11.32,0l-48-48a8,8,0,0,1,11.32-11.32L128,212.69l42.34-42.35A8,8,0,0,1,181.66,170.34Zm-96-84.68L128,43.31l42.34,42.35a8,8,0,0,0,11.32-11.32l-48-48a8,8,0,0,0-11.32,0l-48,48A8,8,0,0,0,85.66,85.66Z"],"check-circle":["M173.66,98.34a8,8,0,0,1,0,11.32l-56,56a8,8,0,0,1-11.32,0l-24-24a8,8,0,0,1,11.32-11.32L112,148.69l50.34-50.35A8,8,0,0,1,173.66,98.34ZM232,128A104,104,0,1,1,128,24,104.11,104.11,0,0,1,232,128Zm-16,0a88,88,0,1,0-88,88A88.1,88.1,0,0,0,216,128Z"],"warning":["M236.8,188.09,149.35,36.22h0a24.76,24.76,0,0,0-42.7,0L19.2,188.09a23.51,23.51,0,0,0,0,23.72A24.35,24.35,0,0,0,40.55,224h174.9a24.35,24.35,0,0,0,21.33-12.19A23.51,23.51,0,0,0,236.8,188.09ZM222.93,203.8a8.5,8.5,0,0,1-7.48,4.2H40.55a8.5,8.5,0,0,1-7.48-4.2,7.59,7.59,0,0,1,0-7.72L120.52,44.21a8.75,8.75,0,0,1,15,0l87.45,151.87A7.59,7.59,0,0,1,222.93,203.8ZM120,144V104a8,8,0,0,1,16,0v40a8,8,0,0,1-16,0Zm20,36a12,12,0,1,1-12-12A12,12,0,0,1,140,180Z"],"shield-check":["M208,40H48A16,16,0,0,0,32,56v56c0,52.72,25.52,84.67,46.93,102.19,23.06,18.86,46,25.26,47,25.53a8,8,0,0,0,4.2,0c1-.27,23.91-6.67,47-25.53C198.48,196.67,224,164.72,224,112V56A16,16,0,0,0,208,40Zm0,72c0,37.07-13.66,67.16-40.6,89.42A129.3,129.3,0,0,1,128,223.62a128.25,128.25,0,0,1-38.92-21.81C61.82,179.51,48,149.3,48,112l0-56,160,0ZM82.34,141.66a8,8,0,0,1,11.32-11.32L112,148.69l50.34-50.35a8,8,0,0,1,11.32,11.32l-56,56a8,8,0,0,1-11.32,0Z"],"film-strip":["M216,40H40A16,16,0,0,0,24,56V200a16,16,0,0,0,16,16H216a16,16,0,0,0,16-16V56A16,16,0,0,0,216,40ZM40,88h80v80H40Zm96-16V56h32V72Zm-16,0H88V56h32Zm0,112v16H88V184Zm16,0h32v16H136Zm0-16V88h80v80Zm80-96H184V56h32ZM72,56V72H40V56ZM40,184H72v16H40Zm176,16H184V184h32v16Z"],"cloud":["M160,40A88.09,88.09,0,0,0,81.29,88.67,64,64,0,1,0,72,216h88a88,88,0,0,0,0-176Zm0,160H72a48,48,0,0,1,0-96c1.1,0,2.2,0,3.29.11A88,88,0,0,0,72,128a8,8,0,0,0,16,0,72,72,0,1,1,72,72Z"],"hourglass-medium":["M200,75.64V40a16,16,0,0,0-16-16H72A16,16,0,0,0,56,40V76a16.07,16.07,0,0,0,6.4,12.8L114.67,128,62.4,167.2A16.07,16.07,0,0,0,56,180v36a16,16,0,0,0,16,16H184a16,16,0,0,0,16-16V180.36a16.09,16.09,0,0,0-6.35-12.77L141.27,128l52.38-39.6A16.05,16.05,0,0,0,200,75.64ZM72,40H184V75.64L178.23,80H77.33L72,76Zm56,78L98.67,96h58.4Zm56,98H72V180l48-36v24a8,8,0,0,0,16,0V144.08l48,36.28Z"],"x-circle":["M165.66,101.66,139.31,128l26.35,26.34a8,8,0,0,1-11.32,11.32L128,139.31l-26.34,26.35a8,8,0,0,1-11.32-11.32L116.69,128,90.34,101.66a8,8,0,0,1,11.32-11.32L128,116.69l26.34-26.35a8,8,0,0,1,11.32,11.32ZM232,128A104,104,0,1,1,128,24,104.11,104.11,0,0,1,232,128Zm-16,0a88,88,0,1,0-88,88A88.1,88.1,0,0,0,216,128Z"],"check":["M229.66,77.66l-128,128a8,8,0,0,1-11.32,0l-56-56a8,8,0,0,1,11.32-11.32L96,188.69,218.34,66.34a8,8,0,0,1,11.32,11.32Z"],"info":["M128,24A104,104,0,1,0,232,128,104.11,104.11,0,0,0,128,24Zm0,192a88,88,0,1,1,88-88A88.1,88.1,0,0,1,128,216Zm16-40a8,8,0,0,1-8,8,16,16,0,0,1-16-16V128a8,8,0,0,1,0-16,16,16,0,0,1,16,16v40A8,8,0,0,1,144,176ZM112,84a12,12,0,1,1,12,12A12,12,0,0,1,112,84Z"],"lock-simple":["M208,80H176V56a48,48,0,0,0-96,0V80H48A16,16,0,0,0,32,96V208a16,16,0,0,0,16,16H208a16,16,0,0,0,16-16V96A16,16,0,0,0,208,80ZM96,56a32,32,0,0,1,64,0V80H96ZM208,208H48V96H208V208Z"]};

  var token = document.querySelector('meta[name="luigi-token"]').getAttribute("content");
  var $ = function (id) { return document.getElementById(id); };
  var state = { project: "", refused: "", data: null, lastOk: 0, busy: {}, open: {}, seen: {}, sig: {} };
  function changed(key, v) { var j = JSON.stringify(v); if (state.sig[key] === j) return false; state.sig[key] = j; return true; }
  var SVGNS = "http://www.w3.org/2000/svg";

  function icon(name, cls) {
    var s = document.createElementNS(SVGNS, "svg");
    s.setAttribute("viewBox", "0 0 256 256");
    s.setAttribute("class", "icon" + (cls ? " " + cls : ""));
    s.setAttribute("aria-hidden", "true");
    (ICONS[name] || []).forEach(function (d) { var p = document.createElementNS(SVGNS, "path"); p.setAttribute("d", d); s.appendChild(p); });
    return s;
  }
  function hydrateIcons(root) {
    root.querySelectorAll("svg[data-i]").forEach(function (s) { s.replaceWith(icon(s.getAttribute("data-i"))); });
  }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }
  function chip(text, kind) { return el("span", "chip" + (kind ? " " + kind : ""), text); }

  function clientName(raw) {
    var s = String(raw || "").toLowerCase();
    if (s.indexOf("codex") >= 0) return "Codex";
    if (s.indexOf("claude-code") >= 0 || s.indexOf("claude code") >= 0) return "Claude Code";
    if (s.indexOf("claude") >= 0) return "Claude";
    if (s.indexOf("assistant") === 0) return "Assistant";
    if (s === "cli" || s.indexOf("cli ") === 0) return "Terminal";
    if (s.indexOf("local shell") === 0) return "Local shell";
    if (s.indexOf("person") === 0) return "You";
    return String(raw || "An agent").split(" ")[0];
  }
  function ago(t) {
    var s = Math.max(0, Date.now() / 1000 - t);
    if (s < 45) return "just now";
    if (s < 3600) return Math.round(s / 60) + " min ago";
    if (s < 86400) return Math.round(s / 3600) + " h ago";
    return Math.round(s / 86400) + " d ago";
  }
  function clock(t) {
    var d = new Date(t * 1000);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }
  function short(id) { return id ? String(id).slice(0, 4) + "…" + String(id).slice(-4) : ""; }
  function usd(v) { return "$" + Number(v || 0).toFixed(2); }
  var POLICY = { local_only: "Local only", local_preferred: "Local preferred", fastest: "Fastest within budget" };

  function api(path, body) {
    var opt = { headers: { "X-Luigi-Token": token }, cache: "no-store" };
    if (body) { opt.method = "POST"; opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
    return fetch(path, opt).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) { var e = new Error(j.error || ("HTTP " + r.status)); e.status = r.status; throw e; }
        return j;
      });
    });
  }

  function toast(text) {
    var t = $("toast");
    t.textContent = text; t.hidden = false;
    clearTimeout(toast.h); toast.h = setTimeout(function () { t.hidden = true; }, 2600);
  }

  // ---------------- waiting for you
  function renderPending(list) {
    // state.data is set before this runs (load), so the scope sentence can read the routine scope
    var box = $("pending");
    box.replaceChildren();
    $("pendingCount").textContent = list.length ? list.length + " waiting" : "";
    if (!list.length) {
      var e = el("div", "empty");
      e.appendChild(el("b", "", "Nothing is waiting for you"));
      e.appendChild(el("span", "", "When an agent asks to change a project or start a render, its request appears here."));
      box.appendChild(e);
      return;
    }
    // one action for junk: when one agent has several requests waiting on a project, decline them all (PR 29 review 4)
    var groups = {};
    list.forEach(function (a) { var k = a.project + "\u0000" + a.requested_by; (groups[k] = groups[k] || []).push(a); });
    Object.keys(groups).forEach(function (k) {
      var g = groups[k]; if (g.length < 3) return;
      var bar = el("div", "bulk");
      bar.appendChild(el("span", "", g.length + " requests from " + clientName(g[0].requested_by) + " are waiting on " + g[0].project + "."));
      var b = el("button", "b b-g", "Decline all " + g.length); b.type = "button";
      b.addEventListener("click", function () {
        b.disabled = true;
        api("/api/approval", { action: "decline_waiting", project: g[0].project, requester: g[0].requested_by }).then(function (r) {
          toast("Declined " + ((r && r.declined) || []).length + " requests."); load();
        }).catch(function (e) { b.disabled = false; toast(e.message); });
      });
      bar.appendChild(b); box.appendChild(bar);
    });
    list.forEach(function (a) { box.appendChild(approvalCard(a)); });
  }

  function approvalCard(a) {
    var c = el("article", "card" + (state.seen[a.id] ? "" : " new") + (location.hash === "#" + a.id ? " focus" : ""));
    c.id = a.id;
    state.seen[a.id] = true;
    c.setAttribute("aria-label", "Request " + a.id);
    var h = el("div", "card-h");
    var ic = el("span", "ic"); ic.appendChild(icon("shield-check")); h.appendChild(ic);
    var t = el("div");
    t.appendChild(el("b", "", clientName(a.requested_by) + " asks: " + a.summary));
    t.appendChild(el("small", "", a.project + " · " + ago(a.created)));
    h.appendChild(t); c.appendChild(h);

    var dl = el("dl", "facts");
    function fact(k, v) { dl.appendChild(el("dt", "", k)); var d = el("dd"); if (typeof v === "string") d.textContent = v; else d.appendChild(v); dl.appendChild(d); }
    var acts = el("div", "chips");
    (a.ops || []).forEach(function (o) { acts.appendChild(chip(o.replace(".*", " changes"))); });
    (a.jobs || []).forEach(function (j) { acts.appendChild(chip(j + " job")); });
    if (!acts.childNodes.length) acts.appendChild(chip("nothing listed"));
    fact("Covers", acts);
    fact("From", "revision " + a.base_rev + " (another person's edit ends it)");
    if (a.plan && a.plan.files) {
      var det = el("details", "plan");
      det.appendChild(el("summary", "", a.plan.count + " files · " + (a.plan.total_bytes / 1e6).toFixed(1) + " MB · " + a.plan.folders + " folder(s)"));
      var groups = {};
      a.plan.files.forEach(function (f) { var d = f.path.replace(/\/[^\/]*$/, ""); (groups[d] = groups[d] || []).push(f); });
      Object.keys(groups).forEach(function (d) {
        det.appendChild(el("p", "plan-dir", d));
        var ul = el("ul", "plan-files");
        groups[d].forEach(function (f) {
          ul.appendChild(el("li", "", f.path.split("/").pop() + " · " + (f.bytes / 1e6).toFixed(1) + " MB · " + f.licence + (f.owner ? " · " + f.owner : "")));
        });
        det.appendChild(ul);
      });
      fact("Files", det);
    }
    if (a.plan && a.plan.confirm && a.plan.confirm.length) {      // Luigi's own check, which approving confirms
      var ck = el("div", "check-list");
      a.plan.confirm.forEach(function (t) { var row = el("p", ""); row.appendChild(chip("check", "warn")); row.appendChild(document.createTextNode(" " + t)); ck.appendChild(row); });
      fact("Check", ck);
    }
    fact("Data", a.data || POLICY[a.data_flow] || a.data_flow);  // Luigi's own words: what leaves this Mac and to whom (PR 29 review 3)
    fact("Cost", a.cost || ("limit " + usd(a.max_spend_usd)));
    c.appendChild(dl);

    var o = el("div", "opts");
    var num = el("label", "num");
    num.appendChild(document.createTextNode("Spend up to $"));
    var inp = el("input"); inp.type = "number"; inp.min = "0"; inp.max = "1000"; inp.step = "0.5"; inp.value = String(a.max_spend_usd);
    inp.setAttribute("aria-label", "Engine spend limit in US dollars");
    num.appendChild(inp); o.appendChild(num);
    var chk = el("label", "check");
    var cb = el("input"); cb.type = "checkbox"; chk.appendChild(cb);
    chk.appendChild(document.createTextNode("Only what was asked"));
    o.appendChild(chk);
    var row = el("div", "acts");
    var no = el("button", "b b-g", "Decline"); no.type = "button";
    var yes = el("button", "b b-p", "Approve"); yes.type = "button";
    row.appendChild(no); row.appendChild(yes); o.appendChild(row);
    var scope = el("p", "scope");
    // a look test or a paid call is granted for this exact request only, whatever the box says (approvals.exact_only)
    if (a.exact_only) { cb.checked = true; cb.disabled = true; }
    function scopeText() {
      if (a.exact_only) { scope.textContent = "Approving allows only this exact request, once. A look test or a paid call is never covered by the 12 hour routine choice."; return; }
      scope.textContent = cb.checked ? "Approving allows only this exact change, once." :
        "Approving also allows " + ((state.data && state.data.routine) || "routine local edits and jobs") +
        ((a.extra_kinds && a.extra_kinds.length) ? ", and for this project also " + a.extra_kinds.map(function (k) { return k.replace(".*", " changes"); }).join(", ") : "") +
        ", for 12 hours.";
    }
    cb.addEventListener("change", scopeText); scopeText();
    c.appendChild(scope);
    c.appendChild(o);
    var err = el("p", "err-s"); err.hidden = true; c.appendChild(err);

    function go(action, btn) {
      var spend = Number(inp.value);
      if (action === "approve" && (!isFinite(spend) || spend < 0 || spend > 1000)) {
        err.textContent = "Enter a spend limit from $0 to $1000."; err.hidden = false; inp.focus(); return;
      }
      err.hidden = true; yes.disabled = no.disabled = true;
      var label = btn.textContent; btn.replaceChildren(el("span", "spin"));
      state.busy[a.id] = true;
      api("/api/approval", { id: a.id, action: action, max_spend_usd: spend, exact: cb.checked }).then(function () {
        toast(action === "approve" ? "Approved. " + clientName(a.requested_by) + " can carry on." : "Declined.");
        delete state.busy[a.id]; load();
      }).catch(function (e) {
        delete state.busy[a.id];
        btn.textContent = label; yes.disabled = no.disabled = false;
        err.textContent = e.message; err.hidden = false;
        if (e.status === 400) load();
      });
    }
    yes.addEventListener("click", function () { go("approve", yes); });
    no.addEventListener("click", function () { go("decline", no); });
    return c;
  }

  // ---------------- activity
  function renderCalls(list) {
    var box = $("calls");
    box.replaceChildren();
    if (!list.length) {
      var li = el("li", "empty");
      if (state.refused) {
        li.appendChild(el("b", "", "Nothing was refused"));
        li.appendChild(el("span", "", "Every call in this view went through."));
      } else {
        li.appendChild(el("b", "", "No agent has used Luigi here yet"));
        li.appendChild(el("span", "", "Connect one, for example: "));
        li.appendChild(el("code", "", "claude mcp add luigi -- luigi -w <workspace> mcp --project <slug>"));
      }
      box.appendChild(li);
      return;
    }
    list.forEach(function (c) {
      var li = el("li", "call" + (state.open[c.id] ? " open" : ""));
      var b = el("button", "call-b"); b.type = "button";
      b.setAttribute("aria-expanded", state.open[c.id] ? "true" : "false");
      b.appendChild(el("span", "call-t", clock(c.t)));
      var ic = el("span", "call-i" + (c.ok ? "" : " bad")); ic.appendChild(icon(c.ok ? "check-circle" : "warning")); b.appendChild(ic);
      var m = el("span", "call-m");
      m.appendChild(el("span", "who", clientName(c.client) + " "));
      m.appendChild(el("b", "", c.words + (c.count > 1 ? " (" + c.count + " times)" : "")));
      if (!c.ok) m.appendChild(el("span", "", ": " + c.error_words));
      if (c.detail) m.appendChild(el("p", "", c.detail));
      b.appendChild(m);
      var cs = el("span", "call-c");
      if (c.project && !state.project) cs.appendChild(chip(c.project));
      if (c.rev_written) cs.appendChild(chip("r" + c.rev_read + " → r" + c.rev_written, "ok"));
      if (c.evidence && c.evidence.length) cs.appendChild(chip("cites " + c.evidence.length));
      if (c.sends) cs.appendChild(chip("sent text", "warn"));
      if (c.cost_usd) cs.appendChild(chip(usd(c.cost_usd)));
      b.appendChild(cs);
      li.appendChild(b);
      var x = el("div", "call-x");
      var bits = ["call " + c.id, c.client];
      if (c.rev_read) bits.push("read r" + c.rev_read);
      if (c.batch) bits.push("batch " + c.batch);
      if (c.job) bits.push("job " + c.job);
      if (c.approval) bits.push("approval " + c.approval);
      if (c.evidence && c.evidence.length) bits.push("evidence " + c.evidence.join(", "));
      if (c.ms !== null && c.ms !== undefined) bits.push(c.ms + " ms");
      x.textContent = bits.join(" · ");
      li.appendChild(x);
      b.addEventListener("click", function () { state.open[c.id] = !state.open[c.id]; li.classList.toggle("open"); b.setAttribute("aria-expanded", state.open[c.id] ? "true" : "false"); });
      box.appendChild(li);
    });
  }

  // ---------------- jobs, sends, past approvals
  var JOBSTATE = { completed: ["finished", "ok"], failed: ["failed", "bad"], cancelled: ["cancelled", ""], outcome_unknown: ["needs checking", "bad"],
                   running: ["working", "warn"], queued: ["waiting to start", ""], waiting_for_input: ["needs an answer", "warn"],
                   waiting_for_resources: ["paused", "warn"], cancel_requested: ["stopping", ""] };
  function emptyRow(box, text) { var li = el("li", "empty"); li.textContent = text; box.appendChild(li); }

  function renderJobs(list) {
    var box = $("jobs"); box.replaceChildren();
    if (!list.length) return emptyRow(box, "No jobs from agents yet.");
    list.forEach(function (j) {
      var li = el("li", "row"); var m = el("div", "row-m");
      m.appendChild(el("b", "", j.kind + " of " + j.project + ", revision " + j.revision));
      var st = JOBSTATE[j.state] || [j.state, ""];
      var p = j.state === "completed" ? (j.ready ? "Ready." : "Finished, but a required check failed.") : (j.error || j.story || "");
      if (p) m.appendChild(el("p", "", p));
      m.appendChild(el("small", "", j.job + " · " + Math.round(j.elapsed_s) + " s · " + j.left_device));
      li.appendChild(m);
      var r = el("div", "row-r"); r.appendChild(chip(st[0], st[1])); li.appendChild(r);
      box.appendChild(li);
    });
  }

  function renderSent(list) {
    var box = $("sent"); box.replaceChildren();
    if (!list.length) return emptyRow(box, "Nothing has been sent to an agent.");
    list.forEach(function (s) {
      var li = el("li", "row"); var m = el("div", "row-m");
      m.appendChild(el("b", "", clientName(s.to)));
      m.appendChild(el("small", "", s.sends + " sends of transcript or caption text · " + (s.bytes / 1024).toFixed(1) + " KB · last " + ago(s.last)));
      li.appendChild(m); box.appendChild(li);
    });
  }

  function renderApprovals(list) {
    var box = $("approvals"); box.replaceChildren();
    if (!list.length) return emptyRow(box, "No approvals given yet.");
    list.forEach(function (a) {
      var li = el("li", "row"); var m = el("div", "row-m");
      m.appendChild(el("b", "", a.summary));
      var expired = a.expires && a.expires < Date.now() / 1000;
      var who = /^chat /.test(a.via || "") ? a.via : (a.granted_by || "").replace("human:", "");  // a chat or card answer names where it came from, not a person
      m.appendChild(el("small", "", a.project + " · " + (who ? "by " + who + " · " : "") + (a.decided ? ago(a.decided) : "") +
        (a.status === "granted" ? " · spent " + usd(a.spent_usd) + " of " + usd(a.max_spend_usd) : "")));
      li.appendChild(m);
      var r = el("div", "row-r");
      var label = a.status === "granted" ? (expired ? "expired" : "active") : a.status;
      r.appendChild(chip(label, a.status === "granted" && !expired ? "ok" : ""));
      if (a.origin && a.origin.by === "chat card, Claude Desktop") {
        var cc = chip("chat card", "via"); cc.title = "Approved with the button in a Claude Desktop chat card, not on this page"; r.appendChild(cc);
      }
      if (a.origin && a.origin.flags && a.origin.flags.length) {
        var f = chip("not confirmed by a person", "warn"); f.title = a.origin.flags.join("; "); r.appendChild(f);
        m.appendChild(el("p", "", "Not confirmed by a person: " + a.origin.flags.join("; ") + "."));
      }
      if (a.status === "granted" && !expired) {
        var rv = el("button", "b b-d", "Revoke"); rv.type = "button";
        rv.addEventListener("click", function () {
          rv.disabled = true;
          api("/api/approval", { id: a.id, action: "revoke" }).then(function () { toast("Revoked. Agents will ask again."); load(); })
            .catch(function (e) { rv.disabled = false; toast(e.message); });
        });
        r.appendChild(rv);
      }
      li.appendChild(r); box.appendChild(li);
    });
  }

  function renderProjects(list) {
    var sel = $("project");
    if (sel.options.length - 1 === list.length) return;
    var cur = sel.value; sel.replaceChildren(el("option", "", "All projects")); sel.options[0].value = "";
    list.forEach(function (p) { var o = el("option", "", p); o.value = p; sel.appendChild(o); });
    sel.value = cur;
  }

  // ---------------- approvals that were not confirmed by a person: shown first, not only as a chip
  function flaggedBanner(list) {
    var b = $("flaggedBanner"), t = $("flaggedText");
    b.hidden = !list.length; t.replaceChildren();
    if (!list.length) return;
    t.appendChild(el("b", "", list.length + (list.length === 1 ? " approval was" : " approvals were") + " not confirmed by a person"));
    var ul = el("ul", "flag-list");
    list.forEach(function (f) { ul.appendChild(el("li", "", f.project + ": " + f.summary + " (" + f.flags.join("; ") + ")")); });
    t.appendChild(ul);
    t.appendChild(el("p", "", "If you did not give these, revoke them under Past approvals."));
  }

  // ---------------- load and live state
  function setLive(kind, text) { var l = $("live"); l.className = "live " + kind; $("liveText").textContent = text; }
  function skeleton() {
    state.sig = {};
    var c = $("calls"); c.replaceChildren(); for (var i = 0; i < 5; i++) c.appendChild(el("li", "skel"));
    var p = $("pending"); p.replaceChildren(); var s = el("div", "card"); s.appendChild(el("div", "skel")); p.appendChild(s);
  }
  function load() {
    if (Object.keys(state.busy).length) return;  // never redraw a card while its answer is on the way
    var q = "/api/agents?t=" + encodeURIComponent(token) + (state.project ? "&project=" + encodeURIComponent(state.project) : "") + (state.refused ? "&refused=1" : "");
    $("refresh").disabled = true;
    return api(q).then(function (d) {
      state.data = d; state.lastOk = Date.now(); $("banner").hidden = true;
      renderProjects(d.projects);
      flaggedBanner(d.flagged || []);
      if (changed("pending", d.pending)) {
        renderPending(d.pending);
        var target = location.hash && document.getElementById(location.hash.slice(1));
        if (target && !state.scrolled) { state.scrolled = true; target.scrollIntoView({ block: "center" }); }
      }
      if (changed("calls", d.calls)) renderCalls(d.calls);
      if (changed("jobs", d.jobs)) renderJobs(d.jobs);
      if (changed("sent", d.sent)) renderSent(d.sent);
      if (changed("approvals", d.approvals)) renderApprovals(d.approvals);
      setLive("on", "Live · updated " + new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" }));
      document.title = (d.pending.length ? "(" + d.pending.length + ") " : "") + "Luigi Agents";
    }).catch(function (e) {
      $("bannerText").textContent = e.status === 401 ? "This window is signed out. Reload it and Luigi will open a fresh window for you." :
        "Could not reach Luigi (" + e.message + "). The panel keeps what it last showed.";
      $("banner").hidden = false; setLive("err", "Offline");
      if (!state.data) { $("calls").replaceChildren(); $("pending").replaceChildren(); }
    }).then(function () { $("refresh").disabled = false; });
  }

  hydrateIcons(document);
  $("studio").href = "/?t=" + encodeURIComponent(token);
  $("refresh").addEventListener("click", load);
  $("retry").addEventListener("click", load);
  $("project").addEventListener("change", function (e) { state.project = e.target.value; skeleton(); load(); });
  document.querySelectorAll(".seg-b").forEach(function (b) {
    b.addEventListener("click", function () {
      state.refused = b.getAttribute("data-f");
      document.querySelectorAll(".seg-b").forEach(function (x) { x.setAttribute("aria-pressed", String(x === b)); });
      skeleton(); load();
    });
  });
  skeleton(); load();
  setInterval(function () { if (!document.hidden) load(); }, 5000);
  document.addEventListener("visibilitychange", function () { if (!document.hidden) load(); });
})();

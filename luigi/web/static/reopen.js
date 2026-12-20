/* The signed-out page: ask the running Luigi to open a fresh window on its approval page (no terminal needed). */
(function () {
  "use strict";
  var rid = (location.hash || "").replace("#", "");
  var msg = document.getElementById("msg");
  var body = location.pathname.indexOf("/review/") === 0 ? { review: location.pathname } : rid ? { request: rid } : {};  // a review link reopens on its item
  fetch("/api/reopen", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then(function (r) { return r.json(); })
    .then(function (d) {
      msg.textContent = d.opened ? "Luigi opened a fresh window with your page. You can close this one." :
        "Luigi opened a fresh window a moment ago. Look for it, or reload this page in a few seconds.";
    })
    .catch(function () { msg.textContent = "Luigi is not running. Ask your agent again and Luigi will open the page."; });
})();

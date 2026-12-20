"""B5 review workspace: the read model, notes and their anchors, proposals (accept, reject, undo), jobs, the hand-off
summary and the local server's rules. Everything runs on the B1 fixture project; renders are recorded, not run."""
import http.client
import json
import pathlib
import threading

import pytest

from luigi.jobs import Jobs
from luigi.project import Service
from luigi.project.store import Store
from luigi.review import readmodel as rm
from luigi.review.backend import ReviewError
from luigi.review.local import LocalBackend, tc
from luigi.review.server import make_server
from tests.b1_fixtures import make_project

TOKEN = "test-token-b5-123456"
AGENT = {"kind": "agent", "name": "Claude Code"}


@pytest.fixture()
def proj(tmp_path):
    store = Store(tmp_path / "ws")
    svc = Service(store)
    r, ids, _ = make_project(svc, tmp_path)
    b = LocalBackend(store, "demo", start_worker=False)
    yield {"store": store, "svc": svc, "b": b, "ids": ids, "rev": r["revision"], "tmp": tmp_path}
    store.close()


def fake_render(p, rev=None, elements=None):
    """A recorded finished render of `rev`: a job row with outputs, a master file and a hand-off manifest."""
    store, b = p["store"], p["b"]
    jobs = Jobs(store)
    jid = jobs.submit(b.pid, "render", rev=rev)
    d = p["tmp"] / f"render_{jid}"
    (d / "package").mkdir(parents=True)
    master = d / "demo_9x16_h264.mp4"
    master.write_bytes(bytes(range(256)) * 8)
    doc = {"format": "luigi.handoff/1", "files": [{"path": "IMPORT.md"}], "captions": {"form": "native caption track"},
           "levels": {"native": 2, "rendered": 1, "missing": 0, "relink": 0}, "limitations": ["Caption text cannot be changed by script"],
           "elements": elements or [{"id": "a", "kind": "shot", "name": "hook", "level": "native"}, {"id": "b", "kind": "dialogue", "name": "hook dialogue", "level": "native"},
                                    {"id": "t", "kind": "title", "name": "title: Shop now", "level": "rendered"},
                                    {"id": "sfx-1", "kind": "sfx", "name": "sfx whoosh 1", "level": "native", "tl": {"in": 30, "out": 45}, "src": {"file": "stems/w.wav"}}]}
    (d / "package" / "handoff.json").write_text(json.dumps(doc))
    out = {"render_dir": str(d), "masters": {"master_9x16_h264": str(master)}, "handoff": str(d / "package" / "handoff.json")}
    with store.tx() as db:
        db.execute("UPDATE jobs SET state='completed', outputs=?, ready=1 WHERE id=?", (json.dumps(out), jid))
        db.execute("UPDATE job_stages SET status='done' WHERE job=?", (jid,))
    jobs.add_check(jid, rev or p["svc"].open("demo").revision, "deliver: loudness", "deliverable", "pass", "required", {"detail": "-14.1 LUFS"})
    return jid, master


# ---------------- read model
def test_read_model_tracks_lines_and_shots(proj):
    m = proj["b"].timeline()
    ids = proj["ids"]
    by = {t["id"]: t for t in m["tracks"]}
    assert [t["id"] for t in m["tracks"]] == ["text", "captions", "graphics", "broll", "video", "voice", "music", "sfx"]
    assert [c["n"] for c in by["video"]["clips"]] == ["1", "2"] and by["broll"]["clips"][0]["n"] == "B1"
    assert by["video"]["clips"][0]["a"] == 0.0 and by["video"]["clips"][0]["b"] == 1.5
    assert by["text"]["clips"][0]["text"] == "Shop now" and len(by["voice"]["clips"]) == 2 and by["music"]["clips"] == []
    assert [ln["shot"] for ln in m["lines"]] == [1, 2] and m["lines"][0]["item"] == ids["hook"]
    assert m["lines"][0]["words"][0]["w"] == "My" and m["video"] is None and m["checks"] == []
    assert tc(64.26) == "1:04.3" and tc(0) == "0:00.0" and tc(4.96) == "0:05.0" and tc(59.97) == "1:00.0"


def test_read_model_marks_protected_objects(proj):
    svc, ids = proj["svc"], proj["ids"]
    svc.apply("demo", proj["rev"], [{"op": "constraint.add", "target": {"id": ids["hook"]}, "property": "*", "allow": [], "instruction": "keep"},
                                    {"op": "constraint.add", "target": {"track": "A1"}, "property": "audio", "allow": [], "instruction": "voice"}], {"kind": "human"})
    by = {t["id"]: t for t in proj["b"].timeline()["tracks"]}
    assert by["video"]["clips"][0]["protected"] and not by["video"]["clips"][1]["protected"] and by["voice"]["protected"]


# ---------------- notes
def test_notes_take_all_four_anchors_and_label_them(proj):
    b, ids = proj["b"], proj["ids"]
    a = b.add_note({"kind": "shot", "item": ids["claim"]}, "Too slow")
    r = b.add_note({"kind": "range", "a": 2.0, "b": 0.4}, "Tighten this")
    c = b.add_note({"kind": "caption", "caption": ids["c1"], "words": [1, 2]}, "Wrong words")
    g = b.add_note({"kind": "region", "t": 2.2, "box": [0.1, 0.5, 0.6, 0.2]}, "Caption covers the bottle")
    assert a["anchor"]["label"] == "Video clip · 0:01.5 to 0:02.7" and a["anchor"]["target"] == ids["claim"] and a["state"] == "open"
    assert r["anchor"]["a"] == 0.4 and r["anchor"]["b"] == 2.0 and r["anchor"]["label"] == "0:00.4 to 0:02.0"
    assert c["anchor"]["label"] == "Caption 1 · 2 words" and c["anchor"]["quote"] == "skin felt"
    assert g["anchor"]["label"] == "Frame 0:02.2 · region" and g["anchor"]["target"] == ids["cut"]      # the b-roll on screen then
    assert [n["id"] for n in b.notes()] == [a["id"], r["id"], c["id"], g["id"]] and a["who"] == "You" and a["rev"] == proj["rev"]


@pytest.mark.parametrize("anchor, text, code", [
    ({"kind": "shot", "item": "itm_0000000000000000"}, "x", "gone"), ({"kind": "nothing"}, "x", "bad_anchor"), (None, "x", "bad_anchor"),
    ({"kind": "range", "a": 1.0, "b": 1.01}, "x", "bad_anchor"), ({"kind": "region", "t": 1, "box": [0, 0, 0.001, 0.5]}, "x", "bad_anchor"),
    ({"kind": "region", "t": "x", "box": []}, "x", "bad_anchor"), ({"kind": "range", "a": 0, "b": 1}, "   ", "empty"), ({"kind": "range", "a": 0, "b": 1}, "y" * 2001, "too_long")])
def test_notes_refuse_bad_input_with_a_plain_message(proj, anchor, text, code):
    with pytest.raises(ReviewError) as e:
        proj["b"].add_note(anchor, text)
    assert e.value.code == code and e.value.message and "Traceback" not in e.value.message


def test_a_note_goes_outdated_when_its_target_changes_and_is_never_moved(proj):
    b, svc, ids = proj["b"], proj["svc"], proj["ids"]
    n = b.add_note({"kind": "shot", "item": ids["claim"]}, "Use the other take")
    other = b.add_note({"kind": "caption", "caption": ids["c1"]}, "Fine as is")
    it = svc.open("demo").doc["items"][ids["claim"]]
    svc.apply("demo", proj["rev"], [{"op": "item.trim", "id": ids["claim"], "tl": {"in": it["tl"]["in"], "out": it["tl"]["out"] - 6}, "ripple": True}], AGENT, "Tightened")
    got = {x["id"]: x for x in b.notes()}
    assert "changed in version" in got[n["id"]]["outdated"] and got[n["id"]]["anchor"] == n["anchor"] and got[n["id"]]["rev"] == proj["rev"]
    assert got[other["id"]]["outdated"] is None
    svc.apply("demo", proj["rev"] + 1, [{"op": "item.remove", "id": ids["cut"]}], AGENT, "No bottle")
    g = b.add_note({"kind": "shot", "item": ids["hook"]}, "ok")
    assert g["outdated"] is None
    assert b.set_note(n["id"], "dismissed")["state"] == "dismissed" and b.set_note(n["id"], "open")["state"] == "open"
    with pytest.raises(ReviewError):
        b.set_note(n["id"], "banana")


# ---------------- proposals
def test_a_caption_fix_becomes_a_proposal_then_accept(proj):
    b, ids = proj["b"], proj["ids"]
    n = b.add_note({"kind": "caption", "caption": ids["c1"]}, "Should say silk")
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "  My skin felt   like silk "}, [n["id"]])
    assert p["base_rev"] == proj["rev"] and p["new_rev"] == proj["rev"] + 1 and p["summary"] == 'Caption: "My skin felt like paper" to "My skin felt like silk"'
    assert p["same_length"] and p["kept"]["video"] == 2 and p["kept"]["captions"] == 1 and p["new"]["video"] is None
    assert b.project()["accepted"] == proj["rev"] and b.project()["proposal"] == p["id"]
    assert b.notes()[0]["state"] == "proposed" and b.notes()[0]["outdated"] is None           # its own change does not outdate it
    assert b.job()["what"] == "Preview of your change" and b.job()["state"] == "queued" and b.job()["stages"][0]["name"] == "Read the project"
    assert [v["kind"] for v in b.versions()][0] == "proposed"
    with pytest.raises(ReviewError):
        b.undo(p["batch"])
    assert b.accept(p["id"])["accepted"] == p["new_rev"]
    assert b.proposal() is None and b.notes()[0]["state"] == "done" and b.project()["accepted"] == p["new_rev"]
    v = b.versions()
    assert v[0]["kind"] == "version" and v[0]["current"] and v[0]["can_undo"] and v[0]["who"] == "You"
    with pytest.raises(ReviewError):
        b.accept(p["id"])


def test_reject_undoes_the_change_keeps_it_in_history_and_reopens_the_note(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    jid, _ = fake_render(proj, proj["rev"])
    n = b.add_note({"kind": "shot", "item": ids["hook"]}, "Shorter")
    p = b.fix({"kind": "trim", "id": ids["hook"], "out": 1.0}, [n["id"]])
    assert p["summary"] == "Clip ends 0.5 s earlier" and not p["same_length"] and p["base"]["video"]["job"] == jid
    assert svc.open("demo").doc["items"][ids["claim"]]["tl"]["in"] == 30                       # what follows moved up
    r = b.reject(p["id"])
    head = svc.open("demo")
    assert r["revision"] == head.revision == proj["rev"] + 2 and head.doc["items"][ids["hook"]]["tl"]["out"] == 45
    assert b.proposal() is None and b.notes()[0]["state"] == "open" and b.notes()[0]["proposal"] is None
    v = b.versions()
    assert [x["kind"] for x in v] == ["rejected", "version"] and v[1]["current"] and not v[0]["current"]
    assert b.timeline()["video"]["job"] == jid                                                 # same content, same render
    assert Jobs(proj["store"]).job(p["job"])["state"] == "cancelled"


def test_undo_makes_a_new_version_and_refuses_when_later_changes_block_it(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    p = b.fix({"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"})
    b.accept(p["id"])
    svc.apply("demo", p["new_rev"], [{"op": "caption.set_text", "id": ids["c2"], "text": "Now it is smooth"}], AGENT, "Reworded")
    with pytest.raises(ReviewError) as e:
        b.undo(p["batch"])
    assert e.value.code == "blocked" and e.value.status == 409
    last = b.versions()[0]
    r = b.undo(last["batch"])
    assert svc.open("demo").doc["captions"][ids["c2"]]["text"] == "Now it feels smooth" and r["revision"] == p["new_rev"] + 2
    assert b.versions()[0]["kind"] == "undo" and b.versions()[1]["undone"]


@pytest.mark.parametrize("change, code", [({"kind": "caption", "id": "cap_0000000000000000", "text": "x"}, "gone"), ({"kind": "caption", "id": None, "text": ""}, "gone"),
                                          ({"kind": "music", "gain_db": -3}, "no_music"), ({"kind": "paint"}, "bad_change"), (None, "bad_change"),
                                          ({"kind": "trim", "id": "itm_0000000000000000", "out": 1}, "gone")])
def test_fixes_refuse_what_they_cannot_do(proj, change, code):
    with pytest.raises(ReviewError) as e:
        proj["b"].fix(change)
    assert e.value.code == code
    assert proj["b"].proposal() is None and proj["svc"].open("demo").revision == proj["rev"]


def test_fix_rules_for_captions_and_trims(proj):
    b, ids = proj["b"], proj["ids"]
    for change, code in (({"kind": "caption", "id": ids["c1"], "text": " "}, "empty"), ({"kind": "caption", "id": ids["c1"], "text": "My skin felt like paper"}, "same"),
                         ({"kind": "trim", "id": ids["hook"], "out": 0.1}, "short"), ({"kind": "trim", "id": ids["hook"], "out": 1.5}, "same")):
        with pytest.raises(ReviewError) as e:
            b.fix(change)
        assert e.value.code == code
    with pytest.raises(ReviewError) as e:                                                      # past the end of the source file
        b.fix({"kind": "trim", "id": ids["hook"], "out": 60.0})
    assert e.value.code == "no_more" and "cannot end later" in e.value.message


def test_a_protected_caption_cannot_be_fixed(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    svc.apply("demo", proj["rev"], [{"op": "constraint.add", "target": {"id": ids["c1"]}, "property": "text", "allow": [], "instruction": "approved quote"}], {"kind": "human"})
    with pytest.raises(ReviewError) as e:
        b.fix({"kind": "caption", "id": ids["c1"], "text": "Something else"})
    assert e.value.code == "refused" and b.proposal() is None


# ---------------- jobs and files
def test_job_status_cancel_and_one_render_at_a_time(proj):
    b = proj["b"]
    assert b.job() is None
    r = b.render()
    j = b.job()
    assert j["id"] == r["job"] and j["live"] and j["what"] == f"Render of version {proj['rev']}" and j["total"] == 5 and j["usd"] == 0
    assert j["left_device"] == "Nothing left this device." and j["blocker"] is None and j["decisions"] == []
    with pytest.raises(ReviewError) as e:
        b.render()
    assert e.value.code == "busy"
    assert b.job_cancel(r["job"])["state"] == "cancelled" and not b.job()["live"]
    with pytest.raises(ReviewError):
        b.job_cancel("job_0000000000000000")


def test_a_blocked_job_tells_the_reviewer_why(proj):
    b = proj["b"]
    r = b.render()
    jobs = Jobs(proj["store"])
    with proj["store"].tx() as db:
        db.execute("UPDATE jobs SET state='waiting_for_resources' WHERE id=?", (r["job"],))
    jobs.set_blocker(r["job"], {"kind": "adobe", "message": "Premiere is exporting.", "clears": "the export finishes", "check": {"kind": "adobe_export"}, "numbers": {}, "since": 0})
    j = b.job()
    assert j["state"] == "waiting_for_resources" and j["live"] and j["blocker"] == {"kind": "adobe", "message": "Premiere is exporting.", "clears": "the export finishes"}


def test_recorded_render_gives_video_checks_mix_and_handoff(proj):
    b = proj["b"]
    jid, master = fake_render(proj)
    m = b.timeline()
    assert m["video"] == {"job": jid, "name": master.name, "url": f"/media/{jid}/{master.name}", "clean": None}
    sfx = next(t for t in m["tracks"] if t["id"] == "sfx")["clips"]
    assert sfx and sfx[0]["mix"] and sfx[0]["a"] == 1.0 and sfx[0]["text"] == "Whoosh 1"
    h = b.handoff()
    assert h["video"]["bytes"] == 2048 and h["package"]["files"] == 1 and h["accepted"] is True
    assert {g["kind"]: g["count"] for g in h["elements"]["native"]} == {"dialogue": 1, "sfx": 1, "shot": 1} and h["elements"]["rendered"][0]["kind"] == "title"
    assert b.media(jid, master.name) == master
    for bad in ("../state.db", "x/../../y.mp4", "handoff.exe", "missing.mp4"):
        with pytest.raises(ReviewError) as e:
            b.media(jid, bad)
        assert e.value.status == 404
    with pytest.raises(ReviewError):
        b.thumb("ast_../../x", 0)
    with pytest.raises(ReviewError):
        b.peaks("itm_0000000000000000")


def test_handoff_needs_a_render(proj):
    with pytest.raises(ReviewError) as e:
        proj["b"].handoff()
    assert e.value.code == "no_render"
    with pytest.raises(ReviewError):
        proj["b"].open_in_premiere()


def test_thumb_and_peaks_come_from_the_source_file(proj):
    b, ids = proj["b"], proj["ids"]
    clip = next(c for t in b.timeline()["tracks"] if t["id"] == "video" for c in t["clips"])
    t = b.thumb(clip["asset"], clip["frame"])
    assert t.is_file() and t.stat().st_size > 200 and t.parent.name == "thumbs"
    pk = b.peaks(ids["hook"])
    assert len(pk) >= 8 and max(pk) > 0.05 and b.peaks(ids["hook"]) == pk


def test_unknown_project_is_a_plain_error(tmp_path):
    store = Store(tmp_path / "ws")
    with pytest.raises(ReviewError) as e:
        LocalBackend(store, "nope")
    assert e.value.status == 404
    store.close()


def test_digest_is_stable_and_find_looks_everywhere(proj):
    doc = proj["svc"].open("demo").doc
    ids = proj["ids"]
    assert rm.digest(doc["items"][ids["hook"]]) == rm.digest(json.loads(json.dumps(doc["items"][ids["hook"]])))
    assert rm.find(doc, ids["c1"])["text"] == "My skin felt like paper" and rm.find(doc, "itm_nope") is None


# ---------------- the server
@pytest.fixture()
def web(proj):
    srv, app = make_server(proj["b"], port=0, token=TOKEN)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield {"port": app.port, "app": app, **proj}
    srv.shutdown()
    srv.server_close()


def req(web, method, path, body=None, token=TOKEN, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", web["port"], timeout=20)
    h = dict(headers or {})
    if token:
        h["X-Luigi-Token"] = token
    data = None
    if body is not None:
        data = json.dumps(body).encode() if not isinstance(body, bytes) else body
        h.setdefault("Content-Type", "application/json")
    c.request(method, path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r, raw


def test_server_needs_the_key_and_sends_strict_headers(web):
    r, raw = req(web, "GET", "/", token=None)
    assert r.status == 401 and b"luigi review" in raw
    r, raw = req(web, "GET", f"/?t={TOKEN}", token=None)
    assert r.status == 200 and TOKEN.encode() in raw and b"/static/app.js" in raw
    csp = r.getheader("Content-Security-Policy")
    assert "default-src 'none'" in csp and "script-src 'self'" in csp and "unsafe-inline" not in csp and "font-src 'self'" in csp
    assert r.getheader("X-Content-Type-Options") == "nosniff" and r.getheader("X-Frame-Options") == "DENY" and r.getheader("Cache-Control") == "no-store"
    assert req(web, "GET", "/api/state", token=None)[0].status == 401 and req(web, "GET", "/api/state", token="wrong")[0].status == 401


def test_server_serves_the_page_assets_and_only_those(web):
    for name, ctype in (("app.js", "application/javascript"), ("core.js", "application/javascript"), ("views.js", "application/javascript"), ("icons.js", "application/javascript"),
                        ("app.css", "text/css"), ("onest-latin.woff2", "font/woff2")):
        r, raw = req(web, "GET", f"/static/{name}", token=None)
        assert r.status == 200 and r.getheader("Content-Type").startswith(ctype) and len(raw) > 500
    for bad in ("/static/../server.py", "/static/index.html", "/static/App.JS", "/static/nope.js", "/static/"):
        assert req(web, "GET", bad, token=None)[0].status == 404
    assert req(web, "GET", "/api/nope")[0].status == 404


def test_server_refuses_other_hosts_and_origins(web):
    assert req(web, "GET", "/api/state", headers={"Host": "evil.example"})[0].status == 421
    assert req(web, "POST", "/api/notes", {"x": 1}, headers={"Origin": "http://evil.example"})[0].status == 403
    assert req(web, "POST", "/api/notes", b"a=1", headers={"Content-Type": "application/x-www-form-urlencoded"})[0].status == 415
    assert req(web, "POST", "/api/notes", {"x": 1}, token=None)[0].status == 401
    assert req(web, "POST", "/api/notes", b"x" * (70 * 1024))[0].status == 413
    assert req(web, "POST", "/api/notes", b"[1]")[0].status == 400 and req(web, "POST", "/api/nope", {})[0].status == 404


def test_server_round_trip_note_fix_accept(web):
    ids = web["ids"]
    r, raw = req(web, "GET", "/api/state")
    st = json.loads(raw)
    assert r.status == 200 and set(st) == {"project", "timeline", "notes", "versions", "proposal", "job", "sig", "asks", "styles", "zones", "live", "plan"} and st["proposal"] is None
    r, raw = req(web, "POST", "/api/notes", {"anchor": {"kind": "caption", "caption": ids["c1"]}, "text": "Fix this"})
    out = json.loads(raw)
    assert r.status == 200 and out["result"]["anchor"]["label"] == "Caption 1" and len(out["state"]["notes"]) == 1
    r, raw = req(web, "POST", "/api/notes", {"anchor": {"kind": "caption", "caption": ids["c1"]}, "text": ""})
    assert r.status == 400 and json.loads(raw)["code"] == "empty" and "Write what should change" in json.loads(raw)["error"]
    r, raw = req(web, "POST", "/api/fix", {"change": {"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}, "notes": [out["result"]["id"]]})
    p = json.loads(raw)["state"]["proposal"]
    assert r.status == 200 and p["new_rev"] == web["rev"] + 1
    r, raw = req(web, "POST", "/api/fix", {"changes": [{"kind": "caption", "id": ids["c2"], "text": ""}], "dry": True})
    assert r.status == 400
    r, raw = req(web, "GET", f"/api/compare?a={web['rev']}&b={web['rev'] + 1}")
    assert r.status == 200 and json.loads(raw)["affected"] == [ids["c1"]]
    r, raw = req(web, "GET", "/api/job")
    assert json.loads(raw)["head"] == web["rev"] + 1 and json.loads(raw)["job"]["live"]
    r, raw = req(web, "POST", "/api/accept", {"id": p["id"]})
    st = json.loads(raw)["state"]
    assert r.status == 200 and st["proposal"] is None and st["notes"][0]["state"] == "done" and st["versions"][0]["current"]
    r, raw = req(web, "GET", f"/api/timeline?rev={web['rev']}")
    assert json.loads(raw)["revision"] == web["rev"] and json.loads(raw)["lines"][0]["text"] == "My skin felt like paper"
    assert req(web, "GET", "/api/timeline?rev=999")[0].status == 404 and req(web, "GET", "/api/handoff")[0].status == 409


def test_server_streams_video_with_ranges_and_blocks_traversal(web):
    jid, master = fake_render(web)
    url = f"/media/{jid}/{master.name}"
    r, raw = req(web, "GET", url + f"?t={TOKEN}", token=None)
    assert r.status == 200 and len(raw) == 2048 and r.getheader("Accept-Ranges") == "bytes" and r.getheader("Content-Type") == "video/mp4"
    r, raw = req(web, "GET", url, headers={"Range": "bytes=10-19"})
    assert r.status == 206 and raw == bytes(range(10, 20)) and r.getheader("Content-Range") == "bytes 10-19/2048"
    r, raw = req(web, "GET", url, headers={"Range": "bytes=-4"})
    assert r.status == 206 and len(raw) == 4
    assert req(web, "GET", url, headers={"Range": "bytes=9999-"})[0].status == 416
    assert req(web, "HEAD", url)[0].status == 200 and req(web, "GET", url, token=None)[0].status == 401
    for bad in (f"/media/{jid}/..%2F..%2Fstate.db", f"/media/{jid}/x/y.mp4", f"/media/{jid}/handoff.json", "/media/job_0000000000000000/a.mp4", "/thumb/ast_x/1.png", "/thumb/ast_x/zz.jpg"):
        assert req(web, "GET", bad)[0].status in (400, 404)
    clip = next(c for t in web["b"].timeline()["tracks"] if t["id"] == "video" for c in t["clips"])
    r, raw = req(web, "GET", f"/thumb/{clip['asset']}/{clip['frame']}.jpg")
    assert r.status == 200 and raw[:2] == b"\xff\xd8" and "max-age" in r.getheader("Cache-Control")
    r, raw = req(web, "GET", f"/api/peaks?item={web['ids']['hook']}")
    assert r.status == 200 and len(json.loads(raw)) >= 8


def test_cli_has_the_review_command():
    from luigi.cli import build_parser
    a = build_parser().parse_args(["review", "demo", "--port", "0", "--no-browser"])
    assert a.project == "demo" and a.no_browser and a.fn.__name__ == "cmd_review"


def test_database_migration_five_adds_the_review_tables(proj):
    store = proj["store"]
    assert store.schema_version() >= 5
    names = {r[0] for r in store.q("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"review_notes", "review_proposals"} <= names


# ---------------- round 1 review findings
def test_reject_never_leaves_a_stuck_proposal(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    svc.apply("demo", p["new_rev"], [{"op": "caption.set_text", "id": ids["c1"], "text": "My skin felt like satin"}], AGENT, "Reworded")
    r = b.reject(p["id"])                                    # a later change sits on top: it cannot be removed, so it closes as a version
    assert r["kept"] == p["id"] and "ordinary version" in r["message"] and b.proposal() is None
    assert svc.open("demo").doc["captions"][ids["c1"]]["text"] == "My skin felt like satin"
    assert [v["kind"] for v in b.versions()][:2] == ["version", "version"]
    p2 = b.fix({"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"})
    svc.undo("demo", p2["batch"], p2["new_rev"], AGENT)      # undone elsewhere: reject just closes it
    assert b.reject(p2["id"])["rejected"] == p2["id"] and b.proposal() is None
    assert svc.open("demo").doc["captions"][ids["c2"]]["text"] == "Now it feels soft"


def test_fix_only_claims_open_notes_and_undo_reopens_them(proj):
    b, ids = proj["b"], proj["ids"]
    done = b.add_note({"kind": "caption", "caption": ids["c1"]}, "Old")
    live = b.add_note({"kind": "caption", "caption": ids["c1"]}, "Change the word")
    b.set_note(done["id"], "dismissed")
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}, [done["id"], live["id"]])
    st = {n["id"]: n["state"] for n in b.notes()}
    assert st == {done["id"]: "dismissed", live["id"]: "proposed"}
    b.accept(p["id"])
    assert {n["id"]: n["state"] for n in b.notes()}[live["id"]] == "done"
    b.undo(p["batch"])
    st = {n["id"]: n["state"] for n in b.notes()}
    assert st == {done["id"]: "dismissed", live["id"]: "open"}


def test_a_proposal_whose_content_was_rendered_before_reuses_that_render(proj):
    b, ids = proj["b"], proj["ids"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    jid, _ = fake_render(proj, p["new_rev"])
    with proj["store"].tx() as db:
        db.execute("UPDATE jobs SET state='cancelled' WHERE id=?", (p["job"],))
    b.reject(p["id"])
    p2 = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    assert p2["job"] is None and p2["new"]["video"]["job"] == jid


def test_pulse_changes_when_anything_the_page_shows_changes(proj):
    b, ids = proj["b"], proj["ids"]
    s0 = b.pulse()["sig"]
    n = b.add_note({"kind": "shot", "item": ids["hook"]}, "x")
    s1 = b.pulse()["sig"]
    b.set_note(n["id"], "done")
    s2 = b.pulse()["sig"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    s3 = b.pulse()["sig"]
    b.accept(p["id"])                                        # accepting does not change the head: the signature still must
    s4 = b.pulse()
    assert len({s0, s1, s2, s3, s4["sig"]}) == 5 and s4["head"] == p["new_rev"] and s4["job"]["proposal"] is False


def test_shot_notes_only_take_picture_items_and_boxes_are_clamped(proj):
    b = proj["b"]
    with pytest.raises(ReviewError):
        b.add_note({"kind": "region", "t": 1, "box": [1.0, 0.2, 0.5, 0.5]}, "x")     # nothing left of the frame after clamping
    g = b.add_note({"kind": "region", "t": 1, "box": [0.9, 0.9, 0.5, 0.5]}, "x")
    assert g["anchor"]["box"] == [0.9, 0.9, 0.1, 0.1]


def test_server_survives_odd_tokens_and_wrong_types(web):
    assert req(web, "GET", "/api/state", token=None, headers={"X-Luigi-Token": "caf\u00e9".encode("latin-1", "replace").decode("latin-1")})[0].status == 401
    assert req(web, "GET", "/api/state?t=%C3%A9", token=None)[0].status == 401
    for body in ({"anchor": {"kind": "range", "a": 0, "b": 1}, "text": 5}, {"change": "x"}, {"change": {"kind": "trim", "id": web["ids"]["hook"], "out": float("inf")}},
                 {"change": {"kind": "trim", "id": web["ids"]["hook"], "out": "soon"}}):
        path = "/api/notes" if "anchor" in body else "/api/fix"
        r, raw = req(web, "POST", path, json.dumps(body).encode())
        assert r.status == 400 and json.loads(raw)["error"], body
    r, raw = req(web, "GET", "/api/job")
    assert r.status == 200 and set(json.loads(raw)) == {"job", "head", "sig", "asks"}
    assert req(web, "GET", "/favicon.ico", token=None)[0].status == 204


# ---------------- round 2 of the code review
def test_version_numbers_only_count_accepted_changes(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    v0 = b.project()["version"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    assert p["base_version"] == v0 and p["next_version"] == v0 + 1 and b.project()["version"] == v0      # a proposal has no number yet
    assert b.job()["what"] == "Preview of your change"
    assert b.accept(p["id"])["version"] == v0 + 1 and b.project()["version"] == v0 + 1
    assert b.versions()[0]["label"] == v0 + 1 and b.timeline()["version"] == v0 + 1
    p2 = b.fix({"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"})
    assert p2["base_version"] == v0 + 1 and p2["next_version"] == v0 + 2
    b.reject(p2["id"])                                       # two revisions underneath (the change and its undo), no new number
    assert b.project()["version"] == v0 + 1 and svc.open("demo").revision == p2["new_rev"] + 1
    assert [x["label"] for x in b.versions() if x["kind"] == "version"][0] == v0 + 1
    u = b.undo(p["batch"])                                   # an undo is a version of its own
    assert b.project()["version"] == v0 + 2 and b.versions()[0]["kind"] == "undo" and b.versions()[0]["label"] == v0 + 2
    assert b.versions()[0]["same_as"] is None                # the rejected pair sits between, so "same as" is not claimed
    p3 = b.fix({"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"})
    svc.apply("demo", p3["new_rev"], [{"op": "caption.set_text", "id": ids["c2"], "text": "Now it is smooth"}], AGENT, "Reworded")
    assert b.reject(p3["id"])["kept"] == p3["id"]            # kept: it and the change on top both count
    assert b.project()["version"] == v0 + 4 and u["revision"] < svc.open("demo").revision


def test_an_undo_of_the_last_version_says_which_version_it_matches(proj):
    b, ids = proj["b"], proj["ids"]
    v0 = b.project()["version"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    b.accept(p["id"])
    b.undo(p["batch"])
    assert b.versions()[0]["same_as"] == v0


def test_a_kept_change_answers_its_notes(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    n = b.add_note({"kind": "caption", "caption": ids["c1"]}, "Should say silk")
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}, [n["id"]])
    svc.apply("demo", p["new_rev"], [{"op": "caption.set_text", "id": ids["c1"], "text": "My skin felt like satin"}], AGENT, "Reworded")
    assert "kept" in b.reject(p["id"]) and b.notes()[0]["state"] == "done"


def test_accept_stands_even_when_the_render_cannot_be_queued(proj, monkeypatch):
    b, ids = proj["b"], proj["ids"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    Jobs(proj["store"]).cancel(p["job"], "user:test")

    def boom(*a, **k):
        raise RuntimeError("no room")

    monkeypatch.setattr(b.jobs, "submit", boom)
    r = b.accept(p["id"])
    assert r["accepted"] == p["new_rev"] and r["render"] == "failed" and b.proposal() is None


def test_a_trim_cannot_run_past_the_end_of_the_source(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    doc = svc.open("demo").doc
    it = doc["items"][ids["hook"]]
    clip = next(c for t in b.timeline()["tracks"] for c in t["clips"] if c["id"] == ids["hook"] and c["kind"] == "video")
    left = doc["assets"][it["asset"]]["frames"] - it["src"]["out"]
    assert clip["room"] is not None and clip["room"] >= 0
    with pytest.raises(ReviewError) as e:
        b.fix({"kind": "trim", "id": ids["hook"], "out": (it["tl"]["out"] + left + 300) / 30})
    assert e.value.code == "no_more" and "frame" not in e.value.message and b.proposal() is None


def test_media_names_cannot_leave_the_render_folder(proj):
    b = proj["b"]
    jid, master = fake_render(proj, proj["rev"])
    assert b.media(jid, master.name) == master
    (master.parent.parent / "secret.mp4").write_bytes(b"x")
    for bad in ("../secret.mp4", "..\\secret.mp4", "package/../demo_9x16_h264.mp4", "/etc/hosts", "handoff.json", ".."):
        with pytest.raises(ReviewError) as e:
            b.media(jid, bad)
        assert e.value.status == 404


# ---------------- round 3 of the code review
def test_server_decodes_media_names_and_still_keeps_them_inside(web):
    jid, master = fake_render(web)
    odd = master.with_name("demo cut #2 100%.mp4")
    odd.write_bytes(b"abcd")
    (master.parent.parent / "secret.mp4").write_bytes(b"x")
    from urllib.parse import quote
    r, raw = req(web, "GET", f"/media/{jid}/{quote(odd.name)}")
    assert r.status == 200 and raw == b"abcd" and "max-age" in r.getheader("Cache-Control")      # spaces, # and % survive the round trip
    for bad in ("%2e%2e%2fsecret.mp4", "..%2Fsecret.mp4", "..%5Csecret.mp4", "%252e%252e%252fsecret.mp4", "secret.mp4%00.mp4", "%2Fetc%2Fhosts"):
        assert req(web, "GET", f"/media/{jid}/{bad}")[0].status in (400, 404), bad


def test_a_server_fault_does_not_reach_the_page(web, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("/Users/someone/secret/path exploded")

    monkeypatch.setattr(web["b"], "pulse", boom)
    r, raw = req(web, "GET", "/api/job")
    body = json.loads(raw)
    assert r.status == 500 and body["code"] == "server" and "secret" not in body["error"] and "exploded" not in body["error"]
    assert "RuntimeError" in capsys.readouterr().err


def test_a_paused_render_keeps_its_worker_and_a_question_does_not(proj, monkeypatch):
    b = proj["b"]
    jid = Jobs(proj["store"]).submit(b.pid, "render", rev=proj["rev"])
    calls = []
    monkeypatch.setattr(b, "_ensure_worker", lambda: calls.append(1))
    for state, want in (("waiting_for_resources", 1), ("waiting_for_input", 0), ("running", 1)):
        with proj["store"].tx() as db:
            db.execute("UPDATE jobs SET state=? WHERE id=?", (state, jid))
        calls.clear()
        b.job()
        assert len(calls) == want, state


def test_a_trim_reads_as_one_change_not_fifteen():
    from luigi.review.local import plain_list
    out = plain_list(["Shot 'hook' on the timeline: 0:00.00 -> 0:05.24 -> 0:00.00 -> 0:05.06", "Shot 'hook': a.mov 0:00.21 -> 0:06.09 -> a.mov 0:00.21 -> 0:06.03",
                      "Shot 'close' on the timeline: 0:10.24 -> 0:15.24 -> 0:10.06 -> 0:15.06", "Caption timing: 0:13.03 -> 0:14.00 -> 0:12.15 -> 0:13.12"])
    assert out == ["Clip \u201cHook\u201d now ends at 0:05.2 (was 0:05.8)", "2 later clips and captions move 0.6 s earlier"]
    assert plain_list(['Caption text: "a" -> "b"']) == ['Caption text: "a" to "b"']
    # apostrophes in what people wrote are left alone
    assert plain_list(['Caption text: "I don\'t know" -> "it\'s fine"']) == ['Caption text: "I don\'t know" to "it\'s fine"']
    # a one-frame trim is a trim, not a move; a move with no trim does not say "with it"; mixed shifts give no number
    assert plain_list(["Caption timing: 1:10.00 -> 1:11.00 -> 1:11.00 -> 1:12.00"]) == ["1 item moves 1.0 s later"]
    assert plain_list(["Caption timing: 0:01.00 -> 0:02.00 -> 0:02.00 -> 0:03.00", "Caption timing: 0:05.00 -> 0:06.00 -> 0:07.00 -> 0:08.00"]) == ["2 items move"]
    one = plain_list(["Shot 'a' on the timeline: 0:00.00 -> 0:02.00 -> 0:00.00 -> 0:01.29"])
    assert one == ["Clip \u201cA\u201d now ends at 0:02.0 (was 0:02.0)"]        # a one-frame trim is told as a trim (times show tenths)
    # a slip (same place on the timeline, another part of the source) keeps its line; 29.97 moves are still moves
    slip = plain_list(["Shot 'hook': a.mov 0:00.21 -> 0:06.09 -> a.mov 0:01.21 -> 0:07.09"])
    assert len(slip) == 1 and "a.mov" in slip[0]
    from luigi.project.timebase import Rate
    r = Rate.parse("30000/1001")
    lines = [f"Caption timing: {r.timecode(a)} -> {r.timecode(a + 31)} -> {r.timecode(a + 60)} -> {r.timecode(a + 91)}" for a in range(7, 1800, 45)]
    assert plain_list(lines, fps=float(r.fps)) == [f"{len(lines)} items move 2.0 s later"]


def test_a_fault_log_is_redacted_and_accept_survives_a_label_fault(proj, monkeypatch, capsys):
    b, ids = proj["b"], proj["ids"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})

    def boom(*a, **k):
        raise RuntimeError("labels broke")

    def boom_path(*a, **k):
        raise RuntimeError("provider said no: api_key=abcd1234efgh5678")

    monkeypatch.setattr(b.jobs, "submit", boom_path)
    Jobs(proj["store"]).cancel(p["job"], "user:test")
    monkeypatch.setattr(b, "_labels", boom)
    r = b.accept(p["id"])
    assert r["accepted"] == p["new_rev"] and r["version"] is None and r["render"] == "failed"
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "abcd1234efgh5678" not in err          # the terminal gets the fault, with secrets redacted
    monkeypatch.undo()
    assert b.proposal() is None


def test_current_version_while_a_change_waits(proj):
    b, ids = proj["b"], proj["ids"]
    p0 = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    b.accept(p0["id"])
    p = b.fix({"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"})
    v = b.versions()
    assert v[0]["kind"] == "proposed" and not v[0]["current"] and v[1]["current"] and v[1]["rev"] == p["base_rev"]
    b.reject(p["id"])
    v = b.versions()
    assert [x["current"] for x in v if x["kind"] == "version"][0] and sum(1 for x in v if x["current"]) == 1
    b.undo(p0["batch"])
    assert b.versions()[0]["summary"].startswith("Undid version ") and b.versions()[0]["current"]


def test_version_numbers_survive_a_proposal_state_change_with_the_head_unmoved(proj):
    b, ids = proj["b"], proj["ids"]
    v0 = b.project()["version"]
    p = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"})
    assert b.project()["version"] == v0                      # memoised while it is open
    b.accept(p["id"])                                        # the head does not move on accept; the number must
    assert b.project()["version"] == v0 + 1


# ---------------- round 7: Ravindra's review
def test_many_fixes_make_one_revision_and_one_render(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    v0, head0 = b.project()["version"], svc.open("demo").revision
    assert b.fix([{"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}], dry=True)["ok"]
    assert svc.open("demo").revision == head0 and b.proposal() is None            # a dry run writes nothing
    with pytest.raises(ReviewError):
        b.fix([{"kind": "caption", "id": ids["c1"], "text": ""}], dry=True)
    p = b.fix([{"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}, {"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"},
               {"kind": "trim", "id": ids["hook"], "out": 1.0}])
    assert p["summary"] == "Changed 2 captions and 1 clip end" and p["new_rev"] == head0 + 1 and p["next_version"] == v0 + 1
    doc = svc.open("demo").doc
    assert doc["captions"][ids["c1"]]["text"] == "My skin felt like silk" and doc["captions"][ids["c2"]]["text"] == "Now it feels smooth" and doc["items"][ids["hook"]]["tl"]["out"] == 30
    jobs = proj["store"].q("SELECT id, state FROM jobs WHERE project=?", (b.pid,))
    assert len(jobs) == 1                                                         # one render for three edits
    assert b.accept(p["id"])["version"] == v0 + 1


def test_a_fix_while_a_change_waits_is_folded_into_it(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    v0 = b.project()["version"]
    n = b.add_note({"kind": "caption", "caption": ids["c1"]}, "Should say silk")
    p1 = b.fix({"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}, [n["id"]])
    p2 = b.fix([{"kind": "caption", "id": ids["c2"], "text": "Now it feels smooth"}])
    assert p2["id"] != p1["id"] and p2["base_rev"] == p1["base_rev"] and p2["summary"] == "Changed 2 captions" and p2["next_version"] == v0 + 1
    assert b.project()["version"] == v0 and b.notes()[0]["state"] == "proposed" and b.notes()[0]["proposal"] == p2["id"]
    assert [v["kind"] for v in b.versions()].count("proposed") == 1 and not any(v["kind"] == "rejected" for v in b.versions())
    live = [r for r in proj["store"].q("SELECT state FROM jobs WHERE project=?", (b.pid,)) if r["state"] in ("queued", "running")]
    assert len(live) == 1                                                         # the older preview was stopped
    b.reject(p2["id"])
    doc = svc.open("demo").doc
    assert doc["captions"][ids["c1"]]["text"] == "My skin felt like paper" and doc["captions"][ids["c2"]]["text"] == "Now it feels soft"
    assert b.project()["version"] == v0 and b.notes()[0]["state"] == "open"


def test_edit_captions_switch_waits_for_a_style_change(proj):
    """Ravindra, after round 9: "just show the edit caption button only after a different caption style is selected".
    The page compares the style in force with the one the cut came with, which the server reports and never moves."""
    b = proj["b"]
    first = b.timeline()
    assert first["caption_preset_first"] == first["caption_preset"] == ""           # nothing chosen yet: no switch
    style = b.styles()[0]["id"]
    p = b.fix([{"kind": "style", "preset": style}])
    tl = b.timeline()
    assert tl["caption_preset"] == style and tl["caption_preset_first"] == ""          # a different style: the switch shows
    b.accept(p["id"])
    assert b.timeline()["caption_preset"] == style and b.timeline()["caption_preset_first"] == ""   # and stays once accepted
    assert b.timeline(first["revision"])["caption_preset"] == b.timeline(first["revision"])["caption_preset_first"]   # the first version again: no switch
    js = (pathlib.Path(rm.__file__).parent / "static" / "app.js").read_text()
    assert "liveStyle().id !== (S.tl.caption_preset_first" in js and "|| !styleChanged()) return null" in js


def test_caption_style_is_a_change_like_any_other(proj):
    b, svc = proj["b"], proj["svc"]
    styles = b.styles()
    assert len(styles) >= 10 and {"id", "name", "family", "preview"} <= set(styles[0])
    p = b.fix([{"kind": "style", "preset": styles[0]["id"]}])
    assert p["summary"].startswith('Caption style: "Standard" to "') and svc.open("demo").doc["brief"]["caption_preset"] == styles[0]["id"]
    assert b.timeline()["caption_preset"] == styles[0]["id"]
    assert p["diff"] == [f'Caption style: "Standard" to "{styles[0]["name"]}"']                 # never the raw project field
    with pytest.raises(ReviewError):
        b.fix([{"kind": "style", "preset": "no.such"}])


def test_any_two_versions_can_be_compared(proj):
    b, ids = proj["b"], proj["ids"]
    r0 = proj["rev"]
    p = b.fix([{"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}])
    b.accept(p["id"])
    c = b.compare(r0, p["new_rev"])
    assert c["a_version"] + 1 == c["b_version"] and not c["same"] and c["same_length"] and c["affected"] == [ids["c1"]]
    assert c["diff"] == ['Caption at 0:00.1: "My skin felt like paper" to "My skin felt like silk"'] and c["base"]["tracks"] and c["new"]["video"] is None
    assert b.compare(r0, r0)["same"] and b.compare(r0, r0)["diff"] == []


def test_further_video_and_audio_tracks_get_their_own_rows(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    from luigi.project.ids import new_id
    doc = svc.open("demo").doc
    tracks = doc["tracks"] + [{"id": "V3", "kind": "video", "role": "overlay"}, {"id": "A4", "kind": "audio", "role": "extra"}]
    rows0 = [t["id"] for t in b.timeline()["tracks"]]
    assert rows0 == ["text", "captions", "graphics", "broll", "video", "voice", "music", "sfx"] and [t["tid"] for t in b.timeline()["tracks"]][3:] == ["V2", "V1", "A1", "A2", "A3"]
    from luigi.review import readmodel as rm
    d2 = json.loads(json.dumps(doc))
    d2["tracks"] = tracks
    hook = d2["items"][ids["hook"]]
    d2["items"][new_id("itm")] = {**hook, "track": "V3", "tl": {"in": 0, "out": 10}}
    d2["items"][new_id("itm")] = {**hook, "track": "A4", "tl": {"in": 5, "out": 20}}
    rows = rm.build(d2)["tracks"]
    assert [t["id"] for t in rows] == ["text", "captions", "graphics", "v:V3", "broll", "video", "voice", "music", "sfx", "a:A4"]
    assert rows[3]["clips"][0]["kind"] == "video" and rows[9]["clips"][0]["kind"] == "audio"


def test_two_trims_in_one_batch_each_land_where_they_were_dragged(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    d0 = svc.open("demo").doc["items"]
    assert (d0[ids["hook"]]["tl"], d0[ids["claim"]]["tl"]) == ({"in": 0, "out": 45}, {"in": 45, "out": 81})
    # as dragged on the page: hook's end from 1.5 s to 1.0 s, claim's end from 2.7 s to 2.2 s
    b.fix([{"kind": "trim", "id": ids["hook"], "out": 1.0, "was": 1.5}, {"kind": "trim", "id": ids["claim"], "out": 2.2, "was": 2.7}])
    d = svc.open("demo").doc["items"]
    assert d[ids["hook"]]["tl"] == {"in": 0, "out": 30} and d[ids["claim"]]["tl"] == {"in": 30, "out": 51}       # each lost 0.5 s


def test_a_fold_is_refused_when_the_project_moved_and_leaves_the_preview_alone(proj):
    b, ids, svc = proj["b"], proj["ids"], proj["svc"]
    p = b.fix([{"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}])
    svc.apply("demo", p["new_rev"], [{"op": "caption.set_text", "id": ids["c2"], "text": "Now it is smooth"}], AGENT, "Reworded")
    with pytest.raises(ReviewError) as e:
        b.fix([{"kind": "caption", "id": ids["c2"], "text": "Smooth"}])
    assert e.value.code == "moved" and e.value.status == 409
    assert b.proposal()["id"] == p["id"] and Jobs(proj["store"]).job(p["job"])["state"] == "queued"


def test_only_a_changed_style_is_called_a_style_change():
    from luigi.review.local import plain_list
    assert plain_list(["Project brief: {'audience': 'Women', 'caption_preset': 'karaoke.box_jump'} -> {'audience': 'Women 25 to 40', 'caption_preset': 'karaoke.box_jump'}"]) == ["The project brief changed"]
    assert plain_list(["Project brief: {} -> {'caption_preset': 'karaoke.box_jump'}"]) == ['Caption style: "Standard" to "Karaoke box jump"']


def test_the_style_can_go_back_to_standard_and_compare_names_what_differs(proj):
    b, svc = proj["b"], proj["svc"]
    r0 = proj["rev"]
    p = b.fix([{"kind": "style", "preset": "karaoke.box_jump"}])
    b.accept(p["id"])
    assert b.compare(r0, p["new_rev"])["diff"] == ['Caption style: "Standard" to "Karaoke box jump"']
    p2 = b.fix([{"kind": "style", "preset": ""}])
    assert p2["summary"] == 'Caption style: "Karaoke box jump" to "Standard"' and svc.open("demo").doc["brief"]["caption_preset"] == ""   # B6.5: Standard is kept as a choice


# ---------------- after B4: agents' requests and activity in the review app
def _ask(proj, summary="Trim the hook"):
    from luigi.agent import approvals
    b = proj["b"]
    return approvals.request(proj["store"], b.pid, proj["svc"].open("demo").revision, {"item.trim"}, None, summary, {"kind": "agent", "name": "claude-code"}, "local")


def test_agents_requests_show_up_and_the_persons_actions_join_the_same_log(proj):
    b, ids = proj["b"], proj["ids"]
    assert b.agents()["pending"] == [] and b.pulse()["asks"] == 0
    sig0 = b.pulse()["sig"]
    a = _ask(proj)
    snap = b.agents()
    assert [x["id"] for x in snap["pending"]] == [a["id"]] and snap["pending"][0]["requested_by"] == "claude-code" and b.pulse()["asks"] == 1
    assert b.pulse()["sig"] != sig0                                             # the page hears about it on its next poll
    p = b.fix([{"kind": "caption", "id": ids["c1"], "text": "My skin felt like silk"}])
    b.accept(p["id"])
    words = [c["who"] + ": " + c["detail"] for c in b.agents()["calls"]]
    assert any(w.startswith("person (review app): accepted as version") for w in words) and any("Caption:" in w for w in words)


def test_an_approval_from_the_review_app_needs_the_one_time_browser_session(web):
    a = _ask(web)
    from http.client import HTTPConnection
    app = web["app"]
    r, raw = req(web, "GET", "/api/agents")
    assert r.status == 200 and json.loads(raw)["can_approve"] is False and json.loads(raw)["pending"][0]["id"] == a["id"]
    # the one-time code makes a browser session; the same code does not work twice
    c = HTTPConnection("127.0.0.1", web["port"], timeout=10)
    c.request("GET", f"/?t={TOKEN}&c={app.code}", headers={"Host": f"127.0.0.1:{web['port']}"})
    resp = c.getresponse()
    resp.read()
    cookie = (resp.getheader("Set-Cookie") or "").split(";")[0]
    assert cookie.startswith(f"luigi_rs_{web['port']}=") and app.code is None  # one cookie per page (N1)
    r, raw = req(web, "POST", "/api/approval", {"id": a["id"], "action": "approve", "exact": True}, headers={"Cookie": cookie})
    out = json.loads(raw)["result"]
    assert r.status == 200 and out["approval"]["status"] == "granted"
    b2 = _ask(web, "Another change")
    r, raw = req(web, "POST", "/api/approval", {"id": b2["id"], "action": "decline"})          # no session: it works, and is flagged in the log
    assert r.status == 200 and json.loads(raw)["result"]["confirmed"] is False
    r, raw = req(web, "POST", "/api/approval", {"id": "apr_0000000000000000", "action": "approve"})
    assert r.status == 404


# ---------------- round 8: one Changes list, live captions
def test_a_note_can_be_reworded_but_not_emptied(proj):
    b, ids = proj["b"], proj["ids"]
    n = b.add_note({"kind": "shot", "item": ids["claim"]}, "Too long")
    assert b.edit_note(n["id"], "  Too long by half a second  ")["text"] == "Too long by half a second"
    assert b.notes()[0]["anchor"] == n["anchor"] and b.notes()[0]["state"] == "open"        # only the words change
    with pytest.raises(ReviewError) as e:
        b.edit_note(n["id"], "   ")
    assert e.value.code == "empty"
    with pytest.raises(ReviewError) as e:
        b.edit_note("nte_missing", "x")
    assert e.value.code == "no_note"


def test_every_caption_style_carries_the_engines_own_numbers():
    from luigi.edit.text import captions as TC
    from luigi.review.local import caption_live, caption_styles

    styles = {s["id"]: s for s in caption_styles()}
    assert set(styles) == set(TC.PRESETS)
    for pid, s in styles.items():
        cp, d = TC.PRESETS[pid]["params"], s["draw"]
        assert (d["mode"], d["hi"], d["colour"], d["y"], d["stroke"]) == (cp["mode"], cp["hi"], cp["colour"], cp["y"], cp["stroke"])
        assert d["px"] > 20 and d["lh"] >= cp["line_height"] and d["y_of"] == "frame"
        # a style the browser cannot draw the engine's way says so; one with nothing special is not marked
        assert bool(s["approx"]) == (cp["in"] != "cut" or cp["out"] != "cut" or bool(cp["two_tier"]) or bool(cp["tablet"]) or cp["family"] == "Bebas Neue")
    live = caption_live()
    std = live["standard"]
    assert std["y_of"] == "safe" and std["px"] == 74 and std["family"] in live["fonts"] and std["lh"] > 1
    assert all(f["upright"].startswith("/font/") for f in live["fonts"].values())


def test_the_caption_free_picture_and_the_engines_layout_reach_the_timeline(proj):
    b = proj["b"]
    _, master = fake_render(proj)
    assert b.timeline()["video"]["clean"] is None                      # a render made before live captions: the rendered video plays
    clean = master.with_name("demo_9x16_nocaptions.mp4")
    clean.write_bytes(b"x" * 64)
    v = b.timeline()["video"]
    assert v["clean"].endswith("/demo_9x16_nocaptions.mp4") and v["pages"] == {} and v["canvas"] == [1080, 1920]
    x0, y0, x1, y1 = v["safe"]
    assert 0 < x0 < x1 < 1080 and 0 < y0 < y1 < 1920
    lines = b.timeline()["lines"]
    lay = {"size": [1080, 1920], "preset": None, "pages": [{"size": 74 - i, "lines": [ln["text"]], "words": []} for i, ln in enumerate(lines)]}
    master.with_name("demo_9x16_caption_layout.json").write_text(json.dumps(lay))
    pages = b.timeline()["video"]["pages"]
    assert list(pages) == [ln["id"] for ln in lines] and pages[lines[0]["id"]] == {"px": 74.0, "lines": [lines[0]["text"]]}
    assert b.media(b.timeline()["video"]["job"], "demo_9x16_nocaptions.mp4") == clean


def test_server_serves_bundled_caption_fonts_and_nothing_else(web):
    from luigi.review.local import caption_live

    url = caption_live()["fonts"]["Open Sans"]["upright"]
    r, body = req(web, "GET", url)
    assert r.status == 200 and len(body) > 10000
    assert req(web, "GET", url, token="nope")[0].status in (401, 403)
    for bad in ("/font/..%2F..%2Fpyproject.toml", "/font/NoSuchFont.ttf", "/font/"):
        assert req(web, "GET", bad)[0].status == 404
    state = json.loads(req(web, "GET", "/api/state")[1])
    assert state["live"]["standard"]["family"] and state["styles"][0]["draw"]["family"]


def test_server_rewords_a_note(web):
    state = json.loads(req(web, "GET", "/api/state")[1])
    clip = next(c for t in state["timeline"]["tracks"] if t["id"] == "video" for c in t["clips"])
    r, body = req(web, "POST", "/api/notes", {"anchor": {"kind": "shot", "item": clip["id"]}, "text": "Too long"})
    nid = json.loads(body)["result"]["id"]
    r, body = req(web, "POST", "/api/notes/edit", {"id": nid, "text": "Trim half a second"})
    assert r.status == 200 and json.loads(body)["result"]["text"] == "Trim half a second"
    assert req(web, "POST", "/api/notes/edit", {"id": nid, "text": ""})[0].status == 400


def test_the_render_job_asks_for_the_caption_free_picture_and_deliver_knows_the_option():
    import inspect

    from luigi.edit.caps.deliver import Deliver
    from luigi.jobs import render as R

    assert Deliver.defaults["review_picture"] is False                 # off unless asked: other callers of deliver are unchanged
    assert '"review_picture": True' in inspect.getsource(R)


def test_the_engine_pages_the_captions_for_the_live_view(proj, web):
    b = proj["b"]
    lines = b.timeline()["lines"]
    std = b.caption_layout("")
    said = lambda r: " ".join(w["w"] for pg in r["pages"] for w in pg["words"])      # noqa: E731
    assert said(std) == " ".join(ln["text"] for ln in lines) and std["preset"] == ""
    for pg in std["pages"]:
        assert pg["a"] < pg["b"] and pg["px"] > 20 and sorted(i for ln in pg["lines"] for i in ln) == list(range(len(pg["words"])))
    short = b.caption_layout("hormozi.quiet")                         # three words a page at most: the engine re-pages for the style
    assert max(len(pg["words"]) for pg in short["pages"]) <= 3 and len(short["pages"]) >= len(std["pages"])
    changed = b.caption_layout("", {lines[0]["id"]: "Entirely new words here"})
    assert "entirely new words here" in said(changed).lower()
    first = [w for pg in changed["pages"] for w in pg["words"]][:4]
    assert first[0]["a"] == pytest.approx(lines[0]["a"], abs=0.01) and first[-1]["b"] <= lines[0]["b"] + 0.01      # they share the caption's own time
    with pytest.raises(ReviewError) as e:
        b.caption_layout("no.such.style")
    assert e.value.code == "bad_style"
    with pytest.raises(ReviewError):
        b.caption_layout("", {lines[0]["id"]: "x" * 201})
    r, body = req(web, "POST", "/api/captions/layout", {"preset": "karaoke.box_jump", "texts": {}})
    out = json.loads(body)
    assert r.status == 200 and out["result"]["pages"] and "state" not in out          # a read: nothing changed, no state sent

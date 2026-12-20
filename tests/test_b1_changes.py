"""B1 slice 2: the change service: operations and inverses, atomic batches, diffs, undo, conflicts, constraints."""
import concurrent.futures as cf
import copy

import pytest

from luigi.project import Store, doc_sha, new_id
from luigi.project.captions import pages_from_words
from luigi.project.ops import OpError, spread_words
from luigi.project.service import Conflict, Service

SHA = "cd" * 32


def video(name, frames=300, rate="30/1"):
    return {"kind": "video", "name": name, "sha256": SHA, "bytes": 1, "original": f"/footage/{name}", "rate": rate, "frames": frames,
            "size": [1080, 1920], "rights": {"licence": "asset:client-footage"}}


@pytest.fixture
def svc(tmp_path):
    return Service(Store(tmp_path / "ws"))


def setup(svc):
    """hook (0-60), claim (60-120) on V1, a cutaway on V2, two captions, a title, an sfx."""
    o = svc.create("demo", "Demo")
    a, b, c = new_id("ast"), new_id("ast"), new_id("ast")
    h, k, cut = new_id("itm"), new_id("itm"), new_id("itm")
    c1, c2 = new_id("cap"), new_id("cap")
    ops = [{"op": "asset.add", "id": a, "asset": video("IMG_7523.mov")}, {"op": "asset.add", "id": b, "asset": video("IMG_7531.mov", 600, "25/1")},
           {"op": "asset.add", "id": c, "asset": video("bottle.mov")},
           {"op": "item.insert", "id": h, "track": "V1", "asset": a, "src": {"in": 3, "out": 63}, "at": 0, "label": "hook"},
           {"op": "item.insert", "id": k, "track": "V1", "asset": a, "src": {"in": 100, "out": 160}, "at": 60, "label": "claim"},
           {"op": "item.insert", "id": cut, "track": "V2", "asset": c, "src": {"in": 10, "out": 40}, "at": 70, "label": "bottle"},
           {"op": "caption.add", "id": c1, "tl": {"in": 5, "out": 50}, "text": "My skin felt like paper"},
           {"op": "caption.add", "id": c2, "tl": {"in": 65, "out": 110}, "text": "Now it feels soft"},
           {"op": "title.add", "tl": {"in": 90, "out": 120}, "text": "Shop now", "role": "cta"},
           {"op": "sfx.add", "at_sample": 60 * 1600, "kind": "hit"}]
    r = svc.apply("demo", o.revision, ops, actor={"kind": "cli", "name": "test"}, reason="setup")
    return r, dict(a=a, b=b, c=c, hook=h, claim=k, cut=cut, c1=c1, c2=c2)


def test_batch_is_one_revision_with_a_readable_diff(svc):
    r, ids = setup(svc)
    assert r["revision"] == 2 and len(svc.history("demo")) == 1
    o = svc.open("demo")
    assert o.doc["sequence"]["duration"] == 120 and o.sha256 == r["sha256"] == doc_sha(o.doc)
    assert any("Added Shot 'hook'" in x for x in r["diff"]) and any("Added caption" in x for x in r["diff"])
    rs = svc.apply("demo", 2, [{"op": "item.replace_source", "id": ids["hook"], "asset": ids["b"], "src_in": 25}], reason="cleaner take")
    line = rs["diff"][0]
    assert line == f"Shot 'hook' ({ids['hook']}): IMG_7523.mov 0:00.03 to 0:02.03 -> IMG_7531.mov 0:01.00 to 0:03.00", line
    it = svc.open("demo").doc["items"][ids["hook"]]
    assert it["src"] == {"in": 25, "out": 75} and it["tl"] == {"in": 0, "out": 60}  # 50 frames at 25 fps = 60 at 30 fps
    assert it["audio"]["from"] == "self"


def test_every_operation_inverts_exactly(svc):
    _, ids = setup(svc)
    cases = [
        {"op": "item.replace_source", "id": ids["claim"], "asset": ids["c"], "src_in": 0},
        {"op": "item.trim", "id": ids["claim"], "src": {"in": 100, "out": 175}, "ripple": True},
        {"op": "item.trim", "id": ids["hook"], "tl": {"in": 0, "out": 45}, "ripple": True},
        {"op": "item.move", "id": ids["cut"], "at": 80},
        {"op": "item.set", "id": ids["hook"], "label": "opening", "hold": True},
        {"op": "item.remove", "id": ids["hook"], "ripple": True},
        {"op": "item.insert", "track": "V1", "asset": ids["c"], "src": {"in": 0, "out": 30}, "at": 60, "ripple": True},
        {"op": "effect.add", "item": ids["hook"], "cap": "colour", "params": {"look": "warm"}},
        {"op": "caption.set_text", "id": ids["c1"], "text": "My skin felt like dry paper"},
        {"op": "caption.retime", "id": ids["c2"], "tl": {"in": 62, "out": 100}},
        {"op": "caption.remove", "id": ids["c2"]},
        {"op": "sound.set_music", "asset": ids["c"], "gain_db": -18},
        {"op": "deliverable.set", "aspects": ["9:16", "4:5"]},
        {"op": "project.set", "name": "Renamed", "brief": {"text": "soft skin"}},
        {"op": "constraint.add", "target": {"id": ids["c1"]}, "property": "text", "instruction": "keep the quote word for word"},
    ]
    for op in cases:
        o = svc.open("demo")
        before = o.sha256
        r = svc.apply("demo", o.revision, [copy.deepcopy(op)], actor={"kind": "human"})
        assert r["sha256"] != before, op
        u = svc.undo("demo", r["batch"], r["revision"], actor={"kind": "human"})
        assert u["sha256"] == before, (op, u["diff"])


def test_ripple_moves_everything_after_the_edit(svc):
    _, ids = setup(svc)
    r = svc.apply("demo", 2, [{"op": "item.trim", "id": ids["hook"], "src": {"in": 3, "out": 48}, "ripple": True}])
    d = svc.open("demo").doc
    assert d["items"][ids["hook"]]["tl"] == {"in": 0, "out": 45}
    assert d["items"][ids["claim"]]["tl"] == {"in": 45, "out": 105} and d["items"][ids["cut"]]["tl"]["in"] == 55
    assert d["captions"][ids["c2"]]["tl"]["in"] == 50 and d["captions"][ids["c1"]]["tl"]["in"] == 5  # c1 starts before the cut
    assert d["sound"]["sfx"][0]["at_sample"] == 45 * 1600 and d["sequence"]["duration"] == 105
    assert any("timeline" in x for x in r["diff"])


def test_a_bad_batch_changes_nothing(svc):
    _, ids = setup(svc)
    with pytest.raises(OpError) as e:
        svc.apply("demo", 2, [{"op": "caption.set_text", "id": ids["c1"], "text": "fine"},
                              {"op": "item.trim", "id": ids["hook"], "tl": {"in": 0, "out": 45}}])  # leaves a V1 gap
    assert any("gap" in p for p in e.value.problems)
    assert svc.open("demo").revision == 2 and len(svc.history("demo")) == 1
    with pytest.raises(OpError, match="unknown operation"):
        svc.apply("demo", 2, [{"op": "item.explode"}])
    pv = svc.preview("demo", [{"op": "caption.set_text", "id": ids["c1"], "text": "Soft"}])
    assert pv["ok"] and pv["diff"] and svc.open("demo").revision == 2


def test_stale_write_is_rejected_with_context(svc):
    _, ids = setup(svc)
    svc.apply("demo", 2, [{"op": "caption.set_text", "id": ids["c1"], "text": "first writer"}], actor={"kind": "agent", "name": "a"})
    with pytest.raises(Conflict) as e:
        svc.apply("demo", 2, [{"op": "caption.set_text", "id": ids["c1"], "text": "second writer"}], actor={"kind": "agent", "name": "b"})
    info = e.value.info
    assert info["head"] == 3 and info["expected"] == 2 and len(info["since"]) == 1
    assert "first writer" in info["since"][0]["diff"][0] and info["current"][ids["c1"]]["text"] == "first writer"
    assert svc.open("demo").doc["captions"][ids["c1"]]["text"] == "first writer"


def test_undo_refused_when_later_changes_touch_the_same_objects(svc):
    _, ids = setup(svc)
    a = svc.apply("demo", 2, [{"op": "caption.set_text", "id": ids["c1"], "text": "one"}])
    svc.apply("demo", 3, [{"op": "caption.set_text", "id": ids["c1"], "text": "two"}])
    with pytest.raises(Conflict):
        svc.undo("demo", a["batch"], 4)
    b = svc.apply("demo", 4, [{"op": "title.add", "tl": {"in": 0, "out": 10}, "text": "Hi"}])
    u = svc.undo("demo", b["batch"], 5)  # an older batch on other objects can be undone
    assert u["revision"] == 6 and "Removed Title" in u["diff"][0]
    with pytest.raises(OpError, match="already undone"):
        svc.undo("demo", b["batch"], 6)
    assert [h["undo_of"] for h in svc.history("demo")][-1] == b["batch"]


def test_protected_constraints(svc):
    _, ids = setup(svc)
    svc.apply("demo", 2, [{"op": "constraint.add", "id": "con_0000000000000000", "target": {"id": ids["c1"]}, "property": "text",
                           "instruction": "keep the quote word for word"}], actor={"kind": "human", "name": "ravindra"})
    with pytest.raises(OpError, match="keep the quote word for word"):
        svc.apply("demo", 3, [{"op": "caption.set_text", "id": ids["c1"], "text": "changed"}], actor={"kind": "agent"})
    svc.apply("demo", 3, [{"op": "caption.retime", "id": ids["c1"], "tl": {"in": 6, "out": 52}}], actor={"kind": "agent"})  # timing is free
    with pytest.raises(OpError, match="only a person"):
        svc.apply("demo", 4, [{"op": "constraint.remove", "id": "con_0000000000000000"}], actor={"kind": "agent"})
    svc.apply("demo", 4, [{"op": "constraint.add", "target": {"track": "V1"}, "property": "source"}], actor={"kind": "human"})
    with pytest.raises(OpError, match="protects"):
        svc.apply("demo", 5, [{"op": "item.replace_source", "id": ids["hook"], "asset": ids["c"], "src_in": 0}], actor={"kind": "agent"})
    svc.apply("demo", 5, [{"op": "constraint.remove", "id": "con_0000000000000000"}], actor={"kind": "human"})
    assert len(svc.open("demo").doc["constraints"]) == 1


def test_caption_words_are_respread_on_edit():
    w = spread_words("My skin felt soft", {"in": 10, "out": 40})
    assert [x["w"] for x in w] == ["My", "skin", "felt", "soft"] and w[0]["in"] == 10 and w[-1]["out"] == 40
    assert all(a["out"] == b["in"] and a["out"] > a["in"] for a, b in zip(w, w[1:]))
    with pytest.raises(OpError):
        spread_words("one two three", {"in": 0, "out": 2})


def test_pages_from_words_follow_the_type_capability(svc):
    _, ids = setup(svc)
    d = svc.open("demo").doc
    words = [{"word": w, "start": a, "end": b} for w, a, b in
             [("my", 0.2, 0.4), ("skin", 0.4, 0.7), ("felt", 0.7, 0.9), ("like", 0.9, 1.0), ("paper", 1.0, 1.5), ("now", 2.1, 2.3), ("soft", 2.3, 2.8)]]
    caps = pages_from_words(d, words, evidence="evd_test")
    assert len(caps) >= 2 and all(c["words"] for c in caps.values())
    texts = [c["text"] for c in sorted(caps.values(), key=lambda c: c["tl"]["in"])]
    assert texts[0].startswith("My") and texts[-1].endswith("soft")
    assert all(c["tl"]["out"] <= 61 or c["tl"]["in"] >= 60 for c in caps.values())  # the cut at 2.0 s is a hard break
    r = svc.apply("demo", 2, [{"op": "captions.replace", "captions": caps}])
    assert set(svc.open("demo").doc["captions"]) == set(caps) and r["diff"]


def _writer(root, n, tag):
    s = Service(Store(root))
    done = 0
    while done < n:
        o = s.open("demo")
        cid = next(iter(sorted(o.doc["captions"])))
        try:
            s.apply("demo", o.revision, [{"op": "caption.set_text", "id": cid, "text": f"{tag} {done}"}], actor={"kind": "agent", "name": tag})
            done += 1
        except Conflict:
            continue
    return done


def test_two_processes_never_lose_a_write(svc, tmp_path):
    setup(svc)
    with cf.ProcessPoolExecutor(2) as ex:
        res = list(ex.map(_writer, [tmp_path / "ws"] * 2, [8, 8], ["a", "b"]))
    assert res == [8, 8]
    h = svc.history("demo")
    assert len(h) == 17 and [x["new_rev"] for x in h] == list(range(2, 19))
    assert {x["actor"]["name"] for x in h[1:]} == {"a", "b"}


def test_cli_edits_with_expected_revisions(tmp_path, capsys):
    import json

    from luigi.cli import main
    from luigi.media import ffmpeg

    ws = str(tmp_path / "ws")
    clip = tmp_path / "take2.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=108x192:rate=25:duration=4", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(clip)])
    assert main(["-w", ws, "project", "create", "demo"]) == 0
    a, h = new_id("ast"), new_id("itm")
    ops = [{"op": "asset.add", "id": a, "asset": video("first.mov")}, {"op": "item.insert", "id": h, "track": "V1", "asset": a, "src": {"in": 0, "out": 60}, "at": 0, "label": "hook"},
           {"op": "caption.add", "tl": {"in": 0, "out": 30}, "text": "Hello there"}]
    (tmp_path / "ops.json").write_text(json.dumps(ops))
    capsys.readouterr()
    assert main(["-w", ws, "project", "edit", "demo", "--expect", "1", "--ops", str(tmp_path / "ops.json"), "--reason", "first cut"]) == 0
    assert json.loads(capsys.readouterr().out)["revision"] == 2
    assert main(["-w", ws, "project", "edit", "demo", "--expect", "1", "--op", '{"op": "project.set", "name": "x"}']) == 3  # stale
    capsys.readouterr()
    assert main(["-w", ws, "project", "replace-shot", "demo", h, "--asset", str(clip), "--in", "1.0", "--expect", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["revision"] == 3 and "take2.mp4 0:01.00 to 0:03.00" in out["diff"][-1]
    assert main(["-w", ws, "project", "open", "demo"]) == 0
    text = capsys.readouterr().out
    assert "take2.mp4 [25, 75)" in text and "caption: Hello there" in text
    assert main(["-w", ws, "project", "edit", "demo", "--expect", "3", "--op", json.dumps({"op": "item.trim", "id": h, "tl": {"in": 5, "out": 9}})]) == 2
    assert main(["-w", ws, "project", "history", "demo"]) == 0
    assert "replace shot" in capsys.readouterr().out

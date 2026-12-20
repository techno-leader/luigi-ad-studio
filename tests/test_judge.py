import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from luigi import cli, keys
from luigi.judge import frame_lint, market, report, rules, spec_lint, taste
from luigi.judge.vision import VisionJudge
from luigi.media import ffmpeg
from luigi.spec import Film


def film(type_items, **extra) -> Film:
    data = {"id": "t", "shots": [{"src": "color:ink", "dur": 6}], "type": type_items, **extra}
    return Film(path=Path("t.json"), data=data, id="t")


def rule_ids(findings) -> list[str]:
    return sorted(f.rule for f in findings)


# ------------------------------------------------------------------ rules
def test_every_rule_has_a_layer_and_a_test():
    assert len({r.id for r in rules.RULES}) == len(rules.RULES)
    for r in rules.RULES:
        assert r.layer and r.test and r.title
    assert all("vision" in r.layer for r in rules.VISION_FRAME_RULES)


# ------------------------------------------------------------------ spec layer
@pytest.mark.usefixtures("rules_off")  # the older Title Case house rule
def test_spec_lint_flags_the_house_rules():
    f = film([
        {"kind": "hook", "text": "One two three four five six seven eight nine ten words", "at": 0, "until": 1.5, "y": 700},
        {"kind": "caption", "text": "stir into warm water", "at": 2, "until": 3, "y": 200, "size": 32},
        {"kind": "line", "text": "Good — bad", "at": 3, "until": 4, "rotate": 4},
    ])
    ids = rule_ids(spec_lint.lint_film(f))
    assert ids == ["ED1", "TY10", "TY4", "TY5", "TY7", "TY7", "TY8", "TY9"]


def test_spec_lint_passes_a_clean_film():
    f = film([{"kind": "hook", "text": "Arms Gone Crepey?", "at": 0, "until": 3, "y": 700, "size": 96},
              {"kind": "caption", "text": "Stir Into Water", "at": 3, "until": 4, "y": 900}])
    assert spec_lint.lint_film(f) == []


def test_spec_lint_market_language():
    f = film([{"kind": "hook", "text": "Shop Now", "at": 0, "until": 3}, {"kind": "cta", "text": "קנו עכשיו", "at": 3, "until": 4}])
    assert rule_ids(spec_lint.lint_film(f, market="IL")) == ["TY13"]
    assert spec_lint.lint_film(f, market="US") == []


def test_title_case():
    assert spec_lint.is_title_case("Certificate In Every Box")
    assert spec_lint.is_title_case("80% Fulvic Acid")
    assert not spec_lint.is_title_case("Certificate in every box")


# ------------------------------------------------------------------ frame layer
def _photo(h=1920, w=1080, seed=1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.random((h, w, 3)) * 255).astype(np.uint8)


def test_letterbox_flagged_but_white_page_and_full_bleed_are_not(tmp_path):
    a = _photo()
    a[:400] = (26, 20, 16)
    a[-400:] = (26, 20, 16)
    Image.fromarray(a).save(tmp_path / "box.png")
    b = _photo()
    b[-500:] = 255
    Image.fromarray(b).save(tmp_path / "page.png")
    Image.fromarray(_photo()).save(tmp_path / "full.png")
    c = _photo()
    c[:400] = (200, 200, 200)
    Image.fromarray(c).save(tmp_path / "sky.png")
    d = _photo()
    d[-400:] = (40, 20, 60)
    Image.fromarray(d).save(tmp_path / "dark.png")
    assert rule_ids(frame_lint.lint_image(tmp_path / "box.png")) == ["ED4", "ED4"]
    assert rule_ids(frame_lint.lint_image(tmp_path / "dark.png")) == ["ED4"]
    assert frame_lint.lint_image(tmp_path / "page.png") == []
    assert frame_lint.lint_image(tmp_path / "sky.png") == []
    assert frame_lint.lint_image(tmp_path / "full.png") == []


def _clip(path: Path, vf: str | None = None, af: str | None = None, seconds: int = 5) -> Path:
    args = ["-y", "-loglevel", "error", "-f", "lavfi", "-i", f"testsrc2=size=180x320:rate=30:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={seconds}"]
    if vf:
        args += ["-vf", vf]
    if af:
        args += ["-af", af]
    ffmpeg.run(args + ["-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)])
    return path


def test_video_checks_find_freeze_and_dead_air(tmp_path):
    clean = _clip(tmp_path / "clean.mp4")
    frozen = _clip(tmp_path / "frozen.mp4", vf="loop=loop=60:size=1:start=30,setpts=N/30/TB", seconds=6)
    quiet = _clip(tmp_path / "quiet.mp4", af="volume=enable='between(t,2,3.2)':volume=0")
    assert frame_lint.lint_video(clean) == []
    assert "ED2" in rule_ids(frame_lint.lint_video(frozen))
    assert rule_ids(frame_lint.lint_video(quiet)) == ["ED3"]


# ------------------------------------------------------------------ vision layer
class FakeMessages:
    def __init__(self, payload, stop="end_turn"):
        self.payload, self.stop, self.calls = payload, stop, []

    def create(self, **kw):
        self.calls.append(kw)
        return SimpleNamespace(model=kw["model"], stop_reason=self.stop,
                               usage=SimpleNamespace(input_tokens=5000, output_tokens=1000),
                               content=[SimpleNamespace(type="text", text=json.dumps(self.payload))])


def test_vision_judge_parses_caches_and_counts_spend(tmp_path):
    Image.fromarray(_photo(400, 225)).save(tmp_path / "frame.png")
    Image.fromarray(_photo(300, 300, 2)).save(tmp_path / "ref.png")
    msgs = FakeMessages({"product_visible": True, "findings": [{"rule": "PF1", "evidence": "tall lotion pump"}]})
    judge = VisionJudge(tmp_path / "cache", provider="claude", client=SimpleNamespace(messages=msgs))
    f1 = judge.check(tmp_path / "frame.png", refs=[tmp_path / "ref.png"], product="amber bottle")
    f2 = judge.check(tmp_path / "frame.png", refs=[tmp_path / "ref.png"], product="amber bottle")
    assert rule_ids(f1) == rule_ids(f2) == ["PF1"]
    assert len(msgs.calls) == 1 and judge.calls == 1
    assert judge.spent == pytest.approx(5000 * 4e-6 + 1000 * 2e-5)
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5"
    assert kw["extra_body"] == {"fallbacks": "default"}
    enum = kw["output_config"]["format"]["schema"]["properties"]["findings"]["items"]["properties"]["rule"]["enum"]
    assert "PF1" in enum and "ED3" not in enum
    images = [b for b in kw["messages"][0]["content"] if b["type"] == "image"]
    assert len(images) == 2
    assert (tmp_path / "cache" / "spend.jsonl").is_file()


def test_vision_judge_treats_refusal_as_no_findings(tmp_path):
    Image.fromarray(_photo(400, 225)).save(tmp_path / "frame.png")
    msgs = FakeMessages({"product_visible": False, "findings": []}, stop="refusal")
    judge = VisionJudge(tmp_path / "cache", provider="claude", client=SimpleNamespace(messages=msgs))
    assert judge.check(tmp_path / "frame.png") == []


class FakeXai:
    def __init__(self, payload, refusal=None):
        self.payload, self.refusal, self.calls = payload, refusal, []

    def url(self, path):
        return "https://api.x.ai/" + path.lstrip("/")

    def post(self, url, body):
        self.calls.append((url, body))
        msg = {"role": "assistant", "content": json.dumps(self.payload), "refusal": self.refusal}
        return {"choices": [{"message": msg, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5000, "completion_tokens": 300, "total_tokens": 9000}}


def test_grok_judge_sends_images_and_schema_and_counts_reasoning(tmp_path):
    Image.fromarray(_photo(400, 225)).save(tmp_path / "frame.png")
    Image.fromarray(_photo(300, 300, 2)).save(tmp_path / "ref.png")
    xai = FakeXai({"product_visible": True, "findings": [{"rule": "TY1", "evidence": "caption over her face"}]})
    judge = VisionJudge(tmp_path / "cache", client=xai)
    assert judge.provider == "grok" and judge.model == "grok-4.7"
    assert rule_ids(judge.check(tmp_path / "frame.png", refs=[tmp_path / "ref.png"])) == ["TY1"]
    assert rule_ids(judge.check(tmp_path / "frame.png", refs=[tmp_path / "ref.png"])) == ["TY1"]
    assert len(xai.calls) == 1
    url, body = xai.calls[0]
    assert url == "https://api.x.ai/v1/chat/completions"
    assert body["response_format"]["json_schema"]["strict"] is True
    parts = body["messages"][1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 2
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert judge.spent == pytest.approx(5000 * 2e-6 + 4000 * 6e-6)


def test_grok_refusal_and_cache_keys_differ_by_provider(tmp_path):
    Image.fromarray(_photo(400, 225)).save(tmp_path / "frame.png")
    xai = FakeXai({"product_visible": False, "findings": [{"rule": "TY1", "evidence": "x"}]}, refusal="declined")
    assert VisionJudge(tmp_path / "cache", client=xai).check(tmp_path / "frame.png") == []
    msgs = FakeMessages({"product_visible": True, "findings": [{"rule": "TY3", "evidence": "light text"}]})
    claude = VisionJudge(tmp_path / "cache", provider="claude", client=SimpleNamespace(messages=msgs))
    assert rule_ids(claude.check(tmp_path / "frame.png")) == ["TY3"]
    with pytest.raises(ValueError):
        VisionJudge(tmp_path / "cache", provider="nope")


class FakeOllama:
    def __init__(self, payload):
        self.payload, self.calls = payload, []

    def post(self, path, body):
        self.calls.append((path, body))
        return {"message": {"role": "assistant", "content": json.dumps(self.payload)}, "done_reason": "stop",
                "prompt_eval_count": 3000, "eval_count": 120}


def test_local_judge_uses_ollama_with_ordered_images_and_no_key(tmp_path):
    Image.fromarray(_photo(400, 225)).save(tmp_path / "frame.png")
    Image.fromarray(_photo(300, 300, 2)).save(tmp_path / "ref1.png")
    Image.fromarray(_photo(300, 300, 3)).save(tmp_path / "ref2.png")
    ol = FakeOllama({"product_visible": True, "findings": [{"rule": "PF1", "evidence": "tall lotion pump"}]})
    judge = VisionJudge(tmp_path / "cache", provider="local", client=ol)
    assert judge.model == "qwen3-vl:8b" and judge.key_name is None
    found = judge.check(tmp_path / "frame.png", refs=[tmp_path / "ref1.png", tmp_path / "ref2.png"], product="amber")
    assert rule_ids(found) == ["PF1"]
    path, body = ol.calls[0]
    assert path == "/api/chat" and body["stream"] is False and body["think"] is False
    user = body["messages"][1]
    assert len(user["images"]) == 3
    assert user["content"].startswith("Images 1 to 2 are reference photos") and "Image 3 is the frame" in user["content"]
    assert body["format"]["properties"]["findings"]["items"]["properties"]["rule"]["enum"][0] == "PF1"
    assert judge.spent == 0.0 and judge.calls == 1


def test_cli_eval_local_needs_no_key(tmp_path, monkeypatch, capsys):
    ev = tmp_path / "evals" / "taste"
    ev.mkdir(parents=True)
    (ev / "cases.jsonl").write_text("", encoding="utf-8")
    (ev / "notes_labeled.jsonl").write_text(json.dumps({"label": "PF1"}), encoding="utf-8")
    (ev / "products.json").write_text("{}", encoding="utf-8")
    code = cli.main(["-w", str(tmp_path / "ws"), "eval", "taste", "--vision", "--judge", "local",
                     "--evals", str(tmp_path / "evals"), "--out", str(tmp_path / "out")])
    assert code == 0
    assert (tmp_path / "out" / "REPORT.md").is_file()
    assert "API_KEY" not in capsys.readouterr().err


# ------------------------------------------------------------------ market
def test_metrics():
    assert market.auc([0.9, 0.8, 0.1, 0.2], [1, 1, 0, 0]) == 1.0
    assert market.auc([0.1, 0.2, 0.9, 0.8], [1, 1, 0, 0]) == 0.0
    assert market.recall_at([5, 4, 3, 2, 1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0, 0, 1], 0.1) == 0.5


def _assets(path: Path, n: int = 400) -> Path:
    rng = np.random.default_rng(3)
    cols = ["media_key", "kind", "first_day", "last_day", "active_days", "peak_day_spend", "peak_date", "life_spend",
            "life_revenue", "life_purchases", "d3_spend", "d3_revenue", "d3_purchases", "d3_impressions",
            "d3_outbound_clicks", "d3_video_p25", "d3_video_p75", "d7_spend", "d7_revenue", "d7_impressions",
            "d7_outbound_clicks", "max_ads_one_day"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i in range(n):
            win = i % 20 == 0
            d3 = float(rng.uniform(800, 1500) if win else rng.uniform(20, 300))
            day = f"2025-{(i % 12) + 1:02d}-15" if i < n * 0.6 else f"2026-{(i % 8) + 1:02d}-15"
            w.writerow([f"brand video{i}", "video", day, "2026-10-01", 30, 4000 if win else 300, day, 9000 if win else 900,
                        15000 if win else 1200, 10, d3, d3 * 1.8, 3, 20000, 400, 0, 0, d3 * 2, d3 * 3, 40000, 800, 3])
    return path


def test_early_arm_finds_a_planted_signal(tmp_path):
    rows = market.load_assets(_assets(tmp_path / "assets.csv"))
    res = market.early_arm(rows)
    assert res["peak_3k"]["test"]["auc"] > 0.95
    assert res["peak_3k"]["test"]["positives"] > 0


def test_prelaunch_similarity():
    fam = {"Testimonial": "social-proof", "Review": "social-proof"}
    a = {"visual_format": "Testimonial", "hook_tactic": "Question", "enhancer_ids": ["stars"]}
    b = {"visual_format": "Review", "hook_tactic": "Question", "enhancer_ids": ["stars"]}
    assert market.similarity(a, a, fam) == 100.0
    assert 50 < market.similarity(a, b, fam) < 100


# ------------------------------------------------------------------ taste runner and report
def test_coverage_and_score():
    notes = [{"label": "PF1"}, {"label": "PF1,TY3"}, {"label": "decision:hook"}, {"label": "process"}]
    c = taste.coverage(notes)
    assert c["categories"] == {"defect": 2, "decision": 1, "process": 1}
    assert c["checkable_share"] == round(2 / 3, 3)
    results = [
        {"id": "a", "kind": "image", "real": True, "layer": "vision", "ran": True, "verdict": "reject", "expect": ["PF1"],
         "flagged": ["PF1"], "findings": []},
        {"id": "b", "kind": "image", "real": True, "layer": "vision", "ran": True, "verdict": "reject", "expect": ["TY3"],
         "flagged": [], "findings": []},
        {"id": "c", "kind": "image", "real": True, "layer": "vision", "ran": True, "verdict": "approve", "expect": [],
         "flagged": ["TY5"], "findings": [{"layer": "vision"}]},
    ]
    s = taste.score(results)["vision"]
    assert (s["caught"], s["reject_cases"], s["false_alarms"]) == (1, 2, 1)
    assert s["missed"][0]["id"] == "b"


def test_taste_run_and_report_on_a_tiny_fixture(tmp_path):
    ev = tmp_path / "evals"
    (ev / "taste" / "m").mkdir(parents=True)
    a = _photo(480, 270)
    a[:80] = (10, 10, 10)
    a[-80:] = (10, 10, 10)
    Image.fromarray(a).save(ev / "taste" / "m" / "box.png")
    Image.fromarray(_photo(480, 270)).save(ev / "taste" / "m" / "ok.png")
    cases = [{"id": "box", "kind": "image", "path": "evals/taste/m/box.png", "verdict": "reject", "expect": ["ED4"],
              "real": False}, {"id": "ok", "kind": "image", "path": "evals/taste/m/ok.png", "verdict": "approve",
                               "expect": [], "real": False}]
    (ev / "taste" / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases), encoding="utf-8")
    (ev / "taste" / "notes_labeled.jsonl").write_text(json.dumps({"label": "ED4"}), encoding="utf-8")
    (ev / "taste" / "products.json").write_text("{}", encoding="utf-8")
    r = taste.run(ev, root=tmp_path, log=lambda *_: None)
    assert r["scores"]["frame"]["case_recall"] == 1.0 and r["scores"]["frame"]["false_alarms"] == 0
    md = report.write(tmp_path / "out", taste=r).read_text(encoding="utf-8")
    assert "Rejected files caught | 1 of 1" in md


def test_vision_billing_error_stops_cleanly_and_is_reported(tmp_path):
    from luigi.net import HttpError
    ev = tmp_path / "evals"
    (ev / "taste" / "m").mkdir(parents=True)
    cases = []
    for i in range(4):
        Image.fromarray(_photo(480, 270, i)).save(ev / "taste" / "m" / f"{i}.png")
        cases.append({"id": f"c{i}", "kind": "image", "path": f"evals/taste/m/{i}.png", "verdict": "reject",
                      "expect": ["PF1"], "real": True})
    (ev / "taste" / "cases.jsonl").write_text("\n".join(json.dumps(c) for c in cases), encoding="utf-8")
    (ev / "taste" / "notes_labeled.jsonl").write_text(json.dumps({"label": "PF1"}), encoding="utf-8")
    (ev / "taste" / "products.json").write_text("{}", encoding="utf-8")

    class Broke:
        provider, model, effort, calls, spent, client = "grok", "grok-4.7", "high", 0, 0.0, object()

        def check(self, *a, **k):
            self.calls += 1
            raise HttpError(403, "team has used all available credits")
    judge = Broke()
    r = taste.run(ev, root=tmp_path, vision=True, judge=judge, workers=1, log=lambda *_: None)
    assert judge.calls == 1
    assert r["vision"]["not_judged"] == 4 and "credits" in r["vision"]["first_error"]
    assert r["scores"]["vision"]["reject_cases"] == 0
    assert "did not judge 4 of 4 images" in report.write(tmp_path / "out", taste=r).read_text(encoding="utf-8")


# ------------------------------------------------------------------ CLI
@pytest.mark.usefixtures("rules_off")  # the older Title Case house rule
def test_cli_lint_spec_only(ws, capsys):
    p = ws.project("demo")
    data = json.loads((p.films_dir / "paper_skin.json").read_text(encoding="utf-8"))
    data["type"] = (data.get("type") or []) + [{"kind": "caption", "text": "four words in lower", "at": 1, "until": 2}]
    (p.films_dir / "paper_skin.json").write_text(json.dumps(data), encoding="utf-8")
    code = cli.main(["-w", str(ws.root), "lint", "demo", "paper_skin"])
    out = json.loads(capsys.readouterr().out)
    assert code == 1
    assert {"TY7", "TY8"} <= {f["rule"] for f in out}


def test_cli_eval_vision_needs_a_key(tmp_path, capsys):
    keys.clear_cache()
    ev = tmp_path / "evals" / "taste"
    ev.mkdir(parents=True)
    (ev / "cases.jsonl").write_text("", encoding="utf-8")
    base = ["-w", str(tmp_path / "ws"), "eval", "taste", "--vision", "--evals", str(tmp_path / "evals")]
    assert cli.main(base) == 1
    assert "XAI_API_KEY" in capsys.readouterr().err
    assert cli.main(base + ["--judge", "claude"]) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err

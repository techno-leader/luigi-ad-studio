"""A small creator job for the B6 tests: one talking-head take with five spoken lines (a words file decides what was
"said"), a retake of the first line, a silent product clip and an approval helper. Renders are recorded, not run: the
"master" is the take trimmed to the cut's length, so the critic measures a real file."""
import json
from pathlib import Path

from b1_fixtures import clip

from luigi.agent import Api, Scope, approvals
from luigi.agent.cli import ROUTINE_JOBS, ROUTINE_OPS
from luigi.media import ffmpeg
from luigi.safety import media_arg

LINES = [  # (start, text): each word takes 0.25 s; lines are separated by pauses
    (0.4, "Okay my skin felt so dry before"),
    (3.0, "I tried everything and nothing worked"),
    (5.8, "After two weeks it feels so soft"),
    (8.6, "This lotion sinks in fast and smells great"),
    (11.4, "Grab yours with the link below"),
]
BRIEF = {"text": "Creator ad for Clarava body lotion, 9:16, 8 to 14 seconds, honest and warm.", "audience": "women 45+ with dry skin", "offer": "Clarava body lotion", "cta": "Shop now"}


def words_for(lines, step=0.25, say=0.2):
    out = []
    for start, text in lines:
        for i, w in enumerate(text.split()):
            out.append({"word": w, "start": round(start + i * step, 3), "end": round(start + i * step + say, 3)})
    return out


def footage(tmp: Path, lines=LINES, seconds=14.0) -> Path:
    d = tmp / "footage"
    d.mkdir(exist_ok=True)
    bursts = tuple((s, s + 0.25 * len(t.split())) for s, t in lines)
    take = clip(d / "take1.mp4", seconds, (150, 110, 90), bursts=bursts)
    take.with_suffix(".words.json").write_text(json.dumps(words_for(lines)))
    clip(d / "bottle.mp4", 4.0, (60, 60, 140), bursts=())
    (d / "bottle.words.json").write_text("[]")
    return d


def grant(store, out, **kw):
    assert out["ok"] is False and out["error"]["code"] == "approval_required", out
    return approvals.grant(store, out["error"]["details"]["request"], "human:tester", "test", extra_ops=[*ROUTINE_OPS, "constraint.add"], extra_jobs=ROUTINE_JOBS, **kw)


def api_for(store, tmp, client="test-agent", kind="agent"):
    return Api(store, Scope(projects={"job"}, media_roots=[tmp / "footage"]), client=client, actor_kind=kind, start_worker=lambda s: None)


def finish_render(store, jid: str, tmp: Path, source: Path | None = None, checks=()) -> Path:
    """Mark a submitted render as finished, with a real file as long as the revision it rendered."""
    from luigi.jobs import Jobs
    from luigi.project.schema import rate_of

    jobs = Jobs(store)
    j = jobs.job(jid)
    doc = store.revision(j["project"], j["input_rev"])["doc"]
    secs = float(rate_of(doc).seconds(doc["sequence"]["duration"]))
    d = tmp / f"render_{jid}"
    d.mkdir(parents=True, exist_ok=True)
    master = d / "job_9x16_h264.mp4"
    ffmpeg.run(["-y", "-loglevel", "error", "-i", media_arg(source or tmp / "footage" / "take1.mp4"), "-t", f"{secs:.3f}", "-c:v", "libx264", "-preset", "ultrafast",
                "-c:a", "aac", media_arg(master)])
    out = {"render_dir": str(d), "masters": {"master_9x16_h264": str(master)}, "revision": j["input_rev"], "sha256": j["input_sha"]}
    with store.tx() as db:
        db.execute("UPDATE jobs SET state='completed', outputs=?, ready=1 WHERE id=?", (json.dumps(out), jid))
        db.execute("UPDATE job_stages SET status='done' WHERE job=?", (jid,))
    for req, status in checks:
        jobs.add_check(jid, j["input_rev"], req, "deliverable", status, "required", {})
    return master

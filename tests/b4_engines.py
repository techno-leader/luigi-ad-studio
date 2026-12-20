"""Stand-ins for the B4 tests: transcript and shots capabilities that need no ML environment, and an ingest engine that
uses them (registered only while FakeIngest analyses; loaded by worker processes through LUIGI_JOB_ENGINES=ingest=b4_engines:FakeIngest).

The fake transcript reads `<clip>.words.json` next to the clip when it exists (so a test decides what was "said"),
otherwise one word per half second."""
import json
from pathlib import Path

from luigi.edit import backends as B
from luigi.edit.contract import Capability, Output
from luigi.edit.registry import register, unregister
from luigi.jobs.ingest import IngestEngine
from luigi.media import ffmpeg


class FakeTranscript(Capability):
    name = "b4_transcript"
    version = "1"
    summary = "test stand-in for transcript"
    defaults = {}
    backends = (B.LOCAL,)

    def execute(self, inputs, params, backend, work):
        src = Path(inputs["src"])
        side = src.with_suffix(".words.json")
        if side.is_file():
            words = json.loads(side.read_text())
        else:
            dur = float(ffmpeg.probe(src).get("duration") or 1.0)
            words = [{"word": f"w{i}", "start": i * 0.5, "end": i * 0.5 + 0.4} for i in range(int(dur / 0.5))]
        out = work / "transcript.json"
        out.write_text(json.dumps({"language": "en", "speech": True, "words": words}))
        return Output(files={"transcript": out}, metrics={"words": len(words)})


class FakeShots(Capability):
    name = "b4_shots"
    version = "1"
    summary = "test stand-in for shots"
    defaults = {}
    backends = (B.LOCAL,)

    def execute(self, inputs, params, backend, work):
        dur = float(ffmpeg.probe(Path(inputs["src"])).get("duration") or 1.0)
        out = work / "shots.json"
        out.write_text(json.dumps({"shots": [{"start_s": 0.0, "end_s": round(dur / 2, 3)}, {"start_s": round(dur / 2, 3), "end_s": round(dur, 3)}]}))
        return Output(files={"shots": out}, metrics={"shots": 2})


class FakeIngest(IngestEngine):
    """Registers the stand-ins only while it analyses (the reference tests list every registered capability)."""
    caps = {"transcript": "b4_transcript", "shots": "b4_shots"}

    def _analyse(self, ctx):
        register(FakeTranscript)
        register(FakeShots)
        try:
            return super()._analyse(ctx)
        finally:
            unregister("b4_transcript")
            unregister("b4_shots")

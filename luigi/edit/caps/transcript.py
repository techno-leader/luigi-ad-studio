"""transcript: what is said and exactly when, word by word, for cutting on words, captions and pacing.

Whisper large-v3-turbo (MIT) transcribes and finds the language; for English a wav2vec2 CTC model (Apache-2.0) aligns
each word to the waveform, the WhisperX method. Other languages keep Whisper's own word times (aligned: false).
Diarisation is left out: the clean models (pyannote 3.1 MIT, community-1 CC-BY-4.0) are gated on Hugging Face and need
Ravindra to accept their terms first; UGC ads are almost always one speaker.

Output transcript.json: {language, speech, aligned, text, words: [{word, start, end, score, aligned}], segments}.
Metrics: words, words per minute, speech share, alignment share, timings and the GPU memory peak.
"""
from __future__ import annotations

import json

from ...resources.packs import pins as active_pins
from .. import backends as B
from ..contract import Capability, CapabilityError, Output
from ..registry import register
from ..workers import call, ingested, rel

ASR = {"turbo": "openai/whisper-large-v3-turbo"}
ALIGN = "facebook/wav2vec2-base-960h"
REVISIONS = {"openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
             "facebook/wav2vec2-base-960h": "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"}


@register
class Transcript(Capability):
    name = "transcript"
    version = "1"
    summary = "Word-level transcript: Whisper large-v3-turbo + wav2vec2 forced alignment (English); no diarisation"
    defaults = {"model": "turbo", "language": "", "align": True, "vad_floor_db": -45.0, "ingest": {}}
    backends = B.ML_LOCAL

    def check(self, p):
        if p["model"] not in ASR:
            raise CapabilityError(f"transcript: model must be one of {', '.join(ASR)}")
        if p["language"] and (not isinstance(p["language"], str) or not 2 <= len(p["language"]) <= 3):
            raise CapabilityError("transcript: language is a 2 or 3 letter code, or empty to detect it")

    def models(self, backend, params):
        return [ASR[params["model"]]] + ([ALIGN] if params["align"] else [])

    def execute(self, inputs, params, backend, work):
        ing = ingested(inputs["src"], work, params["ingest"])
        out = work / "transcript.json"
        if "audio16k" not in ing.files:
            doc = {"language": "", "speech": False, "aligned": False, "text": "", "words": [], "segments": []}
            out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
            return Output(files={"transcript": out}, metrics={"words": 0, "speech": False, "has_audio": False},
                          qc={"ok": True, "notes": ["no audio track"]})
        revs = active_pins(REVISIONS)
        pins = {m: revs[m] for m in self.models(backend, params)}
        job = {"audio": rel(ing.files["audio16k"], work), "device": backend.device, "asr": ASR[params["model"]], "align": ALIGN,
               "revisions": revs, "language": params["language"], "align_languages": ["en"] if params["align"] else [],
               "vad_floor_db": float(params["vad_floor_db"]), "out": "transcript.json"}
        st = call("transcript", "transcript_whisper.py", job, work, pins)
        doc = json.loads(out.read_text(encoding="utf-8"))
        words = doc["words"]
        dur = max(st.get("audio_s", 0.0), 1e-6)
        aligned = sum(1 for w in words if w.get("aligned"))
        m = {"words": len(words), "language": doc["language"], "speech": doc["speech"], "voice_active": st.get("voice_active"),
             "wpm": round(len(words) / dur * 60, 1), "aligned_share": round(aligned / len(words), 3) if words else 0.0,
             "low_score_words": sum(1 for w in words if w.get("score") is not None and w["score"] < 0.3),
             **{k: st[k] for k in ("device", "total_s", "asr_s", "align_s", "load_asr_s", "peak_gpu_mb") if k in st}}
        notes = []
        if not doc["speech"]:
            notes.append("no speech found (silence guard)")
        elif not words:
            notes.append("speech-level audio but no words: music or noise?")
        if words and params["align"] and doc["language"] == "en" and m["aligned_share"] < 0.8:
            notes.append(f"only {m['aligned_share']:.0%} of words aligned")
        return Output(files={"transcript": out, "stats": work / "stats.json", "log": work / "worker.log"}, metrics=m,
                      qc={"ok": not [n for n in notes if "aligned" in n], "notes": notes})

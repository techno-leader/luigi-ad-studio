"""transcript worker: Whisper large-v3-turbo words, then wav2vec2 CTC forced alignment for English (the WhisperX
method: Whisper's own word times drift by a few hundred ms; a phoneme-level CTC model puts them on the waveform).

Runs inside the ML environment: python -I transcript_whisper.py JOB.json
Job: {"audio": wav 16 kHz mono, "device", "asr": model id, "align": model id, "revisions": {id: commit}, "language": ""|code,
      "align_languages": ["en"], "vad_floor_db": -45, "out": transcript.json, "stats": stats.json}

Silence guard: Whisper invents words on silence, so a clip with under 3% of 30 ms windows above vad_floor_db is reported
as no speech without running the model. Diarisation is not done here (see licences.json and the README).
Top-level imports are stdlib and numpy only, so the alignment code is unit-tested without torch.
"""
import json
import os
import sys
import time
import wave

import numpy as np


def log(msg):
    print(msg, flush=True)


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(1)
    return a, sr


def voice_activity(a, sr, floor_db=-45.0, win=0.03):
    """(share of 30 ms windows louder than floor_db dBFS, 95th percentile window level in dBFS)."""
    n = max(1, int(sr * win))
    k = len(a) // n
    if k == 0:
        return 0.0, -120.0
    rms = np.sqrt((a[: k * n].reshape(k, n) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    return float((db > floor_db).mean()), float(np.percentile(db, 95))


def ctc_align(emission, tokens, blank=0):
    """Viterbi forced alignment of a token sequence to CTC log-probabilities.
    emission: (T, C) log-probs. Returns (frame of each token, probability of each token there) or None if T < N."""
    emission = np.asarray(emission, dtype=np.float64)
    T, N = emission.shape[0], len(tokens)
    if N == 0 or T < N:
        return None
    tok = np.asarray(tokens)
    tr = np.full((T + 1, N + 1), -np.inf)
    tr[0, 0] = 0.0
    tr[1:, 0] = np.cumsum(emission[:, blank])
    for t in range(T):
        tr[t + 1, 1:] = np.maximum(tr[t, 1:] + emission[t, blank], tr[t, :-1] + emission[t, tok])
    frames = [0] * N
    t, j = T, N
    while j > 0:
        if t <= 0:
            return None
        if tr[t - 1, j - 1] + emission[t - 1, tok[j - 1]] >= tr[t - 1, j] + emission[t - 1, blank]:
            frames[j - 1] = t - 1
            j -= 1
        t -= 1
    f = np.asarray(frames)
    return frames, np.exp(emission[f, tok])


def word_tokens(words, vocab, sep="|"):
    """Token ids for 'WORD|WORD' and, per word, the slice of its tokens (None for a word with no letters, e.g. '50%')."""
    ids, spans = [], []
    for w in words:
        chars = [c for c in w.upper() if c in vocab and c != sep]
        if not chars:
            spans.append(None)
            continue
        if ids:
            ids.append(vocab[sep])
        start = len(ids)
        ids += [vocab[c] for c in chars]
        spans.append((start, len(ids)))
    return ids, spans


def align_words(words, emission, vocab, offset_s, frame_s, blank=0):
    """Word (start, end, score) from CTC alignment; None where a word has no letters or alignment failed."""
    ids, spans = word_tokens(words, vocab)
    res = ctc_align(emission, ids, blank)
    if res is None:
        return [None] * len(words)
    frames, probs = res
    out = []
    for sp in spans:
        if sp is None:
            out.append(None)
            continue
        a, b = sp
        out.append((round(offset_s + frames[a] * frame_s, 3), round(offset_s + (frames[b - 1] + 1) * frame_s, 3), round(float(probs[a:b].mean()), 3)))
    return out


def fill_gaps(words):
    """Words the aligner could not place keep Whisper's times, clamped between their aligned neighbours."""
    for i, w in enumerate(words):
        if w.get("aligned"):
            continue
        prev_end = max((x["end"] for x in words[:i] if x.get("aligned")), default=w["start"])
        nxt = next((x["start"] for x in words[i + 1:] if x.get("aligned")), w["end"])
        w["start"] = round(min(max(w["start"], prev_end), nxt), 3)
        w["end"] = round(max(min(w["end"], nxt), w["start"]), 3)
    return words


def segments_of(words, gap=0.8, max_len=20.0):
    """Group words into segments at pauses longer than gap seconds, or every max_len seconds."""
    segs, cur = [], []
    for w in words:
        if cur and (w["start"] - cur[-1]["end"] > gap or w["end"] - cur[0]["start"] > max_len):
            segs.append(cur)
            cur = []
        cur.append(w)
    if cur:
        segs.append(cur)
    return [{"start": s[0]["start"], "end": s[-1]["end"], "text": " ".join(x["word"] for x in s)} for s in segs]


def main(job_path):
    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    for k in ("audio", "out", "stats"):
        job[k] = os.path.join(base, job[k])
    t0 = time.time()
    a, sr = read_wav(job["audio"])
    active, p95 = voice_activity(a, sr, job.get("vad_floor_db", -45.0))
    st = {"device": job["device"], "audio_s": round(len(a) / sr, 3), "voice_active": round(active, 4), "level_p95_db": round(p95, 1)}
    result = {"language": "", "words": [], "segments": [], "text": "", "aligned": False, "speech": active >= 0.03}
    if not result["speech"]:
        log(f"  no speech (voice active {active:.1%}, p95 {p95:.1f} dBFS)")
        st.update({"total_s": round(time.time() - t0, 2), "peak_gpu_mb": 0, "torch": ""})
        json.dump(result, open(job["out"], "w", encoding="utf-8"), indent=1)
        json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
        return

    import torch
    from transformers import pipeline

    dev = job["device"]
    st["torch"] = torch.__version__
    dt = torch.float16 if dev in ("cuda", "mps") else torch.float32  # fp32 on MPS is 40x slower (80 s vs 2 s for 5 s of speech)
    t = time.time()
    asr = pipeline("automatic-speech-recognition", model=job["asr"], revision=job["revisions"][job["asr"]], device=dev, dtype=dt)
    st["load_asr_s"] = round(time.time() - t, 2)
    t = time.time()
    lang = job.get("language") or ""
    if not lang:
        feats = asr.feature_extractor(a[: 30 * sr], sampling_rate=sr, return_tensors="pt").input_features.to(dev, dt)
        with torch.inference_mode():
            lid = asr.model.detect_language(feats)
        lang = asr.tokenizer.decode(lid[0]).strip("<|>")
    out = asr({"raw": a, "sampling_rate": sr}, return_timestamps="word",
              generate_kwargs={"task": "transcribe", "language": lang})
    st["asr_s"] = round(time.time() - t, 2)
    words = []
    for c in out.get("chunks", []):
        s, e = c["timestamp"]
        text = c["text"].strip()
        if not text:
            continue
        s = float(s or 0.0)
        e = float(e if e is not None else s + 0.3)
        words.append({"word": text, "start": round(s, 3), "end": round(max(e, s), 3), "score": None, "aligned": False})
    result["language"] = lang
    log(f"  {len(words)} words, language {lang}")

    if words and lang in job.get("align_languages", ["en"]):
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        t = time.time()
        am = job["align"]
        proc = AutoProcessor.from_pretrained(am, revision=job["revisions"][am])
        model = Wav2Vec2ForCTC.from_pretrained(am, revision=job["revisions"][am]).to(dev).eval()
        vocab = proc.tokenizer.get_vocab()
        blank = vocab.get("<pad>", 0)
        for seg in segments_of(words):
            idx = [i for i, w in enumerate(words) if seg["start"] <= w["start"] and w["end"] <= seg["end"]]
            s0 = max(0.0, seg["start"] - 0.25)
            s1 = min(len(a) / sr, seg["end"] + 0.25)
            chunk = a[int(s0 * sr): int(s1 * sr)]
            if len(chunk) < sr // 10:
                continue
            x = proc(chunk, sampling_rate=sr, return_tensors="pt").input_values.to(dev)
            with torch.inference_mode():
                em = torch.log_softmax(model(x).logits[0].float(), -1).cpu().numpy()
            frame_s = (len(chunk) / sr) / em.shape[0]
            spans = align_words([words[i]["word"] for i in idx], em, vocab, s0, frame_s, blank)
            for i, sp in zip(idx, spans, strict=True):
                if sp is not None:
                    words[i].update({"start": sp[0], "end": sp[1], "score": sp[2], "aligned": True})
        fill_gaps(words)
        result["aligned"] = any(w["aligned"] for w in words)
        st["align_s"] = round(time.time() - t, 2)

    result["words"] = words
    result["segments"] = segments_of(words)
    result["text"] = " ".join(w["word"] for w in words)
    st["words"] = len(words)
    st["total_s"] = round(time.time() - t0, 2)
    st["peak_gpu_mb"] = peak_mb(torch, dev)
    json.dump(result, open(job["out"], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    log(f"  done in {st['total_s']} s on {dev}")


def peak_mb(torch, dev):
    if dev == "cuda":
        return round(torch.cuda.max_memory_allocated() / 2**20)
    if dev == "mps":
        return round(torch.mps.driver_allocated_memory() / 2**20)
    return 0


if __name__ == "__main__":
    main(sys.argv[1])

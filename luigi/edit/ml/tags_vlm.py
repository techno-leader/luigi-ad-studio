"""tags worker: a small local vision-language model describes a clip for footage-registry search.

Runs inside the ML environment: python -I tags_vlm.py JOB.json
Job: {"frames": [jpg...] in time order, "device", "model": id, "revisions": {id: commit}, "prompt": text,
      "max_new_tokens": 400, "out": json, "stats": json}
Writes {"raw": model text, "parsed": dict or null}. Parsing and normalising the fields happens in caps/tags.py.
"""
import json
import os
import sys
import time


def main(job_path):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    frames = [os.path.join(base, p) for p in job["frames"]]
    for k in ("out", "stats"):
        job[k] = os.path.join(base, job[k])
    dev = job["device"]
    dt = torch.bfloat16 if dev in ("cuda", "mps") else torch.float32
    mid = job["model"]
    rev = job["revisions"][mid]
    t0 = time.time()
    proc = AutoProcessor.from_pretrained(mid, revision=rev)
    model = AutoModelForImageTextToText.from_pretrained(mid, revision=rev, dtype=dt).to(dev).eval()
    load_s = time.time() - t0
    msgs = [{"role": "user", "content": [*[{"type": "image", "path": p} for p in frames], {"type": "text", "text": job["prompt"]}]}]
    inp = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(dev)
    t = time.time()
    with torch.inference_mode():
        out = model.generate(**inp, max_new_tokens=int(job.get("max_new_tokens", 400)), do_sample=False)
    text = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    json.dump({"raw": text}, open(job["out"], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    peak = round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else (round(torch.mps.driver_allocated_memory() / 2**20) if dev == "mps" else 0)
    st = {"device": dev, "torch": torch.__version__, "frames": len(frames), "prompt_tokens": int(inp["input_ids"].shape[1]),
          "load_model_s": round(load_s, 2), "generate_s": round(time.time() - t, 2), "total_s": round(time.time() - t0, 2), "peak_gpu_mb": peak}
    json.dump(st, open(job["stats"], "w", encoding="utf-8"), indent=1)
    print(f"  tagged from {len(frames)} frames in {st['total_s']} s on {dev}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

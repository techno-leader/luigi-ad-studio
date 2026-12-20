"""interp worker: in-between frames with RIFE 4.25 (Practical-RIFE, Huang et al.; MIT code and weights).

Runs inside the ML environment: python -I interp_rife.py JOB.json
Job: {"pairs": [{"a": jpg, "b": jpg, "t": 0..1, "out": jpg}], "checkpoint": flownet.pkl, "sha256", "device": cuda|mps|cpu,
      "scale": 1.0 (0.5 for 4K), "quality": 95, "stats": json}
Paths are relative to the job file unless absolute.

The network below is IFNet from Practical-RIFE's 4.25 release (train_log/IFNet_HDv3.py, MIT, Copyright (c) 2021
hzwer), restated here so no downloaded code is ever executed: only flownet.pkl's tensors are loaded, with
torch.load(weights_only=True) after its sha256 matches. Inference follows the release's RIFE_HDv3.inference: five
IFBlocks at scales 16, 8, 4, 2, 1 (divided by `scale`), the frame padded to a multiple of 64 (so every frame of a clip
has one tensor shape; MPS reallocates on every new shape).
"""
import hashlib
import json
import os
import sys
import time


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def conv(cin, cout, k=3, s=1, p=1):
        return nn.Sequential(nn.Conv2d(cin, cout, k, s, p, bias=True), nn.LeakyReLU(0.2, True))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, 1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, cin, c=64):
            super().__init__()
            self.conv0 = nn.Sequential(conv(cin, c // 2, 3, 2, 1), conv(c // 2, c, 3, 2, 1))
            self.convblock = nn.Sequential(*[ResConv(c) for _ in range(8)])
            self.lastconv = nn.Sequential(nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1), nn.PixelShuffle(2))

        def forward(self, x, flow=None, scale=1):
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) / scale
                x = torch.cat((x, flow), 1)
            feat = self.convblock(self.conv0(x))
            tmp = F.interpolate(self.lastconv(feat), scale_factor=scale, mode="bilinear", align_corners=False)
            return tmp[:, :4] * scale, tmp[:, 4:5], tmp[:, 5:]

    class IFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()
            self.grid = {}

        def warp(self, x, flow):
            n, _, h, w = flow.shape
            key = (h, w, str(flow.device))
            if key not in self.grid:
                gx = torch.linspace(-1.0, 1.0, w, device=flow.device).view(1, 1, 1, w).expand(n, -1, h, -1)
                gy = torch.linspace(-1.0, 1.0, h, device=flow.device).view(1, 1, h, 1).expand(n, -1, -1, w)
                self.grid[key] = torch.cat([gx, gy], 1)
            f = torch.cat([flow[:, 0:1] / ((w - 1.0) / 2.0), flow[:, 1:2] / ((h - 1.0) / 2.0)], 1)
            g = (self.grid[key] + f).permute(0, 2, 3, 1)
            return F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)

        def forward(self, img0, img1, t, scale_list):
            ts = img0[:, :1] * 0 + t
            f0, f1 = self.encode(img0), self.encode(img1)
            flow = mask = feat = None
            w0, w1 = img0, img1
            for i, blk in enumerate((self.block0, self.block1, self.block2, self.block3, self.block4)):
                if flow is None:
                    flow, mask, feat = blk(torch.cat((img0, img1, f0, f1, ts), 1), None, scale=scale_list[i])
                else:
                    wf0, wf1 = self.warp(f0, flow[:, :2]), self.warp(f1, flow[:, 2:4])
                    fd, mask, feat = blk(torch.cat((w0, w1, wf0, wf1, ts, mask, feat), 1), flow, scale=scale_list[i])
                    flow = flow + fd
                w0, w1 = self.warp(img0, flow[:, :2]), self.warp(img1, flow[:, 2:4])
            m = torch.sigmoid(mask)
            return w0 * m + w1 * (1 - m)

    return IFNet()


def main(job_path):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image

    job = json.load(open(job_path, encoding="utf-8"))
    base = os.path.dirname(os.path.abspath(job_path))
    j = lambda p: p if os.path.isabs(p) else os.path.join(base, p)  # noqa: E731
    if sha256(job["checkpoint"]) != job["sha256"]:
        raise SystemExit("RIFE flownet.pkl hash does not match the pinned one")
    dev = torch.device(job.get("device") or "cpu")
    t0 = time.time()
    net = build()
    sd = torch.load(job["checkpoint"], map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in sd.items() if k.startswith("module.") or "module." not in k}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing:
        raise SystemExit(f"RIFE weights do not fit the 4.25 network: missing {missing[:4]}")
    net.eval().to(dev)
    load_s = time.time() - t0
    scale = float(job.get("scale", 1.0))
    scale_list = [16 / scale, 8 / scale, 4 / scale, 2 / scale, 1 / scale]
    mod = max(64, int(64 / scale))
    cache = {}

    def tensor(p):
        if p not in cache:
            if len(cache) > 6:
                cache.pop(next(iter(cache)))
            a = np.asarray(Image.open(j(p)).convert("RGB"), np.float32) / 255.0
            cache[p] = torch.from_numpy(a).permute(2, 0, 1)[None].to(dev)
        return cache[p]

    times = []
    with torch.inference_mode():
        for pr in job["pairs"]:
            s = time.time()
            a, b = tensor(pr["a"]), tensor(pr["b"])
            h, w = a.shape[2:]
            ph, pw = (-h) % mod, (-w) % mod
            if ph or pw:
                a2, b2 = F.pad(a, (0, pw, 0, ph), mode="replicate"), F.pad(b, (0, pw, 0, ph), mode="replicate")
            else:
                a2, b2 = a, b
            out = net(a2, b2, float(pr["t"]), scale_list)[:, :, :h, :w].clamp(0, 1)
            arr = (out[0].permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5).astype(np.uint8)
            Image.fromarray(arr).save(j(pr["out"]), quality=int(job.get("quality", 95)))
            times.append(time.time() - s)
    peak = 0
    if dev.type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2 ** 20
    elif dev.type == "mps":
        try:
            peak = torch.mps.driver_allocated_memory() / 2 ** 20
        except Exception:  # noqa: BLE001
            peak = 0
    stats = {"device": dev.type, "pairs": len(job["pairs"]), "load_s": round(load_s, 2), "total_s": round(time.time() - t0, 2),
             "per_frame_s": round(sum(times) / max(len(times), 1), 3), "peak_gpu_mb": round(peak), "scale": scale}
    json.dump(stats, open(j(job.get("stats", "stats.json")), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

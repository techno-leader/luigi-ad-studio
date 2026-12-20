"""The fallback ladder (B2.5), per capability, tried in order when the planned backend cannot run a call here:

    1 lower preview resolution   previews and analysis only (job option "preview": true); finals never
    2 a smaller qualified model   same pack (SAM 3 -> SAM 2.1 tiny -> EdgeTAM; ViTMatte base -> small)
    3 CPU                         only capabilities qualified for CPU (Decision D10)
    4 hosted                      only if the policy allows it, and always after a yes (Decision D7)

Steps 1 to 3 are automatic and recorded on the job; step 4 asks. Every applied step says what changed (quality,
behaviour, data boundary, cost).
"""
from __future__ import annotations

# Smaller qualified variants, best first. Each is a params patch and the estimate key in the pack's `needs`.
SMALLER: dict[str, list[tuple[dict, str, str]]] = {
    "matte": [({"tracker": "sam2.1", "model": "tiny"}, "matte:small", "SAM 2.1 tiny instead of SAM 3: lower edge quality on hair and fast motion"),
              ({"tracker": "edgetam"}, "matte:small", "EdgeTAM tracker: lower edge quality, faster")],
}
SMALLER_MATTING = {"vitmatte-base": ("vitmatte-small", "ViTMatte small instead of base: slightly softer edges")}

# Decision D10: capabilities a CPU-only machine runs locally (edit and deliver need no model at all).
CPU_SUBSET = {"transcript", "shots", "beats", "faces", "saliency", "track", "colour"}  # colour: an edit step (D10); its face read is in the subset
# Model-free capabilities: always local, any tier.
NO_MODEL = {"ingest", "probe", "cutplan", "compare", "composite", "deliver", "type", "sound", "split", "camera", "product", "motion", "transition",
            "typemotion", "sting"}
PREVIEW_KEYS = (("width", "height"), ("long",), ("proxy_long",), ("frames_long",))


def lower_res(params: dict) -> tuple[dict, str] | None:
    for keys in PREVIEW_KEYS:
        if all(isinstance(params.get(k), int | float) and params.get(k) for k in keys):
            p = dict(params)
            for k in keys:
                p[k] = max(64, int(p[k] // 2) // 2 * 2)
            return p, f"preview resolution halved ({', '.join(f'{k} {params[k]} -> {p[k]}' for k in keys)})"
    return None


def smaller(cap: str, params: dict) -> list[tuple[dict, str, str]]:
    out = []
    for patch, key, why in SMALLER.get(cap, []):
        if any(params.get(k) != v for k, v in patch.items()):
            p = {**params, **patch}
            m = params.get("matting")
            if m in SMALLER_MATTING:
                p["matting"] = SMALLER_MATTING[m][0]
                why += "; " + SMALLER_MATTING[m][1]
            out.append((p, key, why))
    return out


def cpu_allowed(cap: str, tier: str) -> bool:
    """May this capability run on the CPU here? On a GPU machine, CPU is a fallback for the CPU subset only."""
    return cap in CPU_SUBSET or cap in NO_MODEL

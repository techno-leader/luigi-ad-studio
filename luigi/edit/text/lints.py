"""QC lints from the faults found in the house library's ads. Ravindra has not yet decided whether they are lints or
warnings, so `type`'s `lint` setting chooses: warn (notes only, the default), fail (qc.ok false) or off.

    footnote_min        a footnote, qualifier or legal line under 1.5% cap height of the frame
    caption_min         a caption under 1.8% cap height (the research's 2 to 3% band, with some room)
    cta_above_ui        a CTA whose bottom sits below the placement's safe line (inside the platform's bottom UI)
    one_style_per_role  one role (statement, label, number...) set in more than one family/weight/italic in a film
    one_motion          more than one entrance or exit style in a film (captions excluded)
    page_over_cut       a caption page that runs across a cut
"""
from __future__ import annotations

from .runs import metrics

FOOTNOTE_ROLES = {"footnote", "qualifier"}


def run(elements: list, pages: list[dict], breaks: list[float], frame_h: int, rect: tuple) -> list[dict]:
    out: list[dict] = []
    styles: dict[str, set] = {}
    ins, outs = set(), set()
    for el in elements:
        per: dict[str, dict] = {}
        for _it, w in el.words():
            role = w.style.get("role", "statement")
            _, cap, _ = metrics(w)
            share = cap / frame_h
            if role in FOOTNOTE_ROLES and share < 0.015 - 2e-4:
                out.append({"lint": "footnote_min", "element": el.name, "text": w.text, "cap_share": round(share, 4),
                            "msg": f"{el.name}: '{w.text}' is {share:.2%} cap height; footnotes need at least 1.5%"})
            if el.kind == "caption" and share < 0.018 - 2e-4 and w.style.get("scale", 1.0) >= 0.99:
                out.append({"lint": "caption_min", "element": el.name, "text": w.text, "cap_share": round(share, 4),
                            "msg": f"caption '{w.text}' is {share:.2%} cap height (captions read at 2 to 3%)"})
            if el.kind != "caption":
                key = (w.style["family"], int(w.style["weight"]), bool(w.style["italic"]))
                per.setdefault(role, {}).setdefault(key, 0)
                per[role][key] += 1
        for role, counts in per.items():  # an element's style for a role is its most common one (a bold word inside a line is emphasis, not a second style)
            styles.setdefault(role, set()).add(max(counts, key=counts.get))
        if el.role == "cta" or el.kind == "cta":
            x0, y0, x1, y1 = el.type_box()
            if y1 > rect[3] + 2:
                out.append({"lint": "cta_above_ui", "element": el.name, "msg": f"{el.name}: the CTA's bottom is {int(y1 - rect[3])} px below the safe line (platform UI)"})
        if el.kind != "caption":
            ins.add(el.mi.get("name", "custom"))
            outs.add(el.mo.get("name", "custom"))
    for role, s in styles.items():
        if len(s) > 1 and role not in ("caption",):
            names = ", ".join(f"{f} {w}" + (" italic" if i else "") for f, w, i in sorted(s))
            out.append({"lint": "one_style_per_role", "role": role, "styles": sorted([list(x) for x in s]),
                        "msg": f"role {role} is set in {len(s)} styles: {names}"})
    if len(ins) > 1:
        out.append({"lint": "one_motion", "msg": f"{len(ins)} entrance styles in one film: {', '.join(sorted(ins))} (one in, one out reads designed)"})
    if len(outs) > 1:
        out.append({"lint": "one_motion", "msg": f"{len(outs)} exit styles in one film: {', '.join(sorted(outs))}"})
    for pg in pages:
        for b in breaks:
            if pg["start"] + 1e-3 < b < pg["end"] - 1e-3:
                out.append({"lint": "page_over_cut", "msg": f"caption page at {pg['start']:.2f}-{pg['end']:.2f} s runs across the cut at {b:.2f} s"})
    return out

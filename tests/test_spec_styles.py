import json

import pytest
from PIL import Image

from luigi import spec, styles
from luigi.media import typekit as T


def test_brand_loads(ws):
    b = ws.brand("northwind")
    assert b.slug == "northwind" and b.palette["accent"] == (194, 65, 12)
    assert b.product_image("body_oil").is_file()


def test_brand_rejects_path_escape_and_unsourced_quote(ws):
    p = ws.brands_dir / "northwind" / "brand.json"
    d = json.loads(p.read_text())
    d["products"]["body_oil"]["images"]["hero"] = "../../../../etc/passwd.png"
    d["quotes"]["bad"] = {"text": "no source here"}
    p.write_text(json.dumps(d))
    with pytest.raises(spec.SpecError) as e:
        ws.brand("northwind")
    msg = " ".join(e.value.problems)
    assert "escapes" in msg and "quote bad" in msg


@pytest.mark.parametrize("line,ok", [
    ("My skin felt like paper in the winter.", True),
    ("my skin felt like PAPER in the winter", True),
    ("My skin felt like paper... it smells like a forest.", True),
    ("My skin felt like silk in the winter.", False),
    ("This oil fixed everything", False),
    ("", False),
])
def test_verbatim(line, ok):
    q = "My skin felt like paper in the winter. This oil fixed the feeling in a week, and it smells like a forest."
    assert spec.is_verbatim(line, q) is ok


def test_verbatim_ignores_dashes_and_curly_quotes():
    assert spec.is_verbatim("my skin is like the desert, dry and flaky", "so my skin is like the desert — dry and flaky — but")
    assert spec.is_verbatim("I’m sure", "I'm sure it works")


def validate(ws, mutate):
    p = ws.project("demo")
    f = p.film("paper_skin")
    mutate(f.data)
    return spec.validate_film(f, p.brand(), set(styles.STYLES))


def test_example_film_is_valid(ws):
    assert validate(ws, lambda d: None) == []


@pytest.mark.parametrize("mutate,expect", [
    (lambda d: d["type"][0].update(text="My skin felt like silk."), "not verbatim"),
    (lambda d: d["type"][0].pop("source"), "needs source"),
    (lambda d: d["type"][2].update(claim="Clinically proven to heal"), "forbidden phrase"),
    (lambda d: d["type"][2].update(claim="Soft — always"), "em dash"),
    (lambda d: d["type"][0].update(size=30), "under the 40 px"),
    (lambda d: d["shots"][0].update(src="clip:nope"), "unknown clip"),
    (lambda d: d["shots"][1].update(cut="spin"), "unknown transition"),
    (lambda d: d["stills"]["bottle"].update(refs=["file:../../x.png"]), "escapes"),
    (lambda d: d.update(style="cubism"), "unknown style"),
    (lambda d: d["clips"]["dry"].update(seconds=40), "3..15"),
    (lambda d: d["stills"].update({"Bad Id": {"prompt": "x"}}), "still id"),
    (lambda d: d["type"][0].update(at=5, until=1), "bad timing"),
    (lambda d: d["shots"][0].update(speed=20), "speed"),
])
def test_film_validation_catches(ws, mutate, expect):
    probs = validate(ws, mutate)
    assert any(expect in p for p in probs), probs


@pytest.mark.parametrize("name", sorted(styles.STYLES))
def test_every_style_template_validates_and_draws_every_kind(ws, name):
    st = styles.get(name)
    b = ws.brand("northwind")
    d = st.starter(b, "body_oil")
    d["id"] = "t_" + name
    f = spec.Film(path=ws.root / "x.json", data=d, id=d["id"])
    probs = spec.validate_film(f, b, set(styles.STYLES))
    assert probs and all("starter template's example" in p for p in probs), probs    # the agent writes every prompt
    for item in [*d["stills"].values(), *d["clips"].values(), d["music"]]:
        item["written_by"] = "claude"
    assert spec.validate_film(f, b, set(styles.STYLES)) == []
    # the marker alone does not make the starter's words the agent's own: compared with the template text, still refused
    assert spec.validate_film(f, b, set(styles.STYLES), template=st.template(b, "body_oil"))
    ctx = styles.Ctx(palette=b.palette, product_name="Northwind Body Oil")
    im = Image.new("RGBA", (T.W, T.H), (90, 90, 90, 255))
    for kind in sorted(spec.TYPE_KINDS):
        item = {"kind": kind, "text": "A line of copy here", "who": "June P., 64", "at": 0.0, "until": 2.0, "n": 2, "value": 1250,
                "name": "Northwind Body Oil", "claim": "Leaves skin feeling soft", "sub": "Vegan"}
        for t in (0.05, 0.4, 1.5, 2.1):
            st.draw(im, item, t, ctx)
    assert im.getbbox()


def test_style_prompt_text_is_guidance_for_the_agent_never_appended():
    st = styles.get("claymation")
    g = st.guidance()
    assert g["with_product"].startswith("The product bottle is NOT made of clay") and "label" in g["moves"] and g["stills"].startswith("Claymation")
    assert not hasattr(st, "still_prompt") and not hasattr(st, "move_prompt")


def test_fonts_fallback_and_min_size():
    f, lines, size = T.fit("a very long line of copy that will need to wrap across several lines on the canvas", "display", 200, 400, 2)
    assert size >= T.MIN_PX
    assert T.Fonts({"display": "/no/such/font.otf"}).path("display")[0].endswith(".ttf")
    assert T.font("hand", 60).size == 60


def test_window_envelope():
    assert T.window(0.0, 1.0, 2.0) == 0.0
    assert T.window(1.5, 1.0, 2.0) == pytest.approx(1.0)
    assert T.window(3.0, 1.0, 2.0) == 0.0


def test_style_registry_rejects_unknown():
    with pytest.raises(KeyError):
        styles.get("__import__('os')")

"""Render README artwork from the repository's real sample images."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "readme-assets"
OUT.mkdir(parents=True, exist_ok=True)
S = 2
FONT = "/usr/share/fonts/noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/noto/NotoSans-Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size * S)


def canvas(height, palette):
    image = Image.new("RGB", (880 * S, height * S), palette["orange"])
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((1, 1, 880 * S - 2, height * S - 2), radius=24 * S, outline=palette["line"], width=2 * S)
    return image, draw


def label(draw, xy, value, size, color, bold=False):
    draw.text(tuple(v * S for v in xy), value, font=font(size, bold), fill=color)


def photo(image, path, box):
    x, y, w, h = box
    source = Image.open(ROOT / path).convert("RGB")
    side = min(source.size)
    left = (source.width - side) // 2
    top = (source.height - side) // 2
    source = source.crop((left, top, left + side, top + side))
    image.paste(source.resize((w * S, h * S), Image.Resampling.LANCZOS), (x * S, y * S))


def arrow(draw, x, y, palette):
    draw.line((x*S, y*S, (x+26)*S, y*S), fill=palette["orange"], width=4*S)
    draw.polygon([((x+26)*S, (y-9)*S), ((x+39)*S, y*S), ((x+26)*S, (y+9)*S)], fill=palette["orange"])


def down_arrow(draw, y, palette):
    draw.line((440*S, y*S, 440*S, (y+14)*S), fill=palette["accent_text"], width=4*S)
    draw.polygon([(431*S, (y+14)*S), (449*S, (y+14)*S), (440*S, (y+24)*S)], fill=palette["accent_text"])


for name, p in {
    "": {"card": "#fffaf3", "ink": "#39271e", "muted": "#60412d", "orange": "#f5ab75", "accent_text": "#82401f", "yellow": "#ffe79b", "line": "#cf8250"},
    "-dark": {"card": "#292624", "ink": "#fff3e7", "muted": "#fff0dd", "orange": "#c96a32", "accent_text": "#fff3e7", "yellow": "#f3d482", "line": "#f4ae70"},
}.items():
    hero, d = canvas(340, p)
    d.ellipse((650*S, -125*S, 1050*S, 275*S), fill=p["yellow"])
    label(d, (42, 40), "PYTORCH  /  ONNX RUNTIME WEB", 19, p["muted"])
    label(d, (40, 97), "Neural Style", 54, p["ink"], True)
    label(d, (40, 163), "Transfer", 54, p["accent_text"], True)
    label(d, (42, 254), "Train once per style. Paint any photo in one pass.", 20, p["ink"])
    d.rounded_rectangle((581*S, 43*S, 850*S, 312*S), radius=20*S, fill=p["yellow"])
    photo(hero, "examples/starry_night/epoch1_batch20500.jpg", (570, 32, 256, 256))
    hero.save(OUT / f"hero{name}.webp", quality=90)

    demo, d = canvas(702, p)
    label(d, (32, 28), "One photo. Two styles.", 38, p["ink"], True)
    label(d, (32, 84), "Real output from included checkpoints", 21, p["muted"])
    rows = [
        (126, "STARRY NIGHT", "examples/starry_night/epoch1_batch20500.jpg", "examples/starry_night/starry_night.jpg"),
        (411, "GREAT WAVE  /  EARLY CHECKPOINT", "examples/wave_crop/epoch1_batch0.jpg", "examples/wave_crop/wave_crop.jpg"),
    ]
    for y, title, result, style in rows:
        d.rounded_rectangle((30*S, y*S, 850*S, (y+263)*S), radius=18*S, fill=p["card"], outline=p["line"], width=2*S)
        photo(demo, "examples/style_lion.jpg", (48, y+18, 192, 192))
        label(d, (48, y+218), "INPUT PHOTO", 18, p["muted"])
        arrow(d, 255, y+111, p)
        photo(demo, result, (316, y+18, 192, 192))
        label(d, (316, y+218), "OUTPUT", 18, p["muted"])
        photo(demo, style, (542, y+18, 130, 130))
        label(d, (542, y+160), "STYLE REFERENCE", 17, p["muted"])
        label(d, (542, y+206), title, 15, p["ink"], True)
    demo.save(OUT / f"demo{name}.webp", quality=90)

    flow, d = canvas(310, p)
    for y, text, fill in [
        (24, "CONTENT IMAGES + STYLE REFERENCE", p["card"]),
        (119, "TRAIN STYLE-SPECIFIC WEIGHTS", p["card"]),
        (214, "ONE FORWARD PASS PER PHOTO", p["yellow"]),
    ]:
        d.rounded_rectangle((30*S, y*S, 850*S, (y+72)*S), radius=12*S, fill=fill, outline=p["line"], width=2*S)
        label(d, (62, y+16), text, 30, p["ink"], True)
    down_arrow(d, 97, p)
    down_arrow(d, 192, p)
    flow.save(OUT / f"flow{name}.webp", quality=90)

    if not name:
        for filename, caption in (
            ("badge-browser", "BROWSER / ONNX"),
            ("badge-python", "PYTHON / PYTORCH"),
            ("badge-styles", "2 INCLUDED STYLES"),
        ):
            badge = Image.new("RGB", (250*S, 44*S), p["orange"])
            b = ImageDraw.Draw(badge)
            b.rounded_rectangle((1, 1, 250*S-2, 44*S-2), radius=10*S, outline=p["line"], width=2*S)
            b.rounded_rectangle((7*S, 7*S, 31*S, 37*S), radius=5*S, fill=p["yellow"])
            label(b, (40, 12), caption, 17, p["ink"], True)
            badge.save(OUT / f"{filename}.webp", quality=90)

assert all((OUT / f"{asset}{theme}.webp").is_file() for asset in ("hero", "demo", "flow") for theme in ("", "-dark"))

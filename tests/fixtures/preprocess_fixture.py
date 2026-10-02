"""Emit a reference tensor from the Python pipeline.

The browser reimplements this preprocessing in JavaScript. This writes down
what the Python side produces for a fixed image, so the JS can be tested
against it rather than assumed equivalent.
"""
import json
import os

import torch
from PIL import Image

from src.utils.image import prepare_image

SOURCE = os.path.join("web", "testdata", "source.jpg")
OUTPUT = os.path.join("web", "testdata", "reference_tensor.json")
RGBA = os.path.join("web", "testdata", "source_rgba.json")

# A non-square image, because the square crop discards the long axis and that
# is exactly where a JS reimplementation is likely to diverge.
WIDTH, HEIGHT = 640, 400
IMAGE_SIZE = 256


def _make_source() -> None:
    os.makedirs(os.path.dirname(SOURCE), exist_ok=True)
    if os.path.exists(SOURCE):
        return
    image = Image.new("RGB", (WIDTH, HEIGHT))
    pixels = image.load()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            pixels[x, y] = (
                (x * 255) // WIDTH,
                (y * 255) // HEIGHT,
                ((x + y) * 255) // (WIDTH + HEIGHT),
            )
    image.save(SOURCE, quality=95)


def _make_rgba() -> None:
    """Write the cropped, scaled RGBA bytes the JS normalisation consumes.

    Doing the resize here with PIL means the JS test compares transforms, not
    resampling filters: both sides start from identical pixel values.
    """
    image = Image.open(SOURCE).convert("RGB")
    size = min(image.width, image.height)
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    cropped = image.crop((left, top, left + size, top + size))
    scaled = cropped.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
    os.makedirs(os.path.dirname(RGBA), exist_ok=True)
    with open(RGBA, "w") as handle:
        json.dump(list(scaled.tobytes()), handle)


def main() -> None:
    _make_source()
    tensor = prepare_image(SOURCE, torch.device("cpu"), IMAGE_SIZE, 1)
    reference = tensor.squeeze(0).numpy().tolist()
    _make_rgba()

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w") as handle:
        json.dump(
            {
                "source": SOURCE,
                "image_size": IMAGE_SIZE,
                "shape": list(tensor.shape),
                "data": reference,
            },
            handle,
        )
    print(f"wrote {OUTPUT}: shape {list(tensor.shape)}")


if __name__ == "__main__":
    main()
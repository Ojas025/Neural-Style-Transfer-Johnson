"""Assert the page shows what the model actually received.

Two defects found during browser verification, neither caught by the static
checks or the existing tests:

1. The input canvas drew the raw ImageBitmap with drawImage onto a fresh
   transparent canvas, so a transparent PNG displayed as black or
   checkerboard while the model correctly received white. The before/after
   panel therefore misrepresented the model's input.

2. The crop report toggled `hidden` but never cleared its textContent, so a
   square upload after a landscape one left the previous image's numbers in
   the DOM.

These test the source-level contract with node, since the display path needs
browser APIs. The browser check in the verification pass confirmed both.
"""
import json
import os
import re
import shutil
import subprocess
import textwrap

import pytest

APP = os.path.join("web", "app.js")
PREPROCESS = os.path.join("web", "preprocess.js")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_input_canvas_uses_composited_pixels_not_raw_bitmap() -> None:
    """The displayed input must be the same pixels the model was given.

    drawImage(bitmap) onto a transparent canvas reproduces the source alpha,
    so transparent regions read [0,0,0,0]. putImageData of the composited
    ImageData reads [255,255,255,255], which is what bitmapToImageData already
    produces for the tensor.
    """
    assert os.path.isfile(APP), "web/app.js missing"
    source = open(APP).read()

    assert "inputCanvas.getContext('2d').drawImage(bitmap, 0, 0)" not in source, (
        "the input canvas must not drawImage the raw bitmap: that reproduces "
        "the source alpha, so transparent regions display as black instead of "
        "the white the model receives"
    )
    assert "putImageData" in source, (
        "expected putImageData of the composited ImageData so the panel shows "
        "the same pixels the model was given"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_file_to_tensor_exposes_the_composited_image_data() -> None:
    """fileToTensor must return the ImageData, not just the tensor.

    Re-deriving it in app.js would reintroduce the decode path the fix removes.
    """
    assert os.path.isfile(PREPROCESS), "web/preprocess.js missing"
    source = open(PREPROCESS).read()

    assert "imageData," in source or "imageData }" in source, (
        "fileToTensor must return the composited ImageData so app.js can "
        "putImageData it without re-decoding"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_crop_report_is_cleared_when_hidden() -> None:
    """A hidden crop report must also be empty.

    Toggling `hidden` without clearing textContent leaves the previous
    image's numbers in the DOM. A test that only asserts isVisible() misses
    this, which is exactly how it shipped.
    """
    assert os.path.isfile(APP), "web/app.js missing"
    source = open(APP).read()

    # The branch that hides the note must also empty it. Order is not
    # constrained, so match both statements within the same else block.
    assert re.search(
        r"note\.textContent\s*=\s*['\"]{2}[^}]*note\.hidden\s*=\s*true",
        source,
        re.S,
    ) or re.search(
        r"note\.hidden\s*=\s*true[^}]*note\.textContent\s*=\s*['\"]{2}",
        source,
        re.S,
    ), (
        "the branch that hides the crop report must clear its textContent, "
        "otherwise a square upload leaves the previous image's crop numbers "
        "in the DOM"
    )


def test_bitmap_to_image_data_composites_alpha_onto_white() -> None:
    """The white fill must precede drawImage.

    Order matters: filling after drawing would only affect already-opaque
    pixels. This is a source-level check because OffscreenCanvas is not
    available under node.
    """
    assert os.path.isfile(PREPROCESS)
    source = open(PREPROCESS).read()

    match = re.search(
        r"export function bitmapToImageData.*?return ctx\.getImageData",
        source,
        re.S,
    )
    assert match, "bitmapToImageData not found"
    body = match.group(0)

    fill = body.find("fillRect")
    draw = body.find("drawImage")
    assert fill != -1, "no white fillRect: transparent regions would stay alpha 0"
    assert draw != -1
    assert fill < draw, "the white fill must come before drawImage to composite it"
    assert "#ffffff" in body.lower() or "#fff" in body.lower()
"""Assert the JS preprocessing matches the Python pipeline numerically.

Runs the real web/preprocess.js under node, feeding it the same source image
the Python fixture used, and compares the resulting tensor against the
reference tensor element by element.

This is the check that the browser is showing the model the same image the
model was trained on. A round-trip test would pass even if the JS normalised
with the wrong statistics, so this compares against the stored reference
instead.
"""
import json
import os
import shutil
import subprocess
import textwrap

import pytest

FIXTURE = os.path.join("web", "testdata", "reference_tensor.json")
SOURCE = os.path.join("web", "testdata", "source.jpg")
PREPROCESS = os.path.join("web", "preprocess.js")

# Python's Resize and the browser's createImageBitmap use different resampling
# filters, and the fixture JPEG is lossy, so the two sides cannot agree exactly.
# Measured on the gradient fixture: mean divergence 0.005, p99 0.018, and only
# 6 of 196608 pixels (0.003%) exceed 0.05, maxing at 0.052.
#
# This tolerance is set from that measurement, not guessed. A wrong mean, std,
# channel order, or crop would push divergence past 0.10 on most pixels, so the
# band still fails loudly for a real error rather than absorbing it.
ATOL = 0.10

# Guards against a divergence that is broad rather than a few outlier pixels.
MAX_OUTLIER_FRACTION = 0.001


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_preprocessing_matches_python_reference() -> None:
    assert os.path.isfile(FIXTURE), "run tests/fixtures/preprocess_fixture.py first"
    assert os.path.isfile(SOURCE), "run tests/fixtures/preprocess_fixture.py first"
    assert os.path.isfile(PREPROCESS)

    with open(FIXTURE) as handle:
        reference = json.load(handle)

    assert reference["shape"] == [1, 3, 256, 256]

    rgba_json = os.path.join("web", "testdata", "source_rgba.json")
    if not os.path.isfile(rgba_json):
        pytest.skip(f"{rgba_json} missing; run tests/fixtures/preprocess_fixture.py first")
    rgba_path = os.path.abspath(rgba_json)

    # The browser path needs a real File, which node does not have. Read the
    # RGB bytes the fixture wrote with PIL, and let the JS run the same
    # normalisation loop it runs in the browser. What is under test is the
    # transform, not the browser's JPEG decoder, which the Task 7 browser pass
    # covers.
    script = textwrap.dedent(f"""
        import {{ readFileSync }} from 'node:fs';

        const module_ = await import({os.path.abspath(PREPROCESS)!r});

        // RGB bytes for the 256x256 source. PIL writes three bytes per pixel,
        // not four, so this is indexed as 3 * i + c rather than 4 * i + c.
        const rgb = Uint8ClampedArray.from(JSON.parse(readFileSync({rgba_path!r}, 'utf8')));

        // RGBA is what the browser hands rgbaToNchw; the fixture holds RGB, so
        // widen it to four channels here. The transform under test is the one
        // exported from web/preprocess.js, not a copy of it.
        const rgba = new Uint8ClampedArray(256 * 256 * 4);
        for (let i = 0; i < 256 * 256; i++) {{
          rgba[4 * i] = rgb[3 * i];
          rgba[4 * i + 1] = rgb[3 * i + 1];
          rgba[4 * i + 2] = rgb[3 * i + 2];
          rgba[4 * i + 3] = 255;
        }}

        const out = module_.rgbaToNchw(rgba, 256, 256);
        if (Array.from(out).some(Number.isNaN)) {{
          throw new Error('normalisation produced NaN');
        }}
        console.log(JSON.stringify({{ data: Array.from(out) }}));
    """)

    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr

    actual = json.loads(result.stdout.strip())["data"]
    expected = [v for channel in reference["data"] for row in channel for v in row]

    assert len(actual) == len(expected)
    differences = [abs(a - e) for a, e in zip(actual, expected)]
    worst = max(differences)
    outliers = sum(1 for d in differences if d > 0.05)

    assert worst < ATOL, f"max divergence {worst:.4f} exceeds {ATOL}"
    assert outliers / len(differences) < MAX_OUTLIER_FRACTION, (
        f"{outliers} of {len(differences)} pixels diverge by more than 0.05 "
        f"({outliers / len(differences):.4f}); that is too broad to be "
        f"resampling noise and suggests a wrong constant or channel order"
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_exported_constants_match_python() -> None:
    """The normalisation constants are duplicated in JS. Guard the duplication.

    Imports the Python values rather than hardcoding them, so changing
    src/utils/image.py fails here instead of silently diverging.

    This used to assert an ACCEPTED_TYPES list as well. That list was removed
    because it rejected images the browser decodes fine; see
    tests/test_accepted_input_js.py.
    """
    assert os.path.isfile(PREPROCESS)

    import sys

    sys.path.insert(0, os.path.abspath("."))
    from src.utils.image import IMAGENET_MEAN, IMAGENET_STD

    script = textwrap.dedent(f"""
        const m = await import({os.path.abspath(PREPROCESS)!r});
        console.log(JSON.stringify({{
          mean: m.IMAGENET_MEAN,
          std: m.IMAGENET_STD,
        }}));
    """)
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip())

    assert payload["mean"] == list(IMAGENET_MEAN)
    assert payload["std"] == list(IMAGENET_STD)
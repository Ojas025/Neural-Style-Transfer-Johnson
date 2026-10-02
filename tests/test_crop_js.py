"""Assert the browser crops to a square before scaling, matching training.

The model was trained on center-cropped 256x256 squares. If the browser
squashes a landscape image to fit 256x256 instead of cropping it, the model
receives a distorted input and a family photo comes back with faces stretched.

createImageBitmap's resizeWidth/resizeHeight scale the WHOLE image unless a
source rectangle is given, so passing only the options silently distorts.
This pins the source rectangle that gets passed.
"""
import json
import os
import shutil
import subprocess
import textwrap

import pytest

PREPROCESS = os.path.join("web", "preprocess.js")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_crop_geometry_matches_pytorch_centre_crop() -> None:
    """A 640x400 source yields a 400x400 crop starting at x=120."""
    assert os.path.isfile(PREPROCESS)
    script = textwrap.dedent(f"""
        const m = await import({os.path.abspath(PREPROCESS)!r});
        const cases = [
          [640, 400], [1920, 1080], [400, 640], [256, 256], [300, 900],
        ];
        console.log(JSON.stringify(cases.map(([w, h]) => m.cropGeometry(w, h, 256))));
    """)
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    geometries = json.loads(result.stdout.strip())

    by_size = {(g["size"], g["sx"], g["sy"]): g for g in geometries}

    # 640x400: square is 400, centred horizontally => sx=120, sy=0
    assert (400, 120, 0) in by_size, f"missing 640x400 crop, got {geometries}"
    # 1920x1080: square is 1080 => sx=420
    assert (1080, 420, 0) in by_size
    # 400x640 portrait: square is 400 => sx=0, sy=120
    assert (400, 0, 120) in by_size
    # Already square: no crop at all
    assert (256, 0, 0) in by_size


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_file_to_bitmap_passes_source_rect_to_create_image_bitmap() -> None:
    """fileToBitmap must crop, not stretch.

    Stubs createImageBitmap so the arguments are observable, then feeds an
    image three times wider than tall. Getting this wrong means the model sees
    a squashed rectangle.
    """
    assert os.path.isfile(PREPROCESS)
    script = textwrap.dedent(f"""
        const m = await import({os.path.abspath(PREPROCESS)!r});

        const calls = [];
        // Stand-in for the browser API. Records how it was called and returns a
        // bitmap of the size the caller asked for.
        globalThis.createImageBitmap = async (source, ...rest) => {{
          calls.push(rest);
          const opts = rest.find((a) => a && typeof a === 'object');
          const w = opts?.resizeWidth ?? 64;
          const h = opts?.resizeHeight ?? 64;
          return {{ width: w, height: h, close() {{}} }};
        }};

        // Three times wider than tall. A crop must return a 256x256 from a
        // 600x200 region; a stretch returns 256x256 from the whole frame.
        globalThis.__stubWidth = 600;
        globalThis.__stubHeight = 200;
        const originalCreate = globalThis.createImageBitmap;
        globalThis.createImageBitmap = async (source, ...rest) => {{
          calls.push(rest);
          // The bare decode gets the true source size.
          if (rest.length === 0) {{
            return {{ width: 600, height: 200, close() {{}} }};
          }}
          const opts = rest.find((a) => a && typeof a === 'object');
          const w = opts?.resizeWidth ?? 256;
          const h = opts?.resizeHeight ?? 256;
          return {{ width: w, height: h, close() {{}} }};
        }};
        void originalCreate;

        const file = {{ type: 'image/jpeg', name: 't.jpg' }};
        await m.fileToBitmap(file, 256);

        const second = calls[1];
        const sourceRect = second.slice(0, 4);
        const opts = second[4];
        console.log(JSON.stringify({{
          callCount: calls.length,
          sourceRect,
          opts,
        }}));
    """)
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip())

    assert payload["callCount"] == 2, "expected a decode then a crop-and-scale"

    # (sx, sy, sw, sh): for 600x200 the centred square is 200 at x=200.
    assert payload["sourceRect"] == [200, 0, 200, 200], (
        "fileToBitmap must pass a source rectangle to createImageBitmap so it "
        f"crops to the centred square. Got {payload['sourceRect']}. Passing only "
        "the options scales the whole frame, which squashes the image."
    )
    assert payload["opts"]["resizeWidth"] == 256
    assert payload["opts"]["resizeHeight"] == 256
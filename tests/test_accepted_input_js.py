"""Accept every image the browser can actually decode, not a fixed MIME list.

The defect this pins: fileToBitmap rejected any file whose `file.type` was not
one of exactly three strings, before trying to decode it. Measured in Chromium,
that rejected four formats the browser decodes without complaint:

    x.avif   type image/avif                 createImageBitmap -> 256x256  OK
    x.bmp    type image/bmp                  createImageBitmap -> 256x256  OK
    x.gif    type image/gif                  createImageBitmap -> 256x256  OK
    x.ico    type image/vnd.microsoft.icon   createImageBitmap -> 256x256  OK
    x.tiff   type image/tiff                 createImageBitmap -> throws

and also rejected a perfectly valid JPEG that the OS reported as type "",
because the extension was missing. Meanwhile the rejection was decided by
metadata the OS controls, which is the one thing a browser cannot trust.

`file.type` is derived from the file extension or from a database lookup, not
from the bytes. The only authority on whether an image is decodable is asking
the decoder, so these tests stub createImageBitmap and assert the gate opens
for anything that decodes and stays shut only for what does not.

These run in node because node has no createImageBitmap, which is also why the
existing pure-transform tests exist. Stubbing it makes the real branch in
web/preprocess.js the thing under test rather than a copy of it.
"""
import json
import os
import shutil
import subprocess
import textwrap

import pytest

PREPROCESS = os.path.join("web", "preprocess.js")
INDEX = os.path.join("web", "index.html")

node_required = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_js(body: str):
    """Execute JS against the real preprocess module and return parsed stdout."""
    script = textwrap.dedent(
        f"""
        const m = await import({os.path.abspath(PREPROCESS)!r});
        {body}
        """
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip())


# Stubs stand in for the two browser globals preprocess.js touches. The
# ImageBitmap is fake, but nothing under test inspects pixels here: the
# question is only whether the type gate opens before decoding is attempted.
STUBS = """
    globalThis.OffscreenCanvas = class {
      constructor(w, h) { this.width = w; this.height = h; }
      getContext() {
        return {
          createImageData: (w, h) => ({ width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }),
          drawImage() {}, getImageData(x, y, w, h) { return { width: w, height: h, data: new Uint8ClampedArray(w * h * 4) }; },
        };
      }
    };
"""


@node_required
def test_decodable_image_outside_the_old_whitelist_is_accepted() -> None:
    """The four formats Chromium decodes must all get through.

    Each of these was refused by MIME string alone while decoding fine.
    """
    body = STUBS + textwrap.dedent(
        """
        let decodes = true;
        globalThis.createImageBitmap = async () => ({
          width: 800, height: 600, close() {},
        });

        const types = ['image/avif', 'image/bmp', 'image/gif', 'image/vnd.microsoft.icon'];
        const results = {};
        for (const type of types) {
          const file = { type, name: 'x', size: 1 };
          try {
            await m.fileToBitmap(file, 256);
            results[type] = 'accepted';
          } catch (error) {
            results[type] = error.constructor.name + ': ' + error.message;
          }
        }
        console.log(JSON.stringify(results));
        """
    )
    payload = run_js(body)

    for image_type, outcome in payload.items():
        assert outcome == "accepted", (
            f"{image_type} decodes in Chromium but fileToBitmap said {outcome!r}. "
            "The type gate must not run before the decoder has been asked."
        )


@node_required
def test_undecodable_file_is_rejected_by_the_decoder_not_the_mime_string() -> None:
    """When decoding genuinely fails, that is the reason the user is told.

    Previously this branch was unreachable: every file that reached the decoder
    had already passed a MIME whitelist, so the honest error could never fire.
    """
    body = STUBS + textwrap.dedent(
        """
        globalThis.createImageBitmap = async () => { throw new Error('unsupported'); };
        const file = { type: 'image/tiff', name: 'x.tiff', size: 1 };
        try {
          await m.fileToBitmap(file, 256);
          console.log(JSON.stringify({ outcome: 'accepted' }));
        } catch (error) {
          console.log(JSON.stringify({ outcome: 'rejected', name: error.constructor.name, message: error.message }));
        }
        """
    )
    payload = run_js(body)

    assert payload["outcome"] == "rejected"
    assert payload["name"] == "PreprocessError"
    assert "decode" in payload["message"].lower(), (
        f"message should name the real problem, got {payload['message']!r}"
    )


@node_required
def test_file_with_no_reported_type_is_accepted_when_it_decodes() -> None:
    """A valid JPEG the OS reports as type "" must not be refused.

    Reproduced with a real JPEG written without an extension: the browser
    assigns no MIME type, so a string comparison rejected valid image data.
    """
    body = STUBS + textwrap.dedent(
        """
        globalThis.createImageBitmap = async () => ({ width: 512, height: 512, close() {} });
        const outcomes = {};
        for (const type of ['', undefined, 'application/octet-stream']) {
          try {
            await m.fileToBitmap({ type, name: 'noext', size: 1 }, 256);
            outcomes[String(type)] = 'accepted';
          } catch (error) {
            outcomes[String(type)] = error.message;
          }
        }
        console.log(JSON.stringify(outcomes));
        """
    )
    payload = run_js(body)

    for reported, outcome in payload.items():
        assert outcome == "accepted", (
            f"file.type={reported!r} but the bytes decode fine; got {outcome!r}"
        )


def test_no_mime_whitelist_remains_anywhere_in_the_web_sources() -> None:
    """Guard against the gate being reintroduced.

    This is a structural test on purpose. The defect was the existence of a
    metadata whitelist ahead of the decode, so the absence of any such list is
    the property worth protecting. The behavioural tests above cover the
    branches; this one fails if a future edit adds a fourth gate somewhere the
    node tests do not reach, such as the drop handler in app.js.
    """
    offenders = []
    for name in sorted(os.listdir("web")):
        if not name.endswith((".js", ".html")):
            continue
        with open(os.path.join("web", name)) as handle:
            body = handle.read()
        for needle in ("ACCEPTED_TYPES", "image/jpeg,image/png,image/webp"):
            if needle in body:
                offenders.append(f"web/{name} references {needle}")
        # A type-based rejection is the shape of the bug even without the
        # constant: branching on the reported type ahead of the decoder.
        if "file.type.includes" in body or "ACCEPTED" in body:
            offenders.append(f"web/{name} branches on the reported file type")

    assert not offenders, "MIME gating reintroduced: " + "; ".join(offenders)


def test_file_input_filters_the_picker_to_images_without_naming_formats() -> None:
    """The picker must not hide files the page would accept.

    accept="image/jpeg,image/png,image/webp" filters the operating system
    dialog down to three extensions, so a user with an AVIF or HEIC file sees
    nothing selectable and never reaches the page to be told why. That is the
    silent failure this file is about: no error appears, because no file is
    ever handed over. "image/*" still keeps non-images out of the picker.
    """
    with open(INDEX) as handle:
        html = handle.read()

    assert 'accept="image/*"' in html, (
        "the file input must accept=\"image/*\" so the OS picker offers every "
        "image format rather than filtering to a subset"
    )
    assert "image/jpeg,image/png,image/webp" not in html
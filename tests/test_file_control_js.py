"""The upload control must be real, and a dead page must say so.

Two failures came out of trying to upload an image and nothing happening. Both
were reproduced in a clean Chromium, not inferred:

    http://localhost:8080   app.js runs   picker opens   result in 9243 ms
    file://.../index.html   app.js blocked picker opens   result never

Under file:// the page looks alive. <label for> is native browser behaviour and
needs no script, so the picker opens, the file is chosen, and the change event
fires into a void with nothing attached. No error, no spinner, no message. To
someone using the page that is indistinguishable from an upload button that does
not work.

So the file input is now a genuine visible <input type="file">, not a hidden one
behind a styled <label>. A hidden input plus a label depends on two elements
staying associated; a visible input is the control. And a classic script in
index.html detects the file:// case, which app.js cannot detect because it is
the thing that failed to load.
"""
import os
import re
import shutil
import subprocess
import textwrap

import pytest

INDEX = os.path.join("web", "index.html")
STYLE = os.path.join("web", "style.css")
APP = os.path.join("web", "app.js")

node_required = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def read(path: str) -> str:
    with open(path) as handle:
        return handle.read()


@pytest.fixture(scope="module")
def html() -> str:
    return read(INDEX)


@pytest.fixture(scope="module")
def style() -> str:
    return read(STYLE)


def test_the_file_input_is_a_visible_control_not_a_hidden_one(html: str) -> None:
    """The input itself must be styled, not hidden behind a label.

    A visually hidden input means the visible affordance is a different element
    that has to keep pointing at the right id. When they drift the page still
    renders a convincing button that opens nothing.
    """
    match = re.search(r'<input id="file-input"[^>]*>', html)
    assert match, "file input not found"
    tag = match.group(0)

    assert 'type="file"' in tag
    assert "nb-visually-hidden" not in tag, (
        "the file input must not be visually hidden; a hidden input behind a "
        "styled label is a second element that has to stay associated with it"
    )


def test_the_file_input_is_not_inside_the_dropzone(html: str) -> None:
    """Keep the input out of the dropzone's subtree.

    The dropzone has a click handler that forwards to the input. If the input
    were nested inside it, that click would forward to itself and re-open the
    picker on every second click.
    """
    dropzone = re.search(r'<div id="dropzone".*?</div>', html, flags=re.S)
    assert dropzone, "dropzone not found"
    assert "file-input" not in dropzone.group(0), (
        "the input must sit outside #dropzone, whose click handler forwards to it"
    )


def test_file_protocol_is_detected_by_a_classic_script(html: str) -> None:
    """A non-module script must report the file:// case.

    app.js cannot report this: under file:// it is blocked from loading, so the
    check has to live in a script that still executes. That rules out
    type="module", which is exactly the thing that fails.
    """
    inline = re.findall(r"<script(?![^>]*\bsrc=)([^>]*)>(.*?)</script>", html, flags=re.S)
    assert inline, "no inline script found"

    combined = " ".join(attrs + " " + body for attrs, body in inline)
    assert "file:" in combined, (
        "an inline script must check location.protocol === 'file:' and explain "
        "that the page needs to be served, since app.js cannot run to report it"
    )
    assert "type=\"module\"" not in " ".join(attrs for attrs, _ in inline), (
        "the protocol guard must be a classic script; a module cannot load "
        "under file://, which is the case it exists to report"
    )


def test_the_protocol_guard_explains_the_fix_and_disables_the_control(html: str) -> None:
    """The message must name the server command and stop the dead click."""
    inline = re.findall(r"<script(?![^>]*\bsrc=)([^>]*)>(.*?)</script>", html, flags=re.S)
    combined = " ".join(body for _, body in inline)

    assert "scripts/serve.py" in combined, (
        "the guard should give the command that makes the page work"
    )
    assert "disabled" in combined, (
        "the guard must disable the input, so the dead control cannot be clicked"
    )
    assert "error-panel" in combined, (
        "the guard should surface the explanation in the existing error panel, "
        "rather than inventing a second place for messages"
    )


def test_chosen_filename_is_shown_next_to_the_control(html: str) -> None:
    """The native widget never shows the name, so the page supplies it."""
    assert 'id="file-name"' in html, (
        "the chosen filename should be echoed beside the control; the native "
        "file input only ever says 'no file chosen'"
    )


@node_required
def test_app_js_writes_the_filename_on_choose() -> None:
    """The readout is only populated by app.js, so assert it really is.

    Guards against the span existing in the markup with nothing ever writing to
    it, which would render as a permanently blank label.
    """
    body = read(APP)
    assert "file-name" in body, "app.js never references #file-name"
    match = re.search(r"file-name[\s\S]{0,200}?textContent\s*=\s*file\.name", body)
    assert match, (
        "app.js must set #file-name's text to the chosen file's name; a span "
        "that is never written renders as a permanently blank label"
    )


def test_hidden_input_class_is_not_still_referenced_for_this_control(style: str) -> None:
    """The new styling must not be defeated by a display rule.

    Guards a specific regression: styling #file-input while some later rule
    still applies .nb-visually-hidden to it would leave it invisible, which is
    the failure this change exists to remove.
    """
    block = re.search(r"#file-input\s*\{[^}]*\}", style)
    assert block, "#file-input is not styled at all, so it would render unstyled"
    assert "display: none" not in block.group(0)
    assert "visibility: hidden" not in block.group(0)
    assert "clip: rect" not in block.group(0)


def test_only_one_script_of_each_kind(html: str) -> None:
    """The module entrypoint must still be present exactly once.

    The guard adds a second script, so confirm it did not displace app.js.
    Otherwise the page would fail silently in the normal served case, which is
    the opposite of the intended fix.
    """
    assert html.count('src="app.js"') == 1, "the app.js module script must still be wired"
    assert 'type="module" src="app.js"' in html
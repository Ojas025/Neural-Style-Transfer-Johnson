"""The file input must be live before the runtime finishes downloading.

Measured on a 2 Mbit/s connection, the shape of this bug exactly:

    handlers wired (style radios rendered) at: 55615 ms
    clicked 1000 ms after load
      picker opened:                true
      filename shown:               ""
      outcome:                      CHOSEN FILE SILENTLY DISCARDED

main() used to await initRuntime() before wireDropzone(). That download is
21 MB, so for its whole length the input had no change listener. The picker
still opened, because <input type=file> is native behaviour and needs no
script, so the page looked alive while being completely inert.

This is the third bug with the same signature. The MIME whitelist and the
file:// case both produced "I chose a file and nothing happened", with no error
anywhere. The lesson generalises: a control that can be clicked but does
nothing must never be reachable, and anything slow must not sit in front of
the wiring.

These tests read the source because the property is about statement order
within main(), which is exactly what a browser check would have to infer from
timing. The behaviour is verified separately in the browser.
"""
import os
import re

import pytest

APP = os.path.join("web", "app.js")


@pytest.fixture(scope="module")
def source() -> str:
    with open(APP) as handle:
        return handle.read()


def main_body(source: str) -> str:
    """The text of main(), so ordering assertions are scoped to it."""
    match = re.search(r"async function main\(\)\s*\{(.*?)\n\}", source, flags=re.S)
    assert match, "main() not found in web/app.js"
    return match.group(1)


def test_handlers_are_wired_before_the_runtime_is_awaited(source: str) -> None:
    """wireDropzone must come before the await on the runtime promise."""
    body = main_body(source)

    wired = body.find("wireDropzone()")
    awaited = body.find("await state.runtimeReady")
    ready_created = body.find("state.runtimeReady = initRuntime()")

    assert wired != -1, "wireDropzone() is not called in main()"
    assert ready_created != -1, "main() does not create the runtimeReady promise"
    assert awaited != -1, "main() never awaits runtimeReady"

    assert wired < awaited, (
        "wireDropzone() must run before main() awaits the runtime. Otherwise the "
        "input has no change listener for the whole 21 MB download and a chosen "
        "file is discarded without any error."
    )
    assert wired < ready_created, (
        "wireDropzone() must run before the runtime download is even started, so "
        "no window exists in which the input is live but unattended"
    )


def test_run_waits_for_the_runtime_before_touching_ort(source: str) -> None:
    """run() must await runtimeReady before calling stylize.

    Reordering the wiring is only safe if the original ordering constraint is
    kept: a run must not reach session.run before ORT's thread count is
    configured. Queueing replaces the ordering, it does not delete it.
    """
    match = re.search(r"async function run\(\)\s*\{(.*?)\n\}", source, flags=re.S)
    assert match, "run() not found"
    body = match.group(1)

    await_ready = body.find("await state.runtimeReady")
    call_stylize = body.find("stylize(")

    assert await_ready != -1, (
        "run() must await state.runtimeReady, since a file can now be chosen "
        "before the runtime exists"
    )
    assert call_stylize != -1, "run() no longer calls stylize"
    assert await_ready < call_stylize, (
        "run() must await the runtime before stylize(); otherwise a file chosen "
        "during the download reaches ORT before its thread count is set"
    )


def test_the_runtime_promise_is_awaited_in_a_guarded_way(source: str) -> None:
    """A rejected runtime must surface, not leave a file waiting forever."""
    body = main_body(source)

    assert re.search(r"catch\s*\(error\)", body), (
        "main() must handle a runtime failure; otherwise a chosen file waits on "
        "a promise that never resolves and the page says nothing"
    )
    assert "showError" in body, "the failure path must tell the user"


def test_runtime_failure_does_not_leave_a_permanent_busy_state(source: str) -> None:
    """state.busy must be released even when the run throws."""
    match = re.search(r"async function run\(\)\s*\{(.*?)\n\}", source, flags=re.S)
    assert match, "run() not found"
    body = match.group(1)

    assert re.search(r"finally\s*\{", body), (
        "run() must release state.busy in a finally block; without it, one "
        "failure would wedge the page so no later upload ever runs"
    )
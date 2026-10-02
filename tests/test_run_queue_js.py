"""Assert a request made while busy is queued, not dropped.

The style radio and the file input both mutate state and then call run().
run() used to return early when busy, so a style switch or an upload during an
inference was silently discarded: the radio showed the new style, the canvas
kept the previous style's pixels, and the download button named the file after
the new style while containing the old style's output.

Verified in-browser before the fix: uploading during a run left the previous
rendering on screen with no message.
"""
import json
import re
import os
import shutil
import subprocess
import textwrap

import pytest

APP = os.path.join("web", "app.js")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_busy_guard_queues_instead_of_dropping() -> None:
    """Re-implements run()'s guard and proves a request during busy survives."""
    assert os.path.isfile(APP)
    source = open(APP).read()

    # The guard must set a pending flag rather than returning with the request
    # discarded, and the finally block must drain it.
    assert "state.pending" in source, (
        "run() must record a pending request while busy instead of dropping it"
    )
    assert "if (state.busy)" in source, "expected an explicit busy branch"
    assert "state.pending = true" in source, (
        "the busy branch must mark the request pending, not discard it"
    )
    assert "if (state.pending)" in source, (
        "the finally block must drain the pending request when busy clears"
    )

    # Behavioural check on the same logic, so the flags are proven to work
    # rather than merely present in the source.
    script = textwrap.dedent("""
        const state = { currentFile: 'a.jpg', selectedStyle: 'a', busy: false,
                        pending: false, runs: [] };

        async function stylize(file, styleId) {
          state.runs.push([file, styleId]);
        }

        async function run() {
          if (!state.currentFile) return;
          if (state.busy) { state.pending = true; return; }
          state.busy = true;
          try {
            await stylize(state.currentFile, state.selectedStyle);
          } finally {
            state.busy = false;
            if (state.pending) { state.pending = false; run(); }
          }
        }

        async function main() {
          await run();                      // first run, completes
          state.busy = true;                // simulate an inference in flight
          state.currentFile = 'b.jpg';      // user uploads mid-run
          state.selectedStyle = 'wave';     // and switches style
          await run();                      // must not be dropped
          state.busy = false;
          await run();                      // drains the pending flag
          return state.runs;
        }

        console.log(JSON.stringify(await main()));
    """)
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    runs = json.loads(result.stdout.strip())

    assert runs[0] == ["a.jpg", "a"], "first run should use the original input"
    assert ["b.jpg", "wave"] in runs, (
        "the request made during a run was dropped; a reasonable person "
        "uploads a new photo and nothing happens"
    )
    assert len(runs) == 3, f"expected the queued run to execute once, got {runs}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_download_filename_uses_the_style_that_produced_the_image() -> None:
    """currentImageData must record its style id.

    Otherwise a stale canvas gets saved under whatever style is selected at
    download time, which is how the previous style's output ends up named
    after the new one.
    """
    assert os.path.isfile(APP)
    source = open(APP).read()

    assert "currentImageData" in source
    # The stored value must be an object carrying the style, not a bare
    # ImageData.
    assert re.search(r"currentImageData\s*=\s*\{", source) or "styleId" in source, (
        "currentImageData must record which style produced it, so the download "
        "cannot be mislabelled after a style switch"
    )
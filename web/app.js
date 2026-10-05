// Orchestration: runtime lifecycle, lazy per-style sessions, UI wiring.
//
// Deliberately does no pixel maths. That lives in preprocess.js and
// postprocess.js, so both transforms stay testable without a browser.

import * as ort from './vendor/ort.wasm.bundle.min.mjs';
import {
  fileToTensor,
  cropGeometry,
  PreprocessError,
  IMAGENET_MEAN,
  IMAGENET_STD,
} from './preprocess.js';
import { denormalizeInto, PostprocessError } from './postprocess.js';

// Inference size, independent of the 256x256 the weights were trained at.
//
// The graph is fully convolutional and its axes are dynamic, so any size runs.
// Measured stylised output at 512 has visibly broader, more coherent strokes
// than at 256, because the style was learned at a particular spatial scale and
// 256 forces it to express itself in finer, busier marks. That is a quality
// gain rather than just more pixels.
//
// Cost measured in-browser, median of five runs at 512: 2065ms on one thread,
// 585ms on four. Cross-origin isolation is what buys the four threads, so a
// plain static server serves this at the slower figure. 512 is the point where
// the strokes read well without the wait becoming the thing you notice.
const IMAGE_SIZE = 512;
const THREADS_WHEN_ISOLATED = 4;
// Vendored alongside the ORT bundle. Loaded explicitly so its download can be
// reported; see loadRuntime.
const ORT_WASM_URL = 'vendor/ort-wasm-simd-threaded.wasm';

const el = (id) => document.getElementById(id);

const state = {
  manifest: null,
  selectedStyle: null,
  sessions: new Map(), // styleId -> InferenceSession
  bytes: 0, // cumulative downloaded, for the metrics row
  currentFile: null,
  // The rendered image plus the style that produced it. Storing the style
  // matters: without it, a download taken after a style switch would be named
  // after the new style while containing the old style's output.
  currentImageData: null,
  busy: false,
  pending: false, // a request arrived while busy; re-run when it finishes
  threads: 1,
  // Resolves once initRuntime has finished, so a file chosen during the 21 MB
  // download can be held until then instead of being discarded.
  runtimeReady: null,
};

// --- progress ------------------------------------------------------------

function setProgress(stage, { fraction, text } = {}) {
  const node = document.querySelector(`[data-stage="${stage}"]`);
  if (!node) return;

  const fill = node.querySelector('.nb-progress-fill');
  const label = node.querySelector('.nb-progress-text');

  if (fraction === undefined) {
    fill.classList.add('is-indeterminate');
    fill.style.width = '';
  } else {
    fill.classList.remove('is-indeterminate');
    fill.style.width = `${Math.round(fraction * 100)}%`;
  }
  if (label) label.textContent = text ?? '';
}

function showProgress() {
  el('progress').hidden = false;
}

function collapseProgress() {
  el('progress').hidden = true;
}

// --- messages ------------------------------------------------------------

function showError(message) {
  const panel = el('error-panel');
  panel.textContent = message;
  panel.hidden = false;
}

/** Inline error on one style card, so it appears next to what was clicked. */
function showStyleError(styleId, message) {
  const card = document.querySelector(`.nb-style[data-style="${styleId}"]`);
  if (!card) return;
  let note = card.querySelector('.nb-style-error');
  if (!note) {
    note = document.createElement('span');
    note.className = 'nb-style-error';
    card.append(note);
  }
  note.textContent = message;
}

function clearError() {
  el('error-panel').hidden = true;
}

/** Never leave the previous run's numbers on screen after a failure. */
function clearMetrics() {
  el('metric-latency').textContent = '-';
  el('metric-threads').textContent = '-';
  el('metric-bytes').textContent = '-';
}

function formatBytes(n) {
  if (!n) return '0 MB';
  return `${(n / 1e6).toFixed(1)} MB`;
}

// --- runtime -------------------------------------------------------------

/**
 * Fetch the ORT wasm ourselves and hand it over, so its 14 MB download is
 * visible as stage 01 rather than happening invisibly inside Emscripten.
 */
async function loadRuntime(onProgress) {
  const response = await fetch(ORT_WASM_URL);
  if (!response.ok) {
    throw new PreprocessError(
      `Could not load the inference runtime (HTTP ${response.status}). ` +
        'Check that web/vendor/ was deployed alongside the page.',
    );
  }

  const declared = Number(response.headers.get('content-length')) || 0;
  const reader = response.body?.getReader();
  let buffer;

  if (reader && declared) {
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      onProgress({
        fraction: Math.min(1, received / declared),
        text: `${formatBytes(received)} / ${formatBytes(declared)}`,
      });
    }
    buffer = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      buffer.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    buffer = new Uint8Array(await response.arrayBuffer());
    onProgress({ fraction: undefined, text: formatBytes(buffer.byteLength) });
  }

  // Skips ORT's own fetch of the same file.
  ort.env.wasm.wasmBinary = buffer;
  state.bytes += buffer.byteLength;
  return buffer.byteLength;
}

async function initRuntime() {
  // ORT silently clamps to one thread without cross-origin isolation, so read
  // the flag directly rather than asking ORT what it ended up with. Without
  // COOP/COEP on the host this reports 1, and the metrics row says so.
  state.threads = self.crossOriginIsolated ? THREADS_WHEN_ISOLATED : 1;
  ort.env.wasm.numThreads = state.threads;
  ort.env.logLevel = 'warning';

  el('metric-threads').textContent = state.threads > 1
    ? `${state.threads} (isolated)`
    : '1';

  await loadRuntime(({ fraction, text }) =>
    setProgress('runtime', { fraction, text }));
  setProgress('runtime', { fraction: 1 });

  return state.threads;
}

async function fetchWithProgress(url, stage) {
  const response = await fetch(url);
  if (!response.ok) {
    const error = new Error(`HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }

  const declared = Number(response.headers.get('content-length')) || 0;
  const reader = response.body?.getReader();

  // No streaming support, or the server omitted Content-Length: read it whole
  // and report the bytes without a percentage. A "100%" here would be a
  // completion claim made before a single byte was read.
  if (!reader || !declared) {
    const buffer = new Uint8Array(await response.arrayBuffer());
    state.bytes += buffer.byteLength;
    setProgress(stage, {
      fraction: undefined,
      text: formatBytes(buffer.byteLength),
    });
    return buffer;
  }

  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    setProgress(stage, {
      fraction: Math.min(1, received / declared),
      text: `${formatBytes(received)} / ${formatBytes(declared)}`,
    });
  }

  const buffer = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, offset);
    offset += chunk.byteLength;
  }
  state.bytes += received;
  return buffer;
}

async function getSession(styleId) {
  const cached = state.sessions.get(styleId);
  if (cached) return cached;

  const style = state.manifest.styles.find((s) => s.id === styleId);
  if (!style) throw new PreprocessError(`Unknown style "${styleId}".`);

  showProgress();
  setProgress('weights', { fraction: 0 });

  let buffer;
  try {
    buffer = await fetchWithProgress(style.file, 'weights');
  } catch (error) {
    // Reported on the style's own card rather than the page-level panel, so the
    // message appears next to the control the user clicked.
    showStyleError(style.id, `Could not load ${style.label}: ${error.message}`);
    throw new PreprocessError(
      `Could not load weights for ${style.label} (${error.message}). ` +
        'Other styles still work.',
    );
  }

  setProgress('weights', { fraction: 1 });

  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ['wasm'],
    freeDimensionOverrides: { batch: 1, height: IMAGE_SIZE, width: IMAGE_SIZE },
  });

  state.sessions.set(styleId, session);
  return session;
}

// --- inference -----------------------------------------------------------

async function stylize(file, styleId) {
  clearError();
  clearMetrics();
  el('result-panel').hidden = false;
  showProgress();
  setProgress('inference', { fraction: undefined });

  const session = await getSession(styleId);
  const { tensor, imageData: inputImageData, sourceSize } = await fileToTensor(
    file,
    ort,
    IMAGE_SIZE,
  );

  // Tell the user what the crop actually cost them on their own image, rather
  // than leaving them to compare a squashed thumbnail against their photo.
  if (sourceSize) {
    const geometry = cropGeometry(sourceSize.width, sourceSize.height, IMAGE_SIZE);
    const note = el('crop-report');
    if (note && geometry.discardedFraction > 0.001) {
      const percent = Math.round(geometry.discardedFraction * 100);
      note.textContent =
        `${percent}% of your image was cropped away (${sourceSize.width}x` +
        `${sourceSize.height} became a centred ${geometry.size}x${geometry.size} ` +
        'square). The model was trained on square crops.';
      note.hidden = false;
    } else if (note) {
      // Clear the text as well as hiding it. Otherwise a square upload after a
      // landscape one leaves the previous image's crop numbers in the DOM,
      // which a visibility check alone does not catch.
      note.textContent = '';
      note.hidden = true;
    }
  }

  // Record the style alongside the image. If the user switches style while
  // this runs, the pending re-run will replace both, and a download taken in
  // between is still labelled with the style that actually produced it.
  const renderedStyle = styleId;

  // putImageData of the composited pixels, not drawImage of the bitmap. The
  // bitmap still carries the source alpha, so drawing it would show a
  // transparent PNG as black while the model received white.
  const inputCanvas = el('input-canvas');
  inputCanvas.width = inputImageData.width;
  inputCanvas.height = inputImageData.height;
  inputCanvas.getContext('2d').putImageData(inputImageData, 0, 0);

  const started = performance.now();
  const results = await session.run({ [session.inputNames[0]]: tensor });
  const elapsed = performance.now() - started;

  const output = results[session.outputNames[0]];
  const imageData = denormalizeInto(output, IMAGENET_MEAN, IMAGENET_STD);
  state.currentImageData = { imageData, styleId: renderedStyle };

  const resultCanvas = el('result-canvas');
  resultCanvas.width = imageData.width;
  resultCanvas.height = imageData.height;
  resultCanvas.getContext('2d').putImageData(imageData, 0, 0);

  el('metric-latency').textContent = `${Math.round(elapsed)} ms`;
  el('metric-threads').textContent = state.threads > 1
    ? `${state.threads} (isolated)`
    : '1';
  el('metric-bytes').textContent = formatBytes(state.bytes);

  collapseProgress();
}

async function run() {
  if (!state.currentFile) return;

  // Wait for the runtime before touching ORT. The handlers are attached before
  // initRuntime resolves so a file chosen during the download is not thrown
  // away, and that file may well arrive before ORT exists.
  //
  // This was measured on a 2 Mbit/s connection: the runtime took 55.6s to
  // become ready, and a file chosen 1s after load was discarded silently,
  // because the input had no change listener attached yet. The picker still
  // opened, since that is native behaviour, so the page looked alive while
  // being inert.
  if (state.runtimeReady) await state.runtimeReady;

  // A request made while an inference is in flight is queued, not dropped.
  // Both the style radio and the file input mutate state and then call run(),
  // so returning early here would leave the new selection on screen with the
  // previous style's pixels in the canvas.
  if (state.busy) {
    state.pending = true;
    return;
  }

  state.busy = true;
  try {
    await stylize(state.currentFile, state.selectedStyle);
  } catch (error) {
    const known =
      error instanceof PreprocessError || error instanceof PostprocessError;
    showError(known ? error.message : `Inference failed: ${error.message}`);
    clearMetrics();
    collapseProgress();
    // The result panel holds the input canvas too, so hiding it is what keeps
    // a failed run from showing the previous style's output as if it were
    // current.
    el('result-panel').hidden = true;
    state.currentImageData = null;
  } finally {
    state.busy = false;
    if (state.pending) {
      state.pending = false;
      run();
    }
  }
}

// --- UI ------------------------------------------------------------------

function renderStyleCards() {
  const list = el('style-list');

  for (const style of state.manifest.styles) {
    const label = document.createElement('label');
    label.className = 'nb-style';
    label.dataset.style = style.id;

    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'style';
    input.value = style.id;
    input.addEventListener('change', () => {
      if (state.selectedStyle === style.id) return;
      state.selectedStyle = style.id;
      // Re-run without re-uploading: the file is already held in state.
      run();
    });

    const image = document.createElement('img');
    image.src = style.thumbnail;
    image.alt = `${style.label}, style reference`;
    image.loading = 'lazy';

    const caption = document.createElement('span');
    caption.className = 'nb-style-label';
    caption.textContent = style.label;

    label.append(input, image, caption);
    list.append(label);

    if (!state.selectedStyle) {
      state.selectedStyle = style.id;
      input.checked = true;
    }
  }
}

function accept(file) {
  if (!file) return;

  // No type check here. The decoder decides: fileToTensor already turns an
  // unreadable file into a PreprocessError carrying an actionable message, and
  // duplicating a MIME whitelist in three places is what let valid images
  // through no gate and invalid ones fail a check that could not see the bytes.
  clearError();
  state.currentFile = file;

  // Show the filename next to the control. The input is a real visible file
  // input rather than a hidden one behind a styled label, so its state can be
  // read off the page, but the native widget shows only "no file chosen" and
  // never the name. This is also the only confirmation the page gives that a
  // click registered at all, which matters when the handler is not attached.
  const name = el('file-name');
  if (name) name.textContent = file.name;

  run();
}

function wireDropzone() {
  const dropzone = el('dropzone');
  const input = el('file-input');

  dropzone.addEventListener('click', () => input.click());
  dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      input.click();
    }
  });
  input.addEventListener('change', () => {
    accept(input.files[0]);
    // Allow re-selecting the same file after a failure.
    input.value = '';
  });

  for (const type of ['dragenter', 'dragover']) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.add('is-dragover');
    });
  }
  for (const type of ['dragleave', 'drop']) {
    dropzone.addEventListener(type, (event) => {
      event.preventDefault();
      dropzone.classList.remove('is-dragover');
    });
  }
  dropzone.addEventListener('drop', (event) => {
    accept(event.dataTransfer?.files?.[0]);
  });
}

function wireDownload() {
  el('download-btn').addEventListener('click', () => {
    const current = state.currentImageData;
    if (!current) return;

    el('result-canvas').toBlob((blob) => {
      if (!blob) {
        showError('Could not encode the result as a PNG.');
        return;
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      // Name the file after the style that produced the pixels, not whatever
      // is selected now. A style switch queues a re-run, and the download may
      // be taken before it lands.
      link.download = `stylized-${current.styleId}.png`;
      link.click();
      URL.revokeObjectURL(url);
    }, 'image/png');
  });
}

async function main() {
  let response;
  try {
    response = await fetch('manifest.json');
  } catch (error) {
    showError('Could not load manifest.json. Serve this directory over HTTP.');
    return;
  }
  if (!response.ok) {
    showError(`Could not load manifest.json (HTTP ${response.status}).`);
    return;
  }

  state.manifest = await response.json();

  // Attach the input handlers BEFORE the runtime downloads, and let any run
  // wait on runtimeReady. The previous order awaited initRuntime first, which
  // left the page inert for the length of a 21 MB download with no way for the
  // user to tell: the picker opened, the file was chosen, and nothing happened.
  //
  // Ordering still matters for correctness, so it is preserved rather than
  // traded away. A run must not reach session.run before ORT's thread count is
  // configured, and now run() awaits the same promise initRuntime resolves.
  wireDropzone();
  wireDownload();

  state.runtimeReady = initRuntime().then(() => {
    renderStyleCards();
    // The runtime is here, so a click on the page no longer needs to warn.
    document.body.dataset.runtimeReady = 'true';
  });

  // Nothing above this line should reject. If the runtime genuinely fails the
  // chosen file has to be told rather than silently held forever.
  try {
    await state.runtimeReady;
  } catch (error) {
    showError(
      `Could not start ONNX Runtime: ${error.message}. ` +
      'Serve this directory over HTTP and reload.',
    );
    return;
  }
}

main().catch((error) => showError(`Startup failed: ${error.message}`));

// Progress is shown from the first load, including the 14 MB runtime, so
// reveal it before initRuntime drives stage 01.
showProgress();
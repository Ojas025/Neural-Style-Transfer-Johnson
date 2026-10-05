// Browser-side counterpart to src/utils/image.py::get_transform.
//
// The order and the exact numbers matter. PyTorch does Resize(short edge) ->
// CenterCrop -> ToTensor (scale to 0..1) -> Normalize(mean, std). Any
// divergence here changes the image the model sees, and the style output
// quietly degrades rather than erroring.

export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

// There is deliberately no list of accepted file types.
//
// An earlier version gated on `file.type` against exactly
// ['image/jpeg', 'image/png', 'image/webp']. Measured in Chromium, that refused
// AVIF, BMP, GIF and ICO, each of which createImageBitmap decodes to a correct
// ImageBitmap without complaint, and it also refused a valid JPEG that the OS
// reported as type "" because the file had no extension.
//
// `file.type` comes from the extension or an OS database, never from the bytes,
// so it is not evidence about decodability. The decoder is the only authority,
// and its failure is already reported honestly below.

export class PreprocessError extends Error {}

/**
 * Explain a decode failure in terms the user can act on.
 *
 * This is the only place a file gets refused, so it has to carry the whole
 * explanation. It names the reported type when there is one because the two
 * common causes look identical from inside the page: a format this browser
 * cannot decode (HEIC from an iPhone camera, TIFF from a scanner) and a file
 * that is not really an image. The type is a hint about which it is, even
 * though it was never trustworthy enough to decide on.
 */
function decodeFailureMessage(file) {
  const reported = file && file.type ? file.type : null;
  const name = file && file.name ? file.name : null;
  const subject = name ? `"${name}"` : 'That file';

  if (!reported) {
    return (
      `${subject} could not be decoded. It may be damaged, or it may be an ` +
      `image format this browser does not read.`
    );
  }
  return (
    `${subject} could not be decoded; the browser reports it as ${reported}. ` +
    `Browsers read JPEG, PNG, WebP, GIF, AVIF, BMP and ICO. Formats such as ` +
    `HEIC and TIFF usually need to be converted first.`
  );
}

/**
 * The square crop applied to a source image, reported rather than hidden.
 *
 * Mirrors PIL's CentreCrop on an already-short-edge-resized image: take the
 * largest centred square. Exported so the page can tell the user how much of
 * their photo was discarded, and so tests can pin the arithmetic.
 */
export function cropGeometry(sourceWidth, sourceHeight, imageSize = 256) {
  const size = Math.min(sourceWidth, sourceHeight);
  return {
    size,
    sx: Math.round((sourceWidth - size) / 2),
    sy: Math.round((sourceHeight - size) / 2),
    imageSize,
    // Fraction of the frame area thrown away, for reporting to the user.
    discardedFraction: 1 - (size * size) / (sourceWidth * sourceHeight),
  };
}

/**
 * Decode an image File into an ImageBitmap at exactly imageSize x imageSize.
 *
 * The source is cropped to a centred square and scaled in a single
 * createImageBitmap call. ORT's Tensor.fromImage cannot do this: for
 * ImageBitmap it ignores resizedWidth/resizedHeight entirely, and for
 * ImageData it crops without scaling.
 *
 * The crop matches training, which used square 256x256 CentreCrop images.
 *
 * Transparency is composited onto white in bitmapToImageData. This differs
 * from the Python path, where PIL's convert("RGB") discards alpha and keeps
 * the stored RGB, sending a transparent PNG to black. White is the better
 * behaviour and the difference is documented rather than papered over.
 */
export async function fileToBitmap(file, imageSize = 256, decodedBitmap = null) {
  // Decoded once. The caller may pass an already-decoded bitmap to avoid
  // decoding a large file twice; an 8000x6000 decode is not cheap.
  let decoded = decodedBitmap;
  if (!decoded) {
    try {
      decoded = await createImageBitmap(file);
    } catch (error) {
      throw new PreprocessError(decodeFailureMessage(file));
    }
  }

  // Crop to the centred square, then scale, matching Python's
  // Resize(short edge) -> CenterCrop.
  //
  // createImageBitmap's (sx, sy, sw, sh, options) overload is the only way to
  // crop. Passing just the options scales the whole frame to outputWidth by
  // outputHeight, which is a non-uniform stretch: a 1920x1080 photo would come
  // back with faces widened by 1.8x. tests/test_crop_js.py pins these four
  // numbers.
  const { size, sx, sy } = cropGeometry(
    decoded.width,
    decoded.height,
    imageSize,
  );

  let bitmap;
  try {
    bitmap = await createImageBitmap(decoded, sx, sy, size, size, {
      resizeWidth: imageSize,
      resizeHeight: imageSize,
      resizeQuality: 'high',
    });
  } catch (error) {
    const { width, height } = decoded;
    if (!decodedBitmap && decoded.close) decoded.close();
    throw new PreprocessError(
      `Image is ${width}x${height}; it could not be processed at ` +
        `${imageSize}x${imageSize}. Try a smaller image.`,
    );
  }

  if (!decodedBitmap && decoded.close) decoded.close();
  return bitmap;
}

/** ImageBitmap -> ImageData, compositing any alpha onto white. */
export function bitmapToImageData(bitmap) {
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, bitmap.width, bitmap.height);
  ctx.drawImage(bitmap, 0, 0);
  return ctx.getImageData(0, 0, bitmap.width, bitmap.height);
}

/**
 * RGBA bytes -> normalised NCHW Float32Array.
 *
 * Split out of fileToTensor deliberately. It is pure arithmetic with no
 * browser dependencies, which is what lets tests/test_preprocess_js.py compare
 * it against the Python pipeline under node. Folding this back into an async
 * function would make the transform untestable.
 *
 * Mirrors src/utils/image.py: ToTensor scales bytes to 0..1, then Normalize
 * subtracts the mean and divides by the standard deviation.
 */
export function rgbaToNchw(rgba, width, height) {
  const plane = width * height;
  const out = new Float32Array(3 * plane);
  for (let c = 0; c < 3; c += 1) {
    const mean = IMAGENET_MEAN[c];
    const std = IMAGENET_STD[c];
    for (let i = 0; i < plane; i += 1) {
      out[c * plane + i] = (rgba[4 * i + c] / 255 - mean) / std;
    }
  }
  return out;
}

/**
 * Full pipeline: File -> normalised NCHW tensor ready for session.run.
 *
 * Returns { tensor, bitmap, imageSize, sourceSize }. The bitmap lets the caller
 * show the input without decoding the file twice, and sourceSize is the
 * pre-crop dimensions so it can report how much of the original was discarded.
 */
export async function fileToTensor(file, ort, imageSize = 256) {
  // Decode once, report the pre-crop size, then crop and scale from it.
  let decoded;
  try {
    decoded = await createImageBitmap(file);
  } catch (error) {
    throw new PreprocessError(decodeFailureMessage(file));
  }

  const sourceSize = { width: decoded.width, height: decoded.height };
  const bitmap = await fileToBitmap(file, imageSize, decoded);
  const imageData = bitmapToImageData(bitmap);
  const { width, height, data } = imageData;

  const normalised = rgbaToNchw(data, width, height);
  const tensor = new ort.Tensor('float32', normalised, [1, 3, height, width]);
  // imageData is returned so the page can display exactly the pixels the model
  // was given. Drawing the bitmap instead would reproduce the source alpha, so
  // a transparent PNG would show as black next to a model that received white.
  return { tensor, bitmap, imageData, imageSize, sourceSize };
}
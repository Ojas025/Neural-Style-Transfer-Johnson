// Browser-side counterpart to src/utils/image.py::detransform.
//
// detransform computes out * std + mean, clamps to 0..1, then scales by 255.
// The clamp is not optional: the model emits values from roughly -3.9 to +3.5
// in normalised space, and writing those straight to bytes wraps negatives into
// arbitrary colours.

export class PostprocessError extends Error {}

/**
 * NCHW float32 tensor -> ImageData, denormalising with ImageNet stats.
 *
 * Uses the tensor's own dims rather than a fixed size, so this stays correct
 * if a future model runs at a different resolution.
 */
export function denormalizeInto(tensor, mean, std) {
  const [, channels, height, width] = tensor.dims;
  if (channels !== 3) {
    throw new PostprocessError(`Expected 3 channels, got ${channels}.`);
  }

  const source = tensor.data;
  const plane = height * width;
  const rgba = new Uint8ClampedArray(plane * 4);

  for (let c = 0; c < 3; c += 1) {
    const m = mean[c];
    const s = std[c];
    for (let i = 0; i < plane; i += 1) {
      // Uint8ClampedArray clamps and rounds rather than wrapping, which is
      // exactly the behaviour detransform's torch.clamp(0, 1) provides.
      rgba[4 * i + c] = (source[c * plane + i] * s + m) * 255;
    }
  }
  for (let i = 0; i < plane; i += 1) rgba[4 * i + 3] = 255;

  return new ImageData(rgba, width, height);
}

/**
 * NCHW float32 tensor -> ImageData without denormalising.
 *
 * For tensors already in 0..1 display range. Not used by the page today, but
 * kept because it is the transform a future direct-to-canvas path would need,
 * and having it named makes the difference from denormalizeInto explicit.
 */
export function tensorToImageData(tensor) {
  const [, channels, height, width] = tensor.dims;
  if (channels !== 3) {
    throw new PostprocessError(`Expected 3 channels, got ${channels}.`);
  }

  const source = tensor.data;
  const plane = height * width;
  const rgba = new Uint8ClampedArray(plane * 4);

  for (let c = 0; c < 3; c += 1) {
    for (let i = 0; i < plane; i += 1) {
      rgba[4 * i + c] = source[c * plane + i] * 255;
    }
  }
  for (let i = 0; i < plane; i += 1) rgba[4 * i + 3] = 255;

  return new ImageData(rgba, width, height);
}
# Neural Style Transfer (Johnson et al.)

A PyTorch implementation of **Fast Neural Style Transfer**, from
[Perceptual Losses for Real-Time Style Transfer and Super-Resolution](https://arxiv.org/abs/1603.08155)
(Johnson, Alahi, Fei-Fei, ECCV 2016).

The project trains a feed-forward convolutional network once per style, then
applies that style to any image in a **single forward pass**, with no
per-image optimization loop. The trained network is 1.68M parameters.

![Starry Night style applied to a photographic portrait](examples/starry_night/epoch1_batch20500.jpg)

---

## Results

Both rows use the same content image.

**Starry Night**

| Content | Style | Output |
|---|---|---|
| ![content](examples/style_lion.jpg) | ![style](examples/starry_night/starry_night.jpg) | ![output](examples/starry_night/epoch1_batch20500.jpg) |

**Hokusai (The Great Wave)**

| Content | Style | Output |
|---|---|---|
| ![content](examples/style_lion.jpg) | ![style](examples/wave_crop/wave_crop.jpg) | ![output](examples/wave_crop/epoch1_batch0.jpg) |

The Great Wave output is an early checkpoint (`epoch1_batch0`) and is visibly
undertrained relative to the Starry Night result (`epoch1_batch20500`). Both are
included as-is rather than cherry-picked.

---

## Demo

Runs entirely in the browser via ONNX Runtime Web. No backend and no upload:
the model is fetched and inference happens on your own machine.

Source lives in [`web/`](./web). To run it locally:

```bash
python scripts/serve.py
```

Use this rather than `python -m http.server`. The stdlib server sends
`Last-Modified` with no `Cache-Control`, which lets the browser assign a
heuristic freshness window of roughly 10% of the file's age (RFC 9111 §4.2.2).
That window widens as the file ages, so stylesheet edits appear to stop
applying after a while. This server sends `Cache-Control: no-cache`, which
keeps responses cached but forces revalidation, so edits always show and
unchanged files still return `304`.

Cross-origin isolation enables multi-threaded inference, roughly 170 ms instead
of 540 ms at 256x256. `localhost` is a secure context but `python -m http.server`
does not send the required headers, so you will see single-threaded numbers
locally. Deployed on a host that honours [`web/_headers`](./web/_headers), such as
Cloudflare Pages, the page becomes cross-origin isolated and uses four threads.
The metrics row reports the thread count actually in use.

---

## Why this approach

Classic style transfer (Gatys et al.) optimizes a single image against
content and style losses by gradient descent, taking minutes per image and
producing a different result each time. Johnson et al. replace that
per-image search with a network trained offline on many images, so inference
is one forward pass and is deterministic.

The style is baked into the weights, which means **one model per style**.

Measured on this repo, batch size 1, warm cache:

| Hardware | 256px | 512px |
|---|---|---|
| CPU (this machine) | 246 ms (4.1 FPS) | 1037 ms (1.0 FPS) |
| RTX 3050 (this machine) | 10.5 ms (95 FPS) | 37.8 ms (27 FPS) |

The paper reports 70 ms/frame at 512px on a GTX Titan X. Those are their
numbers on their hardware, not a measurement of this repository.

---

## How it works

Training optimizes a single network against three losses computed from a
**frozen** VGG16. The network is never given labels or told what a style is.
It is only ever shown pairs of images and asked to match feature statistics.

| Loss | What it compares | Why it exists |
|---|---|---|
| **Content** | VGG `relu2_2` activations of output vs. input | Keeps the subject recognizable |
| **Style** | Gram matrices at `relu1_2`, `relu2_2`, `relu3_3`, `relu4_3` | Gram matrices capture the correlation between feature channels, meaning texture, independent of where it appears |
| **Total variation** | Adjacent pixels in the output | Penalizes high-frequency noise, which otherwise reads as texture |

Style layers are weighted `[0.5, 1.0, 2.0, 4.0]`, so deeper layers contribute
more, following the paper.

### Architecture

`TransformerNet`, 1.68M parameters:

```
input  3 x 256 x 256
conv 9x9, 32ch + instance norm + ReLU      ->  32 x 256 x 256
conv 3x3 stride 2, 64ch + IN + ReLU         ->  64 x 128 x 128
conv 3x3 stride 2, 128ch + IN + ReLU        -> 128 x  64 x  64
5 x residual block (128ch)                  -> 128 x  64 x  64
upsample x2, conv 3x3, 64ch + IN + ReLU     ->  64 x 128 x 128
upsample x2, conv 3x3, 32ch + IN + ReLU     ->  32 x 256 x 256
conv 9x9, 3ch                              ->   3 x 256 x 256
```

The network is **fully convolutional**. Verified: inputs of 224x224, 256x256,
384x512, and 600x400 all return same-sized output, so inference is not tied to
the training resolution.

### Paper to code

| Paper element | Implementation |
|---|---|
| Transformation network | `src/models/definitions/transformer_net.py` |
| Loss network (frozen VGG16) | `src/models/definitions/perceptual_loss_network.py` |
| Content / style / TV losses | `src/utils/losses.py` |
| Gram matrix | `src/utils/utils.py` |
| Dataset and loader | `src/utils/data.py` |
| Training loop | `src/train.py` |
| Inference | `src/style.py` |

### Deliberate deviations

Choices that differ from the paper or its common PyTorch reference
implementations. Each is a decision, not an oversight.

- **No `tanh` on the output.** The paper describes a scaled `tanh` bounding
  the output range. These trained weights emit ImageNet-normalized values,
  measured range **-3.9 to 3.4**, so `tanh` would clamp real output and
  visibly degrade both styles. It is left disabled.
- **Upsampling, not transposed convolution.** The paper describes
  fractionally-strided convolution; the PyTorch reference implementation uses
  bilinear upsampling followed by a convolution, which avoids checkerboard
  artifacts. This project follows the reference.
- **Instance normalization.** The original work used batch normalization.
  Instance norm is the known improvement for style transfer, and critically it
  is batch-independent. Verified: a sample's output is unchanged by batch
  size. Batch norm would corrupt inference at batch size 1.
- **Padding.** Standard zero padding. The PyTorch reference uses reflection
  padding to reduce border artifacts; this project does not, so some border
  artifacts are expected.

---

## Usage

### Inference

Content images are read from `src/data/content-images/`, output is written to
`src/data/output/`. Both are gitignored.

```bash
python -m src.style \
  --model_name starry_night.pth \
  --content_image your_image.jpg \
  --output_image result.jpg
```

Available models: `starry_night.pth`, `wave_crop.pth`.

| Argument | Default | Meaning |
|---|---|---|
| `--model_name` | `style_model.pth` | Weights file in `src/models/pretrained/` |
| `--content_image` | required | Filename inside `src/data/content-images/` |
| `--output_path` | `./src/data/output` | Output directory |
| `--output_image` | required | Output filename |

The default `--model_name` does not exist in this repository, so pass a real
filename.

### Training

Training expects MS-COCO `train2014` images at `src/data/mscoco/train2014/`
and a style image at `src/data/style-images/`. Neither is committed, since COCO
is roughly 13 GB.

```bash
python -m src.train --style_image starry_night.jpg --num_epochs 2
```

| Argument | Default | Meaning |
|---|---|---|
| `--style_image` | `starry_night.jpg` | Style image filename in `src/data/style-images/` |
| `--content_weight` | `1.0` | Content loss weight |
| `--style_weight` | `4e5` | Style loss weight |
| `--total_variation_weight` | `1e-6` | Total variation weight |
| `--num_epochs` | `2` | Passes over the dataset |
| `--subset_size` | full dataset | Limit number of training images |
| `--learning_rate` | `1e-3` | Adam learning rate |

Batch size (4) and image size (256) are fixed in `src/train.py`, matching the
paper. Trained weights are written to `src/models/pretrained/`, which is the
same directory inference reads from.

Interrupt with `Ctrl-C` to save a checkpoint from the current state.

### Requirements

Python 3.13. Verified against torch 2.6.0+cu124, torchvision 0.21.0, numpy
1.26.4, Pillow 12.3.0 on an RTX 3050.

```bash
pip install torch torchvision numpy Pillow
```

For CUDA, install torch from the [PyTorch index](https://pytorch.org/get-started/locally/)
matching your driver.

---

## Project structure

```
Neural-Style-Transfer-Johnson/
├── src/
│   ├── style.py                              # inference entrypoint
│   ├── train.py                              # training entrypoint
│   ├── models/
│   │   ├── definitions/
│   │   │   ├── transformer_net.py            # TransformerNet
│   │   │   └── perceptual_loss_network.py    # frozen VGG16 features
│   │   └── pretrained/                       # trained weights
│   └── utils/
│       ├── image.py                          # preprocessing, encoding
│       ├── data.py                           # dataset, sampler
│       ├── losses.py                         # content, style, TV
│       └── utils.py                          # gram matrix
├── examples/                                 # style images + sample outputs
├── requirements.txt
└── README.md
```

Both entrypoints run as modules (`python -m src.style`) from the repository
root. Paths are derived from the file location, not the working directory.

---

## Roadmap

Planned upgrades to the model and the demo.

- Style-conditioned inference, so one network covers multiple styles instead of one model per style
- Larger transformation networks, benchmarked against the current 1.68M model
- Higher-resolution training and inference, beyond the current fixed 256px
- Aspect-ratio preserving preprocessing, replacing the square center crop
- Alternative loss configurations, including a wider set of style layers and content weights
- ONNX export with in-browser inference via WebGPU, removing the need for a backend
- A demo page with upload, style selection, and live latency readout
- Webcam and video stylization with temporal consistency

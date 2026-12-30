<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="readme-assets/hero-dark.webp">
    <img src="readme-assets/hero.webp" alt="Neural Style Transfer: train once per style and paint any photo in one pass" width="880">
  </picture>
</p>

# Neural Style Transfer

Turn a photograph into a painting with a feed-forward neural network. This project implements the approach in [*Perceptual Losses for Real-Time Style Transfer and Super-Resolution*](https://arxiv.org/abs/1603.08155) by Johnson, Alahi, and Fei-Fei (ECCV 2016). Each style has its own trained model; a new image takes one forward pass rather than an optimization loop.

<p>
  <a href="web/"><img src="readme-assets/badge-browser.webp" alt="Browser demo with ONNX Runtime Web" width="190"></a>
  <a href="src/style.py"><img src="readme-assets/badge-python.webp" alt="Python inference with PyTorch" width="190"></a>
  <a href="web/manifest.json"><img src="readme-assets/badge-styles.webp" alt="Two included style models" width="190"></a>
</p>

**[Watch demo](#live-browser-demo)** · **[Try it](#try-it-in-your-browser)** · **[See results](#see-the-results)** · **[Run with Python](#run-with-python)** · **[How it works](#how-it-works)**

<a name="live-browser-demo"></a>
## <img src="readme-assets/mark.svg" alt="Orange and yellow section marker" width="24"> Live browser demo

<p align="center">
  <img src="readme-assets/demo.gif" alt="Real browser workflow: choose the included lion photo, render it with the Starry Night model, compare input and output, then download the PNG" width="940">
</p>

The recording shows the included lion photo processed by the browser demo and saved as `stylized-starry_night.png`.

<a name="see-the-results"></a>
## <img src="readme-assets/mark.svg" alt="Orange and yellow section marker" width="24"> See the results

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="readme-assets/demo-dark.webp">
    <img src="readme-assets/demo.webp" alt="The same lion photo transformed by the Starry Night and Great Wave style models, alongside each style reference" width="880">
  </picture>
</p>

These are saved outputs from the repository's example images. The Great Wave image comes from an early checkpoint (`epoch1_batch0`); the Starry Night image comes from a later checkpoint (`epoch1_batch20500`). Output quality differs accordingly. [View the original input](examples/style_lion.jpg), [Starry Night result](examples/starry_night/epoch1_batch20500.jpg), or [Great Wave result](examples/wave_crop/epoch1_batch0.jpg) at full size.

<a name="try-it-in-your-browser"></a>
## <img src="readme-assets/mark.svg" alt="Orange and yellow section marker" width="24"> Try it in your browser

The included [web demo](web/) runs inference locally with ONNX Runtime Web. Your photo stays in your browser. No Python packages or server-side inference are needed.

From the repository root:

```bash
python scripts/serve.py
```

Open **http://localhost:8080**, choose or drop a photo, select **Starry Night** or **Hokusai (The Great Wave)**, then download the result as a PNG. The page shows the center-cropped input, 512 × 512 output, inference time, thread count, and downloaded bytes.

The first run fetches approximately 14 MB of browser runtime and 6.7 MB for each style selected; later loads can reuse cached files. The local server revalidates cached resources when the page reloads. Hosting with the headers in [`web/_headers`](web/_headers) enables cross-origin isolation and multithreaded inference on compatible platforms.

<a name="run-with-python"></a>
## <img src="readme-assets/mark.svg" alt="Orange and yellow section marker" width="24"> Run with Python

Install dependencies from the repository root. For GPU acceleration, choose a PyTorch build compatible with your system from the [PyTorch installation guide](https://pytorch.org/get-started/locally/).

```bash
python -m pip install -r requirements.txt
mkdir -p src/data/content-images
cp examples/style_lion.jpg src/data/content-images/lion.jpg
python -m src.style \
  --model_name starry_night.pth \
  --content_image lion.jpg \
  --output_image lion-starry.png
```

Find the result at `src/data/output/lion-starry.png`. Replace `lion.jpg` with your own image, or use `wave_crop.pth` for the other included style. Input images are resized and center-cropped to 256 × 256 for this CLI. Use `--output_path` to choose another output directory.

<a name="how-it-works"></a>
## <img src="readme-assets/mark.svg" alt="Orange and yellow section marker" width="24"> How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="readme-assets/flow-dark.webp">
    <img src="readme-assets/flow.webp" alt="Content images and a style reference train style-specific weights; each new photo then needs one network pass" width="880">
  </picture>
</p>

Training uses a frozen VGG16 network to measure three kinds of error. Only the transformation network's weights are updated.

| Loss | Comparison | Purpose |
| --- | --- | --- |
| Content | Output and input features at VGG `relu2_2` | Preserve the subject and structure |
| Style | Feature Gram matrices at `relu1_2`, `relu2_2`, `relu3_3`, `relu4_3` | Match texture and feature correlations |
| Total variation | Neighboring output pixels | Reduce high-frequency noise |

The 1.68M-parameter [`TransformerNet`](src/models/definitions/transformer_net.py) uses three input convolutions, five residual blocks, two bilinear upsampling stages, and a final convolution. It is fully convolutional, so its output has the same dimensions as its input. The browser demo runs at 512 × 512; the CLI uses 256 × 256.

The style is stored in the weights. Adding a new style requires training a new model. During inference, VGG16 and the training losses are no longer involved.

### Train a style

Place MS-COCO `train2014` images in `src/data/mscoco/train2014/`, a style image in `src/data/style-images/`, and a preview photo at `src/data/content-images/lion.jpg`. You can use the included `examples/style_lion.jpg` for that preview. Then run:

```bash
python -m src.train --style_image my_style.jpg --num_epochs 2
```

The command saves `src/models/pretrained/my_style.pth`. Training uses batches of four 256 × 256 images. `--subset_size` limits the training set for a shorter experiment; `--content_weight`, `--style_weight`, and `--total_variation_weight` adjust the loss mix. See [`src/train.py`](src/train.py) for defaults.

### Implementation notes

- **One model per style:** the browser offers the two included ONNX models; Python uses the corresponding `.pth` weights.
- **Output activation:** the final layer has no `tanh`, matching the range of the included trained weights.
- **Upsampling:** bilinear upsampling followed by convolution replaces transposed convolution.
- **Normalization and padding:** instance normalization is used throughout the network, with zero padding at convolution borders. Border artifacts may appear.
- **Image framing:** browser and CLI inputs are center-cropped to a square. Content near the edges of a wide photo can be lost.

<a name="project-map"></a>
## <img src="readme-assets/mark.svg" alt="Orange and yellow section marker" width="24"> Project map

| Path | Purpose |
| --- | --- |
| [`web/`](web/) | Browser demo, ONNX models, and runtime assets |
| [`src/style.py`](src/style.py) | Python inference entry point |
| [`src/train.py`](src/train.py) | Training entry point |
| [`src/models/definitions/`](src/models/definitions/) | Transformation network and VGG16 feature extractor |
| [`src/utils/`](src/utils/) | Image processing, losses, and data loading |
| [`examples/`](examples/) | Input, style references, and saved results |

Based on Johnson, Alahi, and Fei-Fei, [*Perceptual Losses for Real-Time Style Transfer and Super-Resolution*](https://arxiv.org/abs/1603.08155).

"""Assert the exported ONNX model reproduces PyTorch output.

The browser demo loads ONNX, not PyTorch. If these diverge, every claim the
page makes about the model is false. This is the load-bearing test.
"""
import os
import tempfile

import numpy as np
import pytest
import torch

from src.models.definitions.transformer_net import TransformerNet
from src.export_onnx import export_model

CHECKPOINTS = {
    "starry_night": "src/models/pretrained/starry_night.pth",
    "wave_crop": "src/models/pretrained/wave_crop.pth",
}

# Measured: 8.23e-06 at 256x256, 1.62e-05 at 384x512.
ATOL = 1e-4


def _load_pytorch(model_name: str) -> TransformerNet:
    net = TransformerNet().eval()
    state = torch.load(CHECKPOINTS[model_name], map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    return net


@pytest.mark.parametrize("model_name", sorted(CHECKPOINTS))
def test_onnx_matches_pytorch(model_name: str) -> None:
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmp:
        path = export_model(model_name, os.path.join(tmp, f"{model_name}.onnx"))

        # A single self-contained file. The default exporter writes a small
        # .onnx plus a .onnx.data sidecar that ORT Web cannot load from one URL.
        assert os.path.isfile(path)
        assert not os.path.exists(path + ".data"), "export must be single-file"

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

        net = _load_pytorch(model_name)
        torch.manual_seed(0)
        x = torch.randn(1, 3, 256, 256)

        with torch.inference_mode():
            reference = net(x).numpy()
        actual = session.run(["output"], {"input": x.numpy()})[0]

        assert actual.shape == reference.shape
        assert np.abs(reference - actual).max() < ATOL


def test_export_handles_non_square_input() -> None:
    """The network is fully convolutional, so ONNX must accept other shapes."""
    import onnxruntime as ort

    with tempfile.TemporaryDirectory() as tmp:
        path = export_model("starry_night", os.path.join(tmp, "m.onnx"))
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        x = np.random.rand(1, 3, 384, 512).astype(np.float32)
        out = session.run(["output"], {"input": x})[0]
        assert out.shape == (1, 3, 384, 512)
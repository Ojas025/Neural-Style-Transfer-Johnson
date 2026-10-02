"""Export trained TransformerNet checkpoints to single-file fp32 ONNX.

The browser demo runs ONNX Runtime Web, which needs one file per model.
The exporter's external_data option defaults to True, which writes a small
graph plus a separate .onnx.data weights sidecar. Pass external_data=False to
inline the weights so the result is a single URL the browser can fetch.

Note for torch 2.14: this flag used to be named save_as_external_data and was
removed. external_data replaces it with the same meaning.
"""
import argparse
import os
import sys
import warnings

import torch

from src.models.definitions.transformer_net import TransformerNet

DEFAULT_OUTPUT_DIR = os.path.join("web", "models")
DEFAULT_OPSET = 17


def export_model(model_name: str, output_path: str, opset: int = DEFAULT_OPSET) -> str:
    """Write `model_name` as a single-file fp32 ONNX graph. Returns the path."""
    checkpoint = os.path.join("src", "models", "pretrained", f"{model_name}.pth")
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            f"No checkpoint at {checkpoint}. Available: "
            f"{sorted(f[:-4] for f in os.listdir(os.path.dirname(checkpoint)) if f.endswith('.pth'))}"
        )

    net = TransformerNet().eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    dummy = torch.randn(1, 3, 256, 256)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            net,
            dummy,
            output_path,
            opset_version=opset,
            input_names=["input"],
            output_names=["output"],
            # external_data=False inlines the weights into one file. The
            # default writes a small graph plus a separate .onnx.data file,
            # which ORT Runtime Web cannot load from a single URL.
            external_data=False,
            dynamic_axes={
                "input": {0: "batch", 2: "height", 3: "width"},
                "output": {0: "batch", 2: "height", 3: "width"},
            },
        )

    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--model_name", default=None, help="Export one model; default is all.")
    args = parser.parse_args(argv)

    available = sorted(
        f[:-4]
        for f in os.listdir(os.path.join("src", "models", "pretrained"))
        if f.endswith(".pth")
    )
    targets = [args.model_name] if args.model_name else available

    for name in targets:
        out = os.path.join(args.output_dir, f"{name}.onnx")
        export_model(name, out, args.opset)
        size = os.path.getsize(out)
        print(f"{name}: {out} ({size / 1e6:.2f} MB)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
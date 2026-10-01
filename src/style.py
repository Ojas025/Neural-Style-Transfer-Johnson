import os
import argparse
import time
from typing import Dict, Tuple
from pathlib import Path

from src.utils.image import prepare_image, save_image
import torch

from src.models.definitions.transformer_net import TransformerNet

REPO_ROOT = Path(__file__).parent.parent
_MODEL_CACHE: Dict[Tuple[str, str], TransformerNet] = {}

def load_model(model_path, device):
    model_path = os.path.abspath(model_path)

    cache_key = (model_path, str(device))
    cached = _MODEL_CACHE.get(cache_key)

    if cached is not None:
        return cached

    # Load model state
    transformer_net = TransformerNet().to(device)

    # use weights_only so that .pth can't execute code (safetensors like)
    state_dict = torch.load(model_path, weights_only=True, map_location=device)
    transformer_net.load_state_dict(state_dict, strict=True)

    transformer_net.eval().to(device)

    _MODEL_CACHE[cache_key] = transformer_net

    return transformer_net

def stylize(config, uploaded_image=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    source = uploaded_image if uploaded_image is not None else REPO_ROOT / "src/data/content-images" / config["content_image"]
    from_upload = uploaded_image is not None

    model_path = os.path.join(os.path.dirname(__file__), "models", "pretrained", config["model_name"])
    transformer_net = load_model(model_path, device)

    # Weight check
    # for k, v in state_dict.items():
    #     print(k, v.abs().mean())

    start_time = time.time()
    with torch.no_grad():
        content_image = prepare_image(source, device, config['image_size'], 1)

        # feedforward
        stylized_image = transformer_net(content_image)

        if not from_upload:
            save_image(stylized_image, config)

    print("Image Stylized")
    print(f"FeedForward time taken: {time.time() - start_time}")

    return stylized_image

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", type=str, help="Name of the pretrained model to load", default="style_model.pth")
    parser.add_argument("--content_image", type=str, help="Content image name", default=None, required=True)
    parser.add_argument("--output_path", type=str, help="Output image path", default="./src/data/output")
    parser.add_argument("--output_image", type=str, help="Output image name", required=True)

    args = parser.parse_args()

    config = dict()

    for arg in vars(args):
        config[arg] = getattr(args, arg)

    image_size = 256

    config['image_size'] = image_size
    config["pretrained_models_path"] = REPO_ROOT / "src/models/pretrained"

    stylize(config)

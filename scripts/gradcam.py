"""Create a Grad-CAM heatmap for one image prediction."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ai_image_detector.data import ResizeShorterEdgeIfNeeded, build_transform
from ai_image_detector.model import create_model


def vit_reshape_transform(activations: torch.Tensor) -> torch.Tensor:
    """Convert ViT token activations to CAM's channel/height/width layout."""
    prefix_tokens = 5  # DINOv2 register model: CLS + four register tokens.
    patches = activations[:, prefix_tokens:, :]
    side = int(patches.shape[1] ** 0.5)
    if side * side != patches.shape[1]:
        raise ValueError("DINOv2 patch tokens do not form a square grid.")
    return patches.reshape(patches.shape[0], side, side, patches.shape[2]).permute(0, 3, 1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="outputs/gradcam.png")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = create_model(checkpoint["architecture"], pretrained=False, dropout=checkpoint["dropout"])
    model.load_state_dict(checkpoint["model_state"]); model.eval()
    if checkpoint["architecture"] in {"mobilenet_v3_small", "efficientnet_b0"}:
        target_layers = [model.features[-1]]
    elif checkpoint["architecture"] == "resnet18":
        target_layers = [model.layer4[-1]]
    elif checkpoint["architecture"] == "dinov2_vits14_reg":
        target_layers = [model.blocks[-1].norm1]
    else:
        raise ValueError("No Grad-CAM target layer registered for this architecture.")

    original = Image.open(args.image).convert("RGB")
    image_size = checkpoint["image_size"]
    preprocessing = checkpoint.get("preprocessing", "standard")
    if preprocessing == "bfree_inspired":
        display_image = transforms.CenterCrop(image_size)(ResizeShorterEdgeIfNeeded(image_size)(original))
    else:
        display_image = original.resize((image_size, image_size))
    rgb = np.asarray(display_image, dtype=np.float32) / 255.0
    tensor = build_transform(image_size, preprocessing=preprocessing)(original).unsqueeze(0)
    with torch.no_grad():
        prediction = model(tensor).argmax(dim=1).item()
    cam_options = {"model": model, "target_layers": target_layers}
    if checkpoint["architecture"] == "dinov2_vits14_reg":
        cam_options["reshape_transform"] = vit_reshape_transform
    with GradCAM(**cam_options) as cam:
        heatmap = cam(input_tensor=tensor, targets=None)[0]
    overlay = show_cam_on_image(rgb, heatmap, use_rgb=True)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print(f"Prediction: {checkpoint['classes'][prediction]}. Grad-CAM saved to {output}")


if __name__ == "__main__":
    main()

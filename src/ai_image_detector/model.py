import torch.nn as nn
from torchvision import models


def create_model(architecture: str = "mobilenet_v3_small", pretrained: bool = True,
                 dropout: float = 0.2) -> nn.Module:
    """Create a two-class transfer-learning model."""
    if architecture == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 2))
    elif architecture == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, 2))
    elif architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 2))
    elif architecture == "dinov2_vits14_reg":
        # timm supplies the DINOv2 ViT-S/14 register-token backbone.  Keeping
        # this optional import here means the CIFAKE MobileNet baseline has no
        # dependency on DINOv2 unless this architecture is selected.
        try:
            import timm
        except ImportError as error:
            raise ImportError(
                "DINOv2 ViT-S requires timm. Run: python -m pip install -r requirements.txt"
            ) from error
        model = timm.create_model(
            "vit_small_patch14_reg4_dinov2.lvd142m",
            pretrained=pretrained,
            num_classes=2,
            drop_rate=dropout,
            # The B-Free-inspired protocol uses 504 = 36 * 14 pixel crops.
            # timm resizes pretrained positional embeddings when loading them.
            img_size=504,
        )
    else:
        raise ValueError(f"Unsupported architecture: {architecture}")
    return model

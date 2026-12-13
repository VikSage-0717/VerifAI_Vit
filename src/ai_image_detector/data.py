import io
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

_MEAN = [0.485, 0.456, 0.406]
_STD = [0.229, 0.224, 0.225]


class ResizeShorterEdgeIfNeeded:
    """Avoid upscaling unless an image is too small for the requested crop."""

    def __init__(self, minimum_size: int):
        self.minimum_size = minimum_size

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        shorter = min(width, height)
        if shorter >= self.minimum_size:
            return image
        scale = self.minimum_size / shorter
        return image.resize(
            (round(width * scale), round(height * scale)),
            Image.Resampling.BICUBIC,
        )


class RandomJPEGCompression:
    """Re-encode a PIL image at a random JPEG quality to reduce format shortcuts."""

    def __init__(self, quality_range: tuple[int, int] = (60, 100)):
        self.quality_range = quality_range

    def __call__(self, image: Image.Image) -> Image.Image:
        buffer = io.BytesIO()
        image.convert("RGB").save(
            buffer,
            format="JPEG",
            quality=random.randint(*self.quality_range),
            subsampling=0,
        )
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB").copy()


class AddGaussianNoise:
    def __init__(self, std: float = 0.02):
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return (tensor + torch.randn_like(tensor) * self.std).clamp(0, 1)


def build_transform(
    image_size: int,
    training: bool = False,
    augment: bool = False,
    preprocessing: str = "standard",
):
    """Build standard or B-Free-inspired transforms.

    ``bfree_inspired`` preserves native resolution whenever possible and applies
    robust post-processing augmentation to both labels through random sampling.
    It does not claim to reproduce B-Free's self-conditioned inpainting data.
    """
    if preprocessing == "bfree_inspired":
        steps = [ResizeShorterEdgeIfNeeded(image_size)]
        if training:
            steps.extend(
                [
                    transforms.RandomCrop(image_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomApply([RandomJPEGCompression((60, 100))], p=0.5),
                    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.25),
                    transforms.RandomApply(
                        [transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.75, 1.25), interpolation=InterpolationMode.BILINEAR)],
                        p=0.35,
                    ),
                    transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.15, 0.05)], p=0.4),
                    transforms.ToTensor(),
                    transforms.RandomApply([AddGaussianNoise(0.02)], p=0.25),
                    transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3), value="random"),
                    transforms.Normalize(_MEAN, _STD),
                ]
            )
        else:
            steps.extend(
                [
                    transforms.CenterCrop(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(_MEAN, _STD),
                ]
            )
        return transforms.Compose(steps)

    steps = [transforms.Resize((image_size, image_size))]
    if training and augment:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.RandomRotation(8),
            ]
        )
    steps.extend([transforms.ToTensor(), transforms.Normalize(_MEAN, _STD)])
    return transforms.Compose(steps)


def build_loader(directory: str | Path, batch_size: int, image_size: int, workers: int,
                 training: bool = False, augment: bool = False,
                 preprocessing: str = "standard"):
    dataset = datasets.ImageFolder(
        directory, transform=build_transform(image_size, training, augment, preprocessing)
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    ), dataset.classes


def are_binary_real_fake_classes(classes: list[str]) -> bool:
    """Accept either `fake`/`real` or CIFAKE's uppercase folder names."""
    return [item.lower() for item in classes] == ["fake", "real"]

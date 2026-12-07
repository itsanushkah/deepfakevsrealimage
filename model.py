"""Model loading and inference utilities for the real vs. AI-generated face classifier.

Memory notes (the app runs on a 512MB instance):
- torchvision is deliberately not used: importing it costs ~90MB, and we only need
  ResNet-18 plus a bilinear resize. The ResNet-18 below uses the same layer names as
  torchvision's, so the fine-tuned checkpoint loads unchanged.
- Images are opened lazily and downscaled directly to 224x224, without making
  intermediate full-size copies.
"""

import os

# Must be set before torch is imported: one thread keeps per-thread buffers small.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

torch.set_num_threads(1)

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "resnet18_augmented_epoch5.pt"
)

# Order used during training: index 0 -> fake_gan, index 1 -> real
CLASS_NAMES = ["fake_gan", "real"]
DISPLAY_NAMES = {"fake_gan": "AI-generated", "real": "Real"}

INPUT_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Uploads above this many pixels are rejected unless they are JPEGs, which PIL can
# decode at reduced size (draft mode) without materialising the full image.
MAX_FULL_DECODE_PIXELS = 25_000_000
# JPEGs above this many pixels are decoded at reduced size to bound memory.
DRAFT_ABOVE_PIXELS = 12_000_000

# Inputs whose luminance standard deviation (0-255 scale, measured on the resized
# 224x224 image) falls below this are treated as flat/blank and rejected. A ReLU
# network extrapolates to huge logits far from its training data, so a flat image
# can come back as "Real, 100%" even though there is nothing to analyze.
MIN_LUMA_STD = 10.0

DEVICE = torch.device("cpu")


class UnusableImageError(ValueError):
    """Raised when an image is valid but has nothing meaningful to classify."""


class _BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride != 1 or in_ch != out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18(nn.Module):
    """ResNet-18 with torchvision-compatible parameter names."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        self.layer4 = self._make_layer(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    @staticmethod
    def _make_layer(in_ch, out_ch, stride):
        return nn.Sequential(
            _BasicBlock(in_ch, out_ch, stride), _BasicBlock(out_ch, out_ch, 1)
        )

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.fc(torch.flatten(self.avgpool(x), 1))


def load_model(checkpoint_path: str = CHECKPOINT_PATH) -> nn.Module:
    """Build a ResNet-18 with a 2-class head and load fine-tuned weights."""
    model = ResNet18(num_classes=len(CLASS_NAMES))
    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    del state_dict
    model.eval()
    return model


def open_image(path: str) -> Image.Image:
    """Open an image file without making redundant full-size copies.

    Raises ValueError for images too large to process within the memory budget.
    """
    img = Image.open(path)
    pixels = img.width * img.height
    if img.format == "JPEG" and pixels > DRAFT_ABOVE_PIXELS:
        # Let the JPEG decoder produce a reduced-size image (>= 2x the model input).
        img.draft("RGB", (INPUT_SIZE * 2, INPUT_SIZE * 2))
    elif pixels > MAX_FULL_DECODE_PIXELS:
        img.close()
        raise ValueError(
            f"Image is too large ({img.width}x{img.height}). "
            "Please upload a smaller image."
        )
    img.load()
    ImageOps.exif_transpose(img, in_place=True)
    return img


def _resize(image: Image.Image) -> np.ndarray:
    """Return the model input as a uint8 (224, 224, 3) array."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    return np.asarray(image)


def _is_flat(rgb: np.ndarray) -> bool:
    luma = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    return float(luma.std()) < MIN_LUMA_STD


def _to_tensor(rgb: np.ndarray) -> torch.Tensor:
    arr = rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


@torch.inference_mode()
def predict(model: nn.Module, image: Image.Image) -> dict:
    """Run inference on a PIL image, returning {display_label: probability}.

    Raises UnusableImageError for flat/blank images, which the classifier cannot
    meaningfully judge.
    """
    rgb = _resize(image)
    if _is_flat(rgb):
        raise UnusableImageError(
            "This image is almost a single flat color, so there is nothing to "
            "analyze. Please upload a photo of a face."
        )
    logits = model(_to_tensor(rgb).to(DEVICE))
    probs = torch.softmax(logits, dim=1)[0]

    return {
        DISPLAY_NAMES[CLASS_NAMES[i]]: float(probs[i])
        for i in range(len(CLASS_NAMES))
    }

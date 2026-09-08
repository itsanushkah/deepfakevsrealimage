"""Model loading and inference utilities for the real vs. AI-generated face classifier."""

import os

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

CHECKPOINT_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "resnet18_augmented_epoch5.pt"
)

# Order used during training: index 0 -> fake_gan, index 1 -> real
CLASS_NAMES = ["fake_gan", "real"]
DISPLAY_NAMES = {"fake_gan": "AI-generated", "real": "Real"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ]
)


def load_model(checkpoint_path: str = CHECKPOINT_PATH) -> nn.Module:
    """Build a ResNet-18 with a 2-class head and load fine-tuned weights."""
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

    state_dict = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()
    return model


@torch.inference_mode()
def predict(model: nn.Module, image: Image.Image) -> dict:
    """Run inference on a PIL image, returning {display_label: probability}."""
    image = image.convert("RGB")
    tensor = _transform(image).unsqueeze(0).to(DEVICE)

    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]

    return {
        DISPLAY_NAMES[CLASS_NAMES[i]]: float(probs[i])
        for i in range(len(CLASS_NAMES))
    }

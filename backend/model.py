"""Model load + single-image prediction. Pure inference, no web framework."""

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.models import EfficientNet_B0_Weights

from backend.calibration import load_temperature
from backend.labels import display_name, malignancy_for

# If top-1 is below this, return low_confidence=True instead of pretending.
LOW_CONFIDENCE_FLOOR = 0.40

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_model(
    model_path: Path,
    calibrate: bool = True,
    low_confidence_floor: float = LOW_CONFIDENCE_FLOOR,
) -> dict[str, Any]:
    """Load the checkpoint once at startup. Returns everything predict_top3 needs.

    calibration.json was fit on the HAM10000 model only, so other models pass calibrate=False.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[model] loading {model_path} on {device}")

    # weights_only=False because the checkpoint carries the classes list and full_names
    # dict alongside tensors - torch >= 2.6 defaults to True, which rejects those.
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    full_names = ckpt.get("full_names")   # the Fitzpatrick17k checkpoint doesn't store these
    img_size = ckpt.get("img_size", 224)

    model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    preprocess = transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    temperature = load_temperature() if calibrate else 1.0
    print(f"[model] ready - {len(classes)} classes, temperature={temperature}")
    return {
        "model": model,
        "device": device,
        "classes": classes,
        "full_names": full_names,
        "preprocess": preprocess,
        "temperature": temperature,
        "low_confidence_floor": low_confidence_floor,
    }


def predict_top3(bundle: dict[str, Any], image: Image.Image) -> dict[str, Any]:
    """Run inference and shape the response the frontend wants."""
    x = bundle["preprocess"](image.convert("RGB")).unsqueeze(0).to(bundle["device"])
    with torch.no_grad():
        logits = bundle["model"](x)
        # Temperature scaling: divide logits by T before softmax for calibrated probabilities.
        # T=1.0 is a no-op (identical to uncalibrated behavior).
        logits = logits / bundle.get("temperature", 1.0)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    top_idx = probs.argsort()[::-1][:3]
    classes = bundle["classes"]
    full_names = bundle["full_names"]
    top1_prob = float(probs[top_idx[0]])
    floor = bundle["low_confidence_floor"]

    top_3 = [
        {
            "code": classes[i],
            "name": display_name(classes[i], full_names),
            "malignancy": malignancy_for(classes[i]),
            "probability": float(probs[i]),
        }
        for i in top_idx
    ]

    return {
        "top_3": top_3,
        "low_confidence": top1_prob < floor,
        "low_confidence_threshold": floor,
    }

# resnet_utils.py
"""
Reusable ResNet-18 utilities:
  - load_resnet18:      load pretrained ImageNet weights or a local checkpoint
  - make_layer_trainable: freeze all, unfreeze one of layer2/3/4
  - extract_features:   extract layer2/3/4 features for a single image
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision import transforms
from PIL import Image
from pathlib import Path

__all__ = ["load_resnet18", "make_layer_trainable", "extract_features"]

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]

_PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])


def load_resnet18(pretrained: bool = False, path: str = "r18s.pt", device: str = "cpu"):
    """
    Load a ResNet-18 without touching its FC layer.

    - pretrained=True  -> ImageNet weights
    - pretrained=False -> load a local checkpoint from `path`
                          (accepts a raw state_dict or a dict with a "model" key)

    Returns the model on `device`.
    """
    if pretrained:
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    else:
        if path is None:
            raise ValueError("pretrained=False requires a checkpoint path")
        ckpt = torch.load(path, map_location=device)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model = resnet18(weights=None)
        model.load_state_dict(state)
    return model.to(device)


def make_layer_trainable(model: nn.Module, layer: int) -> nn.Module:
    """
    Freeze everything, then unfreeze only the requested layer block
    (layer2, layer3, or layer4). The FC head is kept frozen.

    Frozen BatchNorm2d layers are switched to eval() so running stats
    are not updated; the unfrozen layer's BN layers stay in train().
    """
    if layer not in (2, 3, 4):
        raise ValueError("layer must be 2, 3, or 4")

    for p in model.parameters():
        p.requires_grad = False

    target = getattr(model, f"layer{layer}")
    for p in target.parameters():
        p.requires_grad = True

    # FC head stays frozen
    for p in model.fc.parameters():
        p.requires_grad = False

    for name, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            if name.startswith(f"layer{layer}."):
                m.train()
            else:
                m.eval()

    return model


# @torch.no_grad()
# def extract_features(model: nn.Module, image, device: str = "cpu"):
#     """
#     Extract layer2, layer3, layer4 features for a single image.

#     `image` may be a path (str/Path) or a PIL.Image.
#     Returns (layer2, layer3, layer4) tensors of shape [1, C, H, W].
#     """
#     extractor = create_feature_extractor(
#         model,
#         return_nodes={"layer2": "layer2", "layer3": "layer3", "layer4": "layer4"},
#     ).to(device).eval()

#     if isinstance(image, (str, Path)):
#         with Image.open(image) as im:
#             img = im.convert("RGB")
#     else:
#         img = image.convert("RGB")

#     x = _PREPROCESS(img).unsqueeze(0).to(device)
#     return extractor(x)
#     feats = extractor(x)
#     return feats["layer2"], feats["layer3"], feats["layer4"]


def extract_features(model, image, device="cpu", grad=False, extractor=None):
    """
    Returns dict {"layer2": t, "layer3": t, "layer4": t} of shape [1, C, H, W].
    If grad=True, gradients flow back into `model`.
    """
    if extractor is None:
        extractor = create_feature_extractor(
            model,
            return_nodes={"layer2": "layer2", "layer3": "layer3", "layer4": "layer4"},
        ).to(device)
        if not grad:
            extractor.eval()
            
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            img = im.convert("RGB")
    else:
        img = image.convert("RGB")
    x = _PREPROCESS(img).unsqueeze(0).to(device)

    if grad:
        return extractor(x)
    else:
        with torch.no_grad():
            return extractor(x)
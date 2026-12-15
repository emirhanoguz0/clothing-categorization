"""Pretrained EfficientNet-B0 / DINOv2 ViT-S/14 backbones with an 18-code class-structure head.

Weights are fetched only when a real run asks for `pretrained=True` (torchvision / torch.hub cache),
or loaded from explicit local files. Resume builds the backbone without pretrained weights and
restores the full state from the checkpoint.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

MODEL_NAMES = ("efficientnet_b0", "dinov2_vits14")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
INPUT_SIZE = 224
MLP_HIDDEN = 512  # multiple of 14 for ViT-S/14


class GarmentClassifier(nn.Module):
    def __init__(self, model_name: str, backbone: nn.Module, feature_dim: int, num_classes: int,
                 active_indices, dropout: float = 0.2, head: str = "linear"):
        super().__init__()
        self.model_name = model_name
        self.backbone = backbone
        self.feature_dim = feature_dim
        if head == "linear":
            self.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(feature_dim, num_classes))
        elif head == "mlp" and model_name == "efficientnet_b0":  # B03 checkpoint layout
            self.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(feature_dim, 256),
                                      nn.ReLU(), nn.Linear(256, num_classes))
        elif head == "mlp":  # C03 ablation: one hidden layer, same dropout
            self.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(feature_dim, MLP_HIDDEN), nn.GELU(),
                                      nn.Dropout(p=dropout), nn.Linear(MLP_HIDDEN, num_classes))
        else:
            raise ValueError(f"Unknown head {head!r}; expected linear or mlp")
        mask = torch.zeros(num_classes, dtype=torch.bool)
        mask[list(active_indices)] = True
        if not mask.any():
            raise ValueError("At least one active class is required")
        self.register_buffer("active_mask", mask, persistent=True)

    @property
    def active_indices(self) -> torch.Tensor:
        return torch.nonzero(self.active_mask, as_tuple=False).flatten()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Raw logits over all classes (inactive columns are not trained)."""
        return self.head(self.backbone(pixels))

    def train(self, mode: bool = True):
        super().train(mode)
        # A linear probe must freeze buffers and stochastic layers as well as weights.
        if not any(p.requires_grad for p in self.backbone.parameters()):
            self.backbone.eval()
        return self

    @torch.no_grad()
    def masked_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.float().masked_fill(~self.active_mask, float("-inf"))

    def backbone_parameters(self):
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_parameters(self):
        return list(self.head.parameters())


def _efficientnet_b0(pretrained: bool, weights_path: Path | None):
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
    if weights_path is not None:
        model = efficientnet_b0(weights=None)
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        source = {"kind": "local-state-dict", "path": str(weights_path)}
    elif pretrained:
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        model = efficientnet_b0(weights=weights)  # downloads to the torch hub cache on first use
        source = {"kind": "torchvision", "weights": str(weights)}
    else:
        model = efficientnet_b0(weights=None)
        source = {"kind": "random-init-or-checkpoint"}
    model.classifier = nn.Identity()
    return model, 1280, source


def _dinov2_vits14(pretrained: bool, weights_path: Path | None, repo_dir: Path | None):
    if repo_dir is not None:
        backbone = torch.hub.load(str(repo_dir), "dinov2_vits14", source="local", pretrained=False)
        source = {"kind": "local-hub-repo", "repo": str(repo_dir)}
    else:
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False,
                                  trust_repo=True, skip_validation=True)
        source = {"kind": "torch-hub", "repo": "facebookresearch/dinov2"}
    if weights_path is not None:
        backbone.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
        source["weights"] = str(weights_path)
    elif pretrained:
        url = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
        state = torch.hub.load_state_dict_from_url(url, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state, strict=True)
        source["weights"] = url
    else:
        source["weights"] = "random-init-or-checkpoint"
    return backbone, int(backbone.embed_dim), source


def configure_trainable(model: GarmentClassifier, freeze: str) -> dict:
    """freeze: 'none' (full fine-tune), 'all' (linear probe) or 'last-N' (only last N blocks/stages + norm)."""
    backbone = model.backbone
    if freeze == "none":
        backbone.requires_grad_(True)
    elif freeze == "all":
        backbone.requires_grad_(False)
    elif freeze.startswith("last-"):
        n = int(freeze.split("-", 1)[1])
        backbone.requires_grad_(False)
        if hasattr(backbone, "blocks"):  # DINOv2 ViT
            units = list(backbone.blocks)
            tail = [backbone.norm] if hasattr(backbone, "norm") else []
        else:  # torchvision EfficientNet: features[0..8]
            units = list(backbone.features)
            tail = []
        for unit in units[max(0, len(units) - n):] + tail:
            unit.requires_grad_(True)
    else:
        raise ValueError(f"Unknown freeze mode {freeze!r}")
    total = sum(p.numel() for p in backbone.parameters())
    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    return {"freeze": freeze, "backbone_params": total, "backbone_trainable_params": trainable}


def build_classifier(model_name: str, num_classes: int, active_indices, *, pretrained: bool,
                     weights_path=None, dinov2_repo=None, dropout: float = 0.2, backbone=None, feature_dim=None,
                     head: str = "linear"):
    """`backbone`/`feature_dim` let tests inject a tiny module without any download."""
    if backbone is not None:
        source = {"kind": "injected"}
    elif model_name == "efficientnet_b0":
        backbone, feature_dim, source = _efficientnet_b0(pretrained, Path(weights_path) if weights_path else None)
    elif model_name == "dinov2_vits14":
        backbone, feature_dim, source = _dinov2_vits14(
            pretrained, Path(weights_path) if weights_path else None, Path(dinov2_repo) if dinov2_repo else None)
    else:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {MODEL_NAMES}")
    model = GarmentClassifier(model_name, backbone, feature_dim, num_classes, active_indices, dropout, head)
    return model, source


def build_transforms(augment: str, size: int = INPUT_SIZE):
    from torchvision import transforms as T
    normalize = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    eval_tf = T.Compose([T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR)] + normalize)
    if augment == "none":
        return eval_tf, eval_tf
    if augment != "light":
        raise ValueError(f"Unknown augment {augment!r}")
    train_tf = T.Compose([
        T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.75, 1.333),
                            interpolation=T.InterpolationMode.BILINEAR),
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.2, 0.2, 0.1),
    ] + normalize)
    return train_tf, eval_tf

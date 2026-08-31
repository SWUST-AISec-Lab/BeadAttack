from collections.abc import Iterator, Sequence

import timm
import torch
from torch import nn
from torchvision import models as tv_models
from torchvision import transforms

MODEL_SPECS = (
    ("Res50", "resnet50"),
    ("Dense121", "densenet121"),
    ("Mob-v2", "mobilenet_v2"),
    ("ConvN-T", "convnext_tiny"),
    ("ViT-B", "vit_base_patch16_224"),
    ("Swin-T", "swin_tiny_patch4_window7_224"),
    ("Vis-S", "visformer_small"),
    ("Mixer-B", "mixer_b16_224"),
    ("Pool-S24", "poolformer_s24"),
)

TORCHVISION_MODELS = {
    "resnet50",
    "densenet121",
    "mobilenet_v2",
    "convnext_tiny",
}


class PreprocessingModel(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        resize: int,
        mean: Sequence[float],
        std: Sequence[float],
    ) -> None:
        super().__init__()
        self.resize = transforms.Resize(resize)
        self.normalize = transforms.Normalize(mean, std)
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(self.normalize(self.resize(images)))


def _load_raw_model(name: str) -> nn.Module:
    try:
        if name in TORCHVISION_MODELS:
            return tv_models.__dict__[name](weights="DEFAULT")
        if name in timm.list_models():
            return timm.create_model(name, pretrained=True)
    except Exception as error:
        raise RuntimeError(
            f"Could not load pretrained weights for {name!r}. Allow "
            "TorchVision and timm to download their official checkpoints."
        ) from error
    raise ValueError(f"Unsupported model: {name}")


def load_model(name: str, device: torch.device) -> nn.Module:
    model = _load_raw_model(name).eval()
    if hasattr(model, "default_cfg"):
        mean = model.default_cfg["mean"]
        std = model.default_cfg["std"]
    else:
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
    wrapped = PreprocessingModel(model, 224, mean, std).to(device).eval()
    wrapped.requires_grad_(False)
    return wrapped


def iter_models(
    device: torch.device,
    selected: set[str] | None = None,
) -> Iterator[tuple[str, str, nn.Module]]:
    known = {display for display, _ in MODEL_SPECS}
    if selected is not None and not selected <= known:
        raise ValueError(f"Unknown models: {sorted(selected - known)}")
    for display, identifier in MODEL_SPECS:
        if selected is None or display in selected:
            yield display, identifier, load_model(identifier, device)

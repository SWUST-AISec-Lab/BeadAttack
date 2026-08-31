import random
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.transforms import functional as transform_functional

from .models import load_model


TensorTransform = Callable[[torch.Tensor], torch.Tensor]


def identity(images: torch.Tensor) -> torch.Tensor:
    return images


def vertical_flip(images: torch.Tensor) -> torch.Tensor:
    return images.flip(dims=(2,))


def horizontal_flip(images: torch.Tensor) -> torch.Tensor:
    return images.flip(dims=(3,))


def vertical_shift(images: torch.Tensor) -> torch.Tensor:
    step = np.random.randint(0, images.shape[2], dtype=np.int32)
    return images.roll(int(step), dims=2)


def horizontal_shift(images: torch.Tensor) -> torch.Tensor:
    step = np.random.randint(0, images.shape[3], dtype=np.int32)
    return images.roll(int(step), dims=3)


class Scaling:
    def __init__(self, scale: float) -> None:
        self.scale = scale

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return images / self.scale


class Rotation:
    def __init__(self, angle: float) -> None:
        self.angle = angle

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        return transform_functional.rotate(images, self.angle)


class InputDiversity:
    def __init__(self, resize_rate: float) -> None:
        self.resize_rate = resize_rate

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        height, width = images.shape[-2:]
        target_height = int(height * self.resize_rate)
        target_width = int(width * self.resize_rate)
        if target_height == height and target_width == width:
            return images
        scale = float(torch.empty(1).uniform_(1.0, self.resize_rate).item())
        random_height = min(target_height, max(height, int(height * scale)))
        random_width = min(target_width, max(width, int(width * scale)))
        rescaled = F.interpolate(
            images,
            size=(random_height, random_width),
            mode="bilinear",
            align_corners=False,
        )
        remaining_height = target_height - random_height
        remaining_width = target_width - random_width
        top = (
            int(torch.randint(0, remaining_height + 1, size=(1,)).item())
            if remaining_height
            else 0
        )
        left = (
            int(torch.randint(0, remaining_width + 1, size=(1,)).item())
            if remaining_width
            else 0
        )
        padded = F.pad(
            rescaled,
            (
                left,
                remaining_width - left,
                top,
                remaining_height - top,
            ),
            value=0,
        )
        return F.interpolate(
            padded,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )


class BeadAttack:
    def __init__(
        self,
        model_name: str = "resnet50",
        epsilon: float = 16 / 255,
        iterations: int = 10,
        decay: float = 1.0,
        intra_views: int = 5,
        inter_views: int = 5,
        grid_size: int = 14,
        sample_levels: Sequence[int] = (2, 3, 4),
        device: torch.device | None = None,
    ) -> None:
        if iterations <= 0:
            raise ValueError("iterations must be positive")
        if intra_views < 0 or inter_views < 0:
            raise ValueError("intra_views and inter_views cannot be negative")
        if grid_size <= 0:
            raise ValueError("grid_size must be positive")
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = load_model(model_name, self.device)
        self.loss = nn.CrossEntropyLoss()
        self.epsilon = epsilon
        self.iterations = iterations
        self.alpha = epsilon / iterations
        self.decay = decay
        self.intra_views = intra_views
        self.inter_views = inter_views
        self.grid_size = grid_size
        self.sample_levels = tuple(sample_levels)
        self.basic_transforms: list[TensorTransform] = [
            identity,
            vertical_flip,
            horizontal_flip,
            vertical_shift,
            horizontal_shift,
            *[
                Rotation(angle)
                for angle in (5, -5, 15, -15, 45, -45, 90, -90, 180)
            ],
            *[Scaling(scale) for scale in range(2, 9)],
            *[InputDiversity(rate) for rate in np.arange(1.1, 3.0, 0.2)],
        ]

    def _init_delta(self, images: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(images, device=self.device, requires_grad=True)

    def _split_beads(
        self,
        images: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        batch, channels, height, width = images.shape
        pad_height = (-height) % self.grid_size
        pad_width = (-width) % self.grid_size
        padded = F.pad(images, (0, pad_width, 0, pad_height), mode="replicate")
        bead_height = padded.shape[2] // self.grid_size
        bead_width = padded.shape[3] // self.grid_size
        beads = padded.reshape(
            batch,
            channels,
            self.grid_size,
            bead_height,
            self.grid_size,
            bead_width,
        )
        beads = beads.permute(0, 2, 4, 1, 3, 5).contiguous()
        return beads, (height, width)

    def _merge_beads(
        self,
        beads: torch.Tensor,
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        batch, rows, columns, channels, bead_height, bead_width = beads.shape
        images = beads.permute(0, 3, 1, 4, 2, 5).reshape(
            batch,
            channels,
            rows * bead_height,
            columns * bead_width,
        )
        height, width = output_size
        return images[:, :, :height, :width]

    def _sample_intra_transforms(self) -> list[TensorTransform]:
        if self.intra_views == 0:
            return []
        candidates: list[TensorTransform] = []
        for level in self.sample_levels:
            for _ in range(len(self.basic_transforms)):
                operations = tuple(random.choices(self.basic_transforms, k=level))

                def composed(
                    images: torch.Tensor,
                    selected: tuple[TensorTransform, ...] = operations,
                ) -> torch.Tensor:
                    for operation in selected:
                        images = operation(images)
                    return images

                candidates.append(composed)
        if self.intra_views > len(candidates):
            raise ValueError("intra_views exceeds the transformation pool")
        return random.sample(candidates, self.intra_views)

    def _intra_bead_view(
        self,
        images: torch.Tensor,
        transform: TensorTransform,
    ) -> torch.Tensor:
        beads, output_size = self._split_beads(images)
        shape = beads.shape
        patches = beads.reshape(-1, shape[3], shape[4], shape[5])
        transformed = transform(patches)
        if transformed.shape != patches.shape:
            raise RuntimeError("an intra-bead transform changed the bead shape")
        return self._merge_beads(transformed.reshape(shape), output_size)

    def _sample_neighborhood_weights(
        self,
        images: torch.Tensor,
    ) -> torch.Tensor | None:
        if self.grid_size == 1:
            return None
        valid = images.new_ones(
            (1, self.grid_size, self.grid_size, 4, 1, 1, 1)
        )
        valid[:, 0, :, 0] = 0
        valid[:, -1, :, 1] = 0
        valid[:, :, 0, 2] = 0
        valid[:, :, -1, 3] = 0
        weights = torch.rand(
            (
                images.shape[0],
                self.grid_size,
                self.grid_size,
                4,
                1,
                1,
                1,
            ),
            device=images.device,
            dtype=images.dtype,
        )
        weights = weights * valid
        return weights / weights.sum(dim=3, keepdim=True)

    def _adjacent_bead_view(
        self,
        images: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.grid_size == 1:
            return images
        beads, output_size = self._split_beads(images)
        zero_row = torch.zeros_like(beads[:, :1])
        zero_column = torch.zeros_like(beads[:, :, :1])
        up = torch.cat((zero_row, beads[:, :-1]), dim=1)
        down = torch.cat((beads[:, 1:], zero_row), dim=1)
        left = torch.cat((zero_column, beads[:, :, :-1]), dim=2)
        right = torch.cat((beads[:, :, 1:], zero_column), dim=2)
        neighbors = torch.stack((up, down, left, right), dim=3)
        if weights is None:
            weights = self._sample_neighborhood_weights(images)
        if weights is None:
            return images
        neighborhood = (neighbors * weights).sum(dim=3)
        transformed = 0.5 * (beads + neighborhood)
        return self._merge_beads(transformed, output_size)

    def _sample_inter_bead_weights(
        self,
        images: torch.Tensor,
    ) -> list[torch.Tensor | None]:
        return [
            self._sample_neighborhood_weights(images)
            for _ in range(self.inter_views)
        ]

    def _gradient(
        self,
        transformed: torch.Tensor,
        labels: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        loss = self.loss(self.model(transformed), labels)
        return torch.autograd.grad(loss, delta)[0]

    def _grid_cells(self, gradient: torch.Tensor) -> torch.Tensor:
        normalized = gradient / (
            gradient.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12
        )
        return F.adaptive_avg_pool2d(
            normalized,
            (self.grid_size, self.grid_size),
        )

    def _aggregate(self, gradients: list[torch.Tensor]) -> torch.Tensor:
        gradient_sum = torch.stack(gradients).sum(dim=0)
        cells = [self._grid_cells(gradient) for gradient in gradients]
        cell_sum = torch.stack(cells).sum(dim=0)
        cell_l1_sum = torch.stack(
            [cell.abs().sum(dim=1, keepdim=True) for cell in cells]
        ).sum(dim=0)
        count = len(gradients)
        consensus = (cell_sum / count).abs().sum(dim=1, keepdim=True) / (
            cell_l1_sum / count + 1e-12
        )
        weights = 1.0 + consensus.clamp(0.0, 1.0)
        weights = weights / weights.mean(dim=(2, 3), keepdim=True)
        weight_map = F.interpolate(
            weights,
            size=gradients[0].shape[-2:],
            mode="nearest",
        )
        return (gradient_sum / count) * weight_map

    def _update(
        self,
        delta: torch.Tensor,
        images: torch.Tensor,
        momentum: torch.Tensor,
    ) -> torch.Tensor:
        delta = torch.clamp(
            delta + self.alpha * momentum.sign(),
            -self.epsilon,
            self.epsilon,
        )
        return (
            torch.clamp(delta, -images, 1.0 - images)
            .detach()
            .requires_grad_(True)
        )

    def __call__(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        images = images.detach().to(self.device)
        labels = labels.detach().to(self.device)
        if self.grid_size > min(images.shape[-2:]):
            raise ValueError("grid_size cannot exceed the image resolution")
        delta = self._init_delta(images)
        momentum = torch.zeros_like(delta)
        for _ in range(self.iterations):
            gradients = [self._gradient(images + delta, labels, delta)]
            if self.inter_views == 0:
                for transform in self._sample_intra_transforms():
                    transformed = self._intra_bead_view(images + delta, transform)
                    gradients.append(self._gradient(transformed, labels, delta))
            neighborhood_weights = self._sample_inter_bead_weights(images)
            for weights in neighborhood_weights:
                if self.intra_views == 0:
                    neighborhood = self._adjacent_bead_view(
                        images + delta,
                        weights,
                    )
                    gradients.append(self._gradient(neighborhood, labels, delta))
                    continue
                for transform in self._sample_intra_transforms():
                    neighborhood = self._adjacent_bead_view(
                        images + delta,
                        weights,
                    )
                    transformed = self._intra_bead_view(neighborhood, transform)
                    gradients.append(self._gradient(transformed, labels, delta))
            aggregated = self._aggregate(gradients)
            normalized = aggregated / (
                aggregated.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12
            )
            momentum = self.decay * momentum + normalized
            delta = self._update(delta, images, momentum)
        return delta.detach()

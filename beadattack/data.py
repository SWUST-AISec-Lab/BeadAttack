import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_labels(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1000 or not {"filename", "label"} <= set(rows[0]):
        raise ValueError(f"Expected 1,000 filename/label rows in {path}")
    filenames = [row["filename"] for row in rows]
    if len(filenames) != len(set(filenames)):
        raise ValueError(f"Duplicate filenames in {path}")
    return rows


class ImageDataset(Dataset):
    def __init__(self, image_dir: Path, labels: Path) -> None:
        self.image_dir = image_dir
        self.rows = load_labels(labels)
        missing = [
            row["filename"]
            for row in self.rows
            if not (image_dir / row["filename"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images are missing from {image_dir}; "
                f"first missing file: {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows[index]
        path = self.image_dir / row["filename"]
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1)
        return tensor, int(row["label"]), row["filename"]


def save_images(
    output_dir: Path,
    images: torch.Tensor,
    filenames: list[str] | tuple[str, ...],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = (
        np.rint(images.detach().permute(0, 2, 3, 1).cpu().numpy() * 255.0)
        .clip(0, 255)
        .astype(np.uint8)
    )
    for filename, array in zip(filenames, arrays, strict=True):
        Image.fromarray(array).save(output_dir / filename, format="PNG")

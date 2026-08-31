import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from beadattack.data import ImageDataset, load_labels
from beadattack.models import MODEL_SPECS, iter_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the Res50-source adversarial examples."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated Table 1 display names.",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def validate_data(root: Path) -> None:
    labels = load_labels(root / "labels.csv")
    clean_dir = root / "clean"
    adversarial_dir = root / "adversarial" / "resnet50"
    expected = {row["filename"] for row in labels}
    for directory in (clean_dir, adversarial_dir):
        actual = {path.name for path in directory.glob("*.png")}
        if actual != expected:
            raise ValueError(f"Image coverage does not match labels.csv: {directory}")
    maximum = 0
    for row in labels:
        filename = row["filename"]
        with Image.open(clean_dir / filename) as image:
            clean = np.asarray(image.convert("RGB"), dtype=np.int16)
        with Image.open(adversarial_dir / filename) as image:
            if image.format != "PNG":
                raise ValueError(f"Expected a PNG image: {adversarial_dir / filename}")
            adversarial = np.asarray(image.convert("RGB"), dtype=np.int16)
        if clean.shape != (224, 224, 3) or adversarial.shape != clean.shape:
            raise ValueError(f"Unexpected image shape: {filename}")
        maximum = max(maximum, int(np.abs(adversarial - clean).max()))
    if maximum > 16:
        raise ValueError(f"L-infinity budget exceeded: {maximum}/255")
    print(f"Validated 1,000 image pairs; maximum pixel change: {maximum}/255")


def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    correct = total = 0
    with torch.inference_mode():
        for images, labels, _ in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            correct += int((predictions == labels).sum().item())
            total += labels.numel()
    if total != 1000:
        raise ValueError(f"Expected 1,000 images, evaluated {total}")
    return 100.0 * (1.0 - correct / total)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    validate_data(args.data_root)
    dataset = ImageDataset(
        args.data_root / "adversarial" / "resnet50",
        args.data_root / "labels.csv",
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    selected = {item.strip() for item in args.models.split(",") if item.strip()} or None
    results: dict[str, float] = {}
    identifiers = dict(MODEL_SPECS)
    for display, _, model in iter_models(device, selected):
        asr = evaluate_model(model, loader, device)
        results[display] = asr
        print(f"{display}: {asr:.1f}%")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    black_box = [value for name, value in results.items() if name != "Res50"]
    if selected is None:
        average = sum(black_box) / len(black_box)
        print(f"Avg.: {average:.1f}%")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("Model", "Identifier", "ASR"))
            for display, value in results.items():
                writer.writerow((display, identifiers[display], f"{value:.1f}"))
            if selected is None:
                writer.writerow(("Avg.", "eight black-box models", f"{average:.1f}"))


if __name__ == "__main__":
    main()

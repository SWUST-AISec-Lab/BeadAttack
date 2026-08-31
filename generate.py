import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from beadattack import BeadAttack
from beadattack.data import ImageDataset, save_images


SOURCE_MODELS = {
    "Res50": ("resnet50", "resnet50"),
    "ViT-B": ("vit_base_patch16_224", "vit_b"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate BeadAttack adversarial examples."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--source-model",
        choices=SOURCE_MODELS,
        default="Res50",
    )
    parser.add_argument(
        "--output",
        type=Path,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--grid-size", type=int, default=14, help="Grid size G.")
    parser.add_argument(
        "--intra-views",
        type=int,
        default=5,
        help="Number of intra-bead views T.",
    )
    parser.add_argument(
        "--inter-views",
        type=int,
        default=5,
        help="Number of inter-bead views N.",
    )
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_name, output_name = SOURCE_MODELS[args.source_model]
    output = args.output or args.data_root / "adversarial" / output_name
    if not torch.cuda.is_available():
        raise RuntimeError("Generating adversarial examples requires a CUDA GPU")
    if args.num_shards <= 0 or not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Require num_shards > 0 and 0 <= shard_id < num_shards")

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    dataset = ImageDataset(
        args.data_root / "clean",
        args.data_root / "labels.csv",
    )
    indices = list(range(args.shard_id, len(dataset), args.num_shards))
    if args.skip_existing:
        indices = [
            index
            for index in indices
            if not (output / dataset.rows[index]["filename"]).is_file()
        ]
    loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    attacker = BeadAttack(
        model_name=model_name,
        epsilon=16 / 255,
        iterations=10,
        decay=1.0,
        intra_views=args.intra_views,
        inter_views=args.inter_views,
        grid_size=args.grid_size,
        device=torch.device("cuda"),
    )

    progress = tqdm(loader, desc=f"BeadAttack ({args.source_model})")
    for images, labels, filenames in progress:
        perturbation = attacker(images, labels)
        save_images(output, images + perturbation.cpu(), filenames)


if __name__ == "__main__":
    main()

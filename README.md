# BeadAttack

**Enhancing Adversarial Transferability via Fuse-Bead Pattern Modeling。**

BeadAttack divides each input into fixed fuse-bead regions. It applies
neighborhood transformations across adjacent bead regions and then applies input
transformations inside each neighborhood view. The gradients from these views
are aligned on the same grid and aggregated according to their local agreement.

## Dataset

The `data` directory contains the 1,000 ImageNet-compatible images used in the
paper, their labels, and the adversarial examples generated with Res50 as the
source model.

```text
data/
├── clean/                       # 1.png to 1000.png
├── adversarial/resnet50/        # 1.png to 1000.png
└── labels.csv
```

## Environment

The experiments use Python 3.10, PyTorch 2.11.0, TorchVision 0.26.0, timm
1.0.26, NumPy, Pillow, and tqdm. Install the required packages with

```bash
pip install torch==2.11.0 torchvision==0.26.0 timm==1.0.26 numpy pillow tqdm
```

Pretrained model weights are not included. TorchVision and timm download their
official weights when a model is first used.

## Evaluate Adversarial Examples

Run the following command to evaluate the Res50-source adversarial examples on
the nine models in Table 1.

```bash
python evaluate.py
```

`Avg.` is the mean ASR over the eight black-box models and excludes the Res50
source model. Evaluation runs on either CPU or CUDA. CUDA is recommended for
faster evaluation.

## Generate Adversarial Examples

Run BeadAttack with Res50 as the source model using

```bash
python generate.py --batch-size 8
```

Generate with ViT-B as the source model using

```bash
python generate.py --source-model ViT-B --batch-size 8
```

The default output directories are `data/adversarial/resnet50` and
`data/adversarial/vit_b`, respectively. Use `--output` to select another path.

The paper setting uses `G=14`, `T=5`, `N=5`, 10 iterations, a maximum
perturbation of `16/255`, a step size of `1.6/255`, and a momentum decay factor
of `1.0`. These values are the defaults in `generate.py`.

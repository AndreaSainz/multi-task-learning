# Multi-task CT inverse problems

Research code for studying how image reconstruction and downstream tasks can
inform each other in a computed tomography (CT) inverse problem.

The repository contains code to generate synthetic CT measurements from
MNIST-family images, reconstruct images from those measurements, and explore
digit classification and object localisation.

> **Research software in active development.** Experiment APIs and pipelines
> may change. Review the relevant configuration before running an experiment.

## Research problem

A small grayscale image is placed on a larger canvas to create a phantom.
The CT forward operator projects the phantom into a sinogram, from which the
image is reconstructed.

The project explores how image reconstruction interacts with two downstream
tasks:

- **Digit classification:** identifying the image class.
- **Localisation:** estimating the image position on the canvas.

The longer-term goal is to use task information to improve reconstruction and
to use reconstructed images to improve task estimates.

## Experiment overview

<a href="docs/images/mnist-phantom-sinogram-example.png">
  <img
    src="docs/images/mnist-phantom-sinogram-example.png"
    alt="An MNIST digit placed on a phantom and projected to generate a sinogram"
    width="100%"
  >
</a>

<a href="docs/images/reconstruction-and-downstream-tasks.png">
  <img
    src="docs/images/reconstruction-and-downstream-tasks.png"
    alt="CT reconstruction followed by digit classification and localisation"
    width="100%"
  >
</a>

Experiments include cases where task values are known and cases where they
must be estimated. Their optimisation strategies are still under development.

## Repository layout

```text
.
├── docs/                    # Figures used in the documentation
├── experiments/
│   ├── datasets/             # Utilities for experiment-specific datasets
│   ├── pipelines/            # Research pipelines for reconstruction and task
│   │                         # estimation, including specialised variants
│   └── results_scripts/      # Result comparison, analysis and plotting
├── src/multitask_ct/
│   ├── ct/                   # CT operators and SIRT reconstruction
│   ├── data/                 # Dataset generation, configuration and loading
│   ├── models/               # Classifiers, denoisers and image-prior models
│   ├── pipelines/            # Reusable pipeline components
│   ├── reconstruction/       # Reconstruction methods, including DPS
│   ├── training/             # Model training utilities
│   └── utils/                 # Image, gradient, metric and experiment utilities
├── tests/                    # Tests for package components
├── LICENSE
├── pyproject.toml            # Package metadata and dependencies
└── README.md
```

## Data generation

The dataset code supports MNIST and Fashion-MNIST. It places source images on
a larger phantom canvas and simulates CT measurements with Poisson and
additive Gaussian sinogram noise.

Each sample includes the source image, noisy sinogram, ground-truth phantom,
class label and centre. Optional fields depend on the dataset configuration.
The first use of a torchvision dataset may download its data; use `max_len` to
limit the number of samples while exploring the pipeline.

## Installation

Python 3.10 or later is required. From the repository root, install the package
and its dependencies:

```bash
pip install -e .
```

To install the test dependency as well:

```bash
pip install -e ".[test]"
```

The project uses PyTorch, torchvision and TomoSipo, among other packages.
Choose a PyTorch installation compatible with your hardware and environment.

## Quick start

```python
import numpy as np

from multitask_ct.ct.operators import ct_operator
from multitask_ct.data.config import DatasetConfig, LoaderConfig
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.loading import create_data_loaders


operator = ct_operator(
    H=100,
    W=100,
    angle_range=(0.0, np.pi),
    num_angles=60,
    geometry="parallel",
)

dataset = create_ct_dataset(
    operator,
    DatasetConfig(
        dataset_name="mnist",
        split="train",
        dimension=(100, 100),
        num_angles=60,
        sinogram_noise_std=0.1,
        i_0=10**5,
        max_len=1000,
        device="cpu",
    ),
)

loader = create_data_loaders(
    dataset,
    LoaderConfig(
        batch_size=4,
        sample_count=32,
        seed=42,
        shuffle=False,
    ),
)

batch = next(iter(loader))
print(batch.keys())
print("Noisy sinogram:", batch["noisy_sinogram"].shape)
print("Labels:", batch["label"])
print("Centres:", batch["centre"])
```

`DatasetConfig` defaults to `cuda`; the example uses `cpu` so it does not
require a CUDA device. Tensor shapes depend on the operator and configuration.
Inspect a batch before passing it to a model or reconstruction method.

## Running experiments

Research scripts are stored in `experiments/pipelines/`. They combine dataset,
acquisition, model and reconstruction settings for specific studies. Some are
specific to past experiments rather than general command-line programs.
Review paths, checkpoints, device settings and dataset sizes before running
them.

## Tests

Run the test suite from the repository root:

```bash
pytest -q
```

## Reproducibility

Record the dataset and split, phantom dimensions, acquisition geometry, noise
settings, model and checkpoint, reconstruction settings, random seed, device
and software versions alongside each result.

A fixed seed helps reproduce random choices, but complete reproducibility can
also depend on PyTorch, CUDA, TomoSipo and the hardware environment.

## Current limitations

- This is research code, not a stable general-purpose CT library.
- Package and experiment APIs may change.
- Reconstruction and joint task-estimation methods are research components;
  inspect their current implementation before relying on them for a study.
- Checkpoints and experiment outputs are not included in the repository.
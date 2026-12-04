# Multi-task CT inverse problems

Research code for studying how image reconstruction and downstream tasks can
inform each other in a computed tomography (CT) inverse problem.

The repository contains tools to create synthetic CT measurements from
MNIST-family images, reconstruct images from those measurements, and investigate
the related tasks of digit recognition and object localisation.

> **Research software in active development.** APIs, pipelines and the DPS
> implementation are evolving. Check the experiment code and configuration
> before using a pipeline for a new study.

## The research problem

The experiment starts with a small grayscale image, such as a handwritten
digit. The image is placed at a known or unknown location on a larger phantom.
For the main experiment, this phantom is a **100 × 100 image**.

A CT forward operator turns the phantom into a sinogram. The reconstruction
problem is to recover the image from this sinogram, which may contain noise and
may be based on a limited number of projection angles.

The reconstruction is connected to two additional tasks:

- **Digit recognition:** which class does the reconstructed object belong to?
- **Localisation:** where is the object located in the larger image?

The central question is whether information from these tasks can improve the
reconstruction, and whether a better reconstruction can in turn improve the
task estimates.

## Experiment overview

### How the synthetic phantom is made

<a href="docs/images/mnist-phantom-sinogram-example.png">
  <img
    src="docs/images/mnist-phantom-sinogram-example.png"
    alt="One MNIST digit placed on a phantom and projected to generate a sinogram"
    width="100%"
  >
</a>

A source image is embedded in a larger canvas, and its centre and class label
are recorded as ground-truth task values. The CT operator projects the resulting
phantom to produce the measurement used by the reconstruction pipeline.

### Experiment workflow

<a href="docs/images/reconstruction-and-downstream-tasks.png">
  <img
    src="docs/images/reconstruction-and-downstream-tasks.png"
    alt="CT reconstruction followed by digit classification and localisation"
    width="100%"
  >
</a>


The study considers two related settings:

1. **Reconstruction with known task values.** The true digit class and centre are
   supplied to the method. This isolates the effect of image reconstruction
   and the image prior.
2. **Joint reconstruction and task estimation.** The digit class and centre
   are unknown. The reconstruction and task estimates can be updated in turns
   or coupled through an optimisation procedure.

The second setting is the longer-term goal. Its precise optimisation strategy
and the way task estimates condition the reconstruction are still being
developed.

## Image priors under investigation

The repository contains code and experiments for several ways of representing
image information:

- **Conditional diffusion models**, where the model is conditioned on a digit
  class.
- **Classifier and denoiser models**, which provide recognition and
  image-restoration components.
- **Normalising flows**, which model image densities.

These are alternative modelling approaches for experiments. They do not all
have the same interface or conditioning assumptions, and not every method is
currently integrated into every pipeline.

The existing MNIST diffusion model operates on digit-sized images and uses a
class condition. Extending the prior to full 100 × 100 phantoms or to
probability maps over possible centres is a possible research direction, not a
current assumption of the package.

## Repository layout

```text
src/multitask_ct/
├── ct/               # CT operators and SIRT reconstruction updates
├── data/             # MNIST/FashionMNIST CT datasets and data loaders
├── models/           # Classifiers, denoisers, diffusion and other models
├── pipelines/        # Reusable reconstruction and inverse-problem pipelines
├── reconstruction/   # Reconstruction algorithms, including DPS work
├── training/         # Model-training code
└── utils/            # Cropping, metrics, gradients and other utilities

experiments/
├── check_scripts/     # Small scripts used to inspect components
├── datasets/          # Experiment-specific dataset utilities
├── pipelines/         # Research experiment scripts
└── results_scripts/   # Analysis and plotting of experiment results
```

The `src/multitask_ct/` directory contains reusable package code. The
`experiments/` directory contains scripts that assemble package components for
specific studies and analyse their results.

## Data generation

`CTDataset` supports MNIST and FashionMNIST. A dataset configuration controls
the source split, phantom dimensions, CT noise, image noise, SIRT output and
other sample-generation settings.

The simulated sinogram noise combines a photon-counting model with additive
Gaussian detector noise. Dataset samples include the ground-truth image,
sinogram, class label and centre. Optional outputs, such as noisy source images
or SIRT reconstructions, depend on the dataset configuration.

To avoid downloading data while exploring the package, start with a small
`max_len`. The first use of a torchvision dataset may download its files.

## Installation

The project requires Python 3.10 or later.

From the repository root:

```bash
pip install -e .
```

The package uses PyTorch and TomoSipo for model and CT operations. Check that
their installation is compatible with the hardware and environment used for
the experiment.

## Quick start: create a small CT dataset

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
        sigma=0.1,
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
print("Sinogram batch:", batch["noisy_sinogram"].shape)
print("Labels:", batch["label"])
print("Centres:", batch["centre"])
```

The exact tensor shapes depend on the operator and dataset configuration.
Inspect a batch before passing it to a model or reconstruction function.

## Running experiments

Experiment scripts are currently kept under `experiments/pipelines/`. They
combine choices such as:

- CT geometry and acquisition settings;
- dataset and noise configuration;
- reconstruction method and initialisation;
- image prior or task model;
- whether digit and centre values are known or estimated;
- metrics and result-saving settings.

Some scripts are historical experiments rather than stable command-line
programs. Review the configuration at the top of a script before running it:
paths, checkpoints, device choices and dataset sizes may be specific to the
machine used for that experiment.

## Testing

Tests are being added for the package components, including CT updates, image
cropping, data selection, metrics, model output shapes and DPS steps.

Once the `tests/` directory is in place, run the suite from the repository
root:

```bash
pytest -q
```

Tests should use small synthetic inputs and mock operators where possible, so
that unit tests do not need to download MNIST or run a full CT experiment.

## Reproducibility

Record the experiment configuration alongside each result. At minimum, this
should include:

- dataset and split;
- phantom dimensions and source-image placement;
- projection geometry and number of angles;
- noise parameters;
- model and checkpoint;
- reconstruction settings and number of diffusion steps;
- random seeds, device and software versions.

A fixed seed helps reproduce random choices, but complete reproducibility can
also depend on PyTorch, CUDA, TomoSipo and the hardware environment.

## Current limitations

- This is research code, not a stable general-purpose CT library.
- The package and experiment APIs are being reorganised.
- The DPS sampler is under active development; inspect its current implementation
  before relying on it for an experiment.
- The full joint or bi-level reconstruction-and-task-estimation procedure is a
  research goal, and its interfaces are not yet final.
- Checkpoints and experiment outputs are not included in the repository.

## Contributing and changes

The code is intended to make the experiments understandable and reproducible.
When adding an experiment, keep its scientific choices visible in the pipeline
and move reusable operations into the package when they are shared by multiple
experiments.



# multi-task-learning

[![Architecture diagram of andreasainz/multi-task-learning](https://gitdiagram.com/andreasainz/multi-task-learning/diagram.png)](https://gitdiagram.com/andreasainz/multi-task-learning?utm_source=readme&utm_medium=picture)

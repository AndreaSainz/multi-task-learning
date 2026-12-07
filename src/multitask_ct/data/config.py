from dataclasses import dataclass
from typing import Literal
import numpy as np

DatasetName = Literal["mnist", "fashion_mnist"]
DatasetSplit = Literal["train", "test"]
CTGeometry = Literal["parallel", "fan", "cone"]

@dataclass(frozen=True)
class DatasetConfig:
    """Settings used to generate an MNIST-family CT dataset.

    ``dimension`` describes the padded image canvas as ``(height, width)``.
    ``angle_range`` and ``geometry`` describe the acquisition geometry used
    to construct the CT operator. The operator itself is passed separately
    to ``create_ct_dataset``.

    Parameters
    ----------
    dataset_name:
        Source image dataset: MNIST or Fashion-MNIST.
    split:
        Source split to load.
    dimension:
        Height and width of the padded phantom canvas.
    angle_range:
        Start and end CT acquisition angles, in radians.
    num_angles:
        Number of projection angles.
    geometry:
        CT acquisition geometry used to create the operator.
    sinogram_noise_std:
        Standard deviation of additive Gaussian sinogram noise.
    i_0:
        Incident photon count for the Poisson noise model.
    noisy_images:
        Whether to return an additional noisy source image.
    image_noise_std:
        Fixed image noise level or a range from which to sample it.
    sirt_images:
        Whether to return SIRT reconstructions in dataset samples.
    sirt_iterations:
        SIRT iteration count or iteration values/range to save.
    sirt_alpha:
        SIRT relaxation parameter.
    cut:
        Whether the source image may extend beyond the canvas.
    seed:
        Base seed for dataset sample generation.
    max_len:
        Optional maximum number of source examples.
    device:
        Device used for dataset and CT calculations.
    """

    dataset_name: DatasetName = "mnist"
    split: DatasetSplit = "train"

    dimension: tuple[int, int] = (100, 100)
    angle_range: tuple[float, float] = (0.0, np.pi)
    num_angles: int = 60
    geometry: CTGeometry = "parallel"

    sinogram_noise_std: float = 0.1
    i_0: float = 10**5

    noisy_images: bool = False
    image_noise_std: float | tuple[float, float] = 0.1

    sirt_images: bool = False
    sirt_iterations: int | list[int] | tuple[int, int] = 30
    sirt_alpha: float = 1 / (53.595951080322266**2)

    cut: bool = False
    seed: int = 29072000
    max_len: int | None = None
    device: str = "cuda"

    def __post_init__(self):
        """Check basic configuration values."""
        if self.dataset_name not in ("mnist", "fashion_mnist"):
            raise ValueError(
                "dataset_name must be 'mnist' or 'fashion_mnist'; "
                f"got {self.dataset_name!r}."
            )

        if self.split not in ("train", "test"):
            raise ValueError(
                f"split must be 'train' or 'test'; got {self.split!r}."
            )

        if len(self.dimension) != 2 or any(size <= 0 for size in self.dimension):
            raise ValueError(
                "dimension must contain two positive integers (H, W); "
                f"got {self.dimension!r}."
            )

        if self.num_angles <= 0:
            raise ValueError("num_angles must be positive.")

        if len(self.angle_range) != 2:
            raise ValueError(
                "angle_range must contain (start_angle, end_angle)."
            )

        if self.angle_range[0] == self.angle_range[1]:
            raise ValueError("angle_range start and end must differ.")

        if self.sinogram_noise_std < 0:
            raise ValueError("sinogram_noise_std must be non-negative.")

        if self.i_0 <= 0:
            raise ValueError("i_0 must be positive.")

        if self.sirt_alpha <= 0:
            raise ValueError("sirt_alpha must be positive.")


@dataclass(frozen=True)
class LoaderConfig:
    """Settings for selecting dataset samples and creating DataLoaders.

    Parameters
    ----------
    batch_size:
        Number of samples per batch.
    sample_count:
        Number of examples for the main loader. ``None`` uses all available
        examples, or the remainder after validation examples are selected.
    validation_count:
        Number of examples selected for validation from a training dataset.
    seed:
        Seed for stratified sampling and loader shuffling.
    num_workers:
        Number of worker processes used by each DataLoader.
    shuffle:
        Whether to shuffle the main loader.
    """

    batch_size: int = 1
    sample_count: int | None = None
    validation_count: int = 0
    seed: int = 29072000
    num_workers: int = 0
    shuffle: bool = True

    def __post_init__(self):
        """Check basic loader values."""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if self.sample_count is not None and self.sample_count <= 0:
            raise ValueError("sample_count must be positive or None.")

        if self.validation_count < 0:
            raise ValueError("validation_count must be non-negative.")

        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative.")
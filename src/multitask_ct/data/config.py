from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for constructing an MNIST-family CTDataset.
    
    Attributes
    ----------
    dataset_name : {"mnist", "fashion_mnist"}
        Torchvision image source.
    split : {"train", "test"}
        Source data split.
    dimension : tuple[int, int]
        Height and width of the padded CT phantom canvas.
    num_angles : int
        Number of projection angles used by the CT setup.
    sigma : float
        Gaussian sinogram noise scale.
    i_0 : float
        Incident photon count for the Poisson noise model.
    cut : bool
        Allow source images to extend beyond the phantom canvas.
    seed : int
        Base seed used by the dataset.
    max_len : int or None
        Optional limit on the number of source examples.
    device : str
        Device used to construct samples.
    noisy_images : bool
        Include a Gaussian-corrupted source image in each sample.
    sigma_image : float or tuple[float, float]
        Fixed image-noise scale or range from which a scale is sampled.
    sirt_images : bool
        Include SIRT reconstructions in each sample.
    sirt_iterations : int, list[int], or tuple[int, int]
        SIRT iteration count or the iterations to save.
    sirt_alpha : float
        SIRT relaxation parameter.
    
    Notes
    -----
    The defaults describe MNIST on the configured padded canvas. The CT operator
    itself is supplied separately when the dataset is built."""
    dataset_name: Literal["mnist", "fashion_mnist"] = "mnist"
    split: Literal["train", "test"] = "train"

    dimension: tuple[int, int] = (100, 510)
    num_angles: int = 60
    sigma: float = 0.1
    i_0: float = 10**5

    cut: bool = False
    seed: int = 29072000
    max_len: int | None = None
    device: str = "cpu"

    noisy_images: bool = False
    sigma_image: float | tuple[float, float] = 0.1

    sirt_images: bool = False
    sirt_iterations: int | list[int] | tuple[int, int] = 30
    sirt_alpha: float = 1 / (53.595951080322266) ** 2


@dataclass(frozen=True)
class LoaderConfig:
    """Settings for selecting samples and building PyTorch DataLoaders.

    Attributes
    ----------
    batch_size : int
        Number of samples per batch.
    sample_count : int or None
        Number of examples selected for the main loader. None uses the full
        dataset or, when validation is requested, the remainder after validation.
    validation_count : int
        Number of examples selected for validation from a training dataset.
    seed : int
        Seed used for stratified selection and loader shuffling.
    num_workers : int
        Number of worker processes used by each DataLoader.
    shuffle : bool
        Whether to shuffle the main loader.
    """

    batch_size: int = 1
    sample_count: int | None = None
    validation_count: int = 0
    seed: int = 29072000
    num_workers: int = 0
    shuffle: bool = True
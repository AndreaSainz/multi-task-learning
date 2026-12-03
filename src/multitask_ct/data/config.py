from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DatasetConfig:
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
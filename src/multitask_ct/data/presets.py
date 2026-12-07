"""Reusable starting configurations for dataset generation."""

from dataclasses import replace
import numpy as np
from multitask_ct.data.config import DatasetConfig, LoaderConfig


MNIST_CT_60 = DatasetConfig(
    dataset_name="mnist",
    dimension=(100, 100),
    angle_range=(0.0, np.pi),
    num_angles=60,
    sirt_alpha = 1 / (75.77665710449219**2),
    sinogram_noise_std=0.1,
    i_0=10**5,
)

MNIST_CT_30 = DatasetConfig(
    dataset_name="mnist",
    dimension=(100, 100),
    angle_range=(0.0, np.pi),
    num_angles=30,
    sirt_alpha= 1 / (53.595951080322266**2),
    sinogram_noise_std=0.1,
    i_0=10**5,
)

FASHION_MNIST_CT_BASE = replace(
    MNIST_CT_60,
    dataset_name="fashion_mnist",
)

DEFAULT_LOADER_CONFIG = LoaderConfig(
    batch_size=1,
    sample_count=None,
    validation_count=0,
    seed=29072000,
)
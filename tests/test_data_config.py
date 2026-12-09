import pytest

from multitask_ct.data.config import DatasetConfig


def test_dataset_config_uses_expected_defaults():
    config = DatasetConfig()

    assert config.dataset_name == "mnist"
    assert config.split == "train"
    assert config.dimension == (100, 100)
    assert config.num_angles == 60
    assert config.geometry == "parallel"
    assert config.noisy_images is False
    assert config.sirt_images is False
    assert config.device == "cuda"


def test_dataset_config_keeps_custom_values():
    config = DatasetConfig(
        dataset_name="fashion_mnist",
        split="test",
        dimension=(40, 50),
        angle_range=(0.2, 1.7),
        num_angles=12,
        sinogram_noise_std=0.2,
        i_0=5000,
        sirt_alpha=0.01,
        device="cpu",
    )

    assert config.dataset_name == "fashion_mnist"
    assert config.split == "test"
    assert config.dimension == (40, 50)
    assert config.angle_range == (0.2, 1.7)
    assert config.num_angles == 12
    assert config.sinogram_noise_std == 0.2
    assert config.i_0 == 5000
    assert config.sirt_alpha == 0.01
    assert config.device == "cpu"


@pytest.mark.parametrize(
    "invalid_values",
    [
        {"dataset_name": "cifar"},
        {"split": "validation"},
        {"dimension": (28,)},
        {"dimension": (28, 28, 1)},
        {"dimension": (0, 28)},
        {"dimension": (-1, 28)},
        {"num_angles": 0},
        {"num_angles": -1},
        {"angle_range": (0.5, 0.5)},
        {"angle_range": (0.0, 1.0, 2.0)},
        {"sinogram_noise_std": -0.1},
        {"i_0": 0},
        {"i_0": -1},
        {"sirt_alpha": 0},
        {"sirt_alpha": -0.1},
    ],
)
def test_dataset_config_rejects_invalid_values(invalid_values):
    with pytest.raises(ValueError):
        DatasetConfig(**invalid_values)
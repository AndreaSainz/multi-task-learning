import torch
import pytest
from multitask_ct.data.dataset_creator import (
    SIRTDataset,
    save_sirt_dataset,
)


def test_save_and_load_sirt_dataset_standard_mode(tmp_path):
    path = tmp_path / "sirt.pt"

    batches = [
        {
            "sirt_reconstructions": [
                torch.ones(2, 1, 4, 4),
                torch.full((2, 1, 4, 4), 2.0),
            ],
            "label": torch.tensor([3, 7]),
            "iteration_normalized": [
                torch.tensor([0.5, 0.5]),
                torch.tensor([1.0, 1.0]),
            ],
        }
    ]

    save_sirt_dataset(batches, path)
    dataset = SIRTDataset(path, noise_aware=False)

    assert len(dataset) == 2
    first = dataset[0]
    assert first["sirt_reconstructions"].shape == (4, 4)
    assert first["label"].item() == 3
    torch.testing.assert_close(
        first["sirt_reconstructions"],
        torch.full((4, 4), 2.0),
    )


def test_save_and_load_sirt_dataset_noise_aware_mode(tmp_path):
    path = tmp_path / "sirt_noise_aware.pt"

    batches = [
        {
            "sirt_reconstructions": [
                torch.ones(1, 1, 4, 4),
                torch.full((1, 1, 4, 4), 2.0),
            ],
            "label": torch.tensor([5]),
            "iteration_normalized": [
                torch.tensor([0.5]),
                torch.tensor([1.0]),
            ],
        }
    ]

    save_sirt_dataset(batches, path)
    dataset = SIRTDataset(path, noise_aware=True)

    assert len(dataset) == 2
    first = dataset[0]
    second = dataset[1]

    assert first["label"].item() == 5
    assert second["label"].item() == 5
    assert first["iteration_normalized"] == 0.5
    assert second["iteration_normalized"] == 1.0
    assert first["sirt_reconstructions"].shape == (4, 4)


def test_save_sirt_dataset_accepts_reconstructions_as_a_tensor(tmp_path):
    path = tmp_path / "single_tensor.pt"

    batch = {
        "sirt_reconstructions": torch.stack(
            [
                torch.ones(1, 4, 4),
                torch.full((1, 4, 4), 3.0),
            ]
        ),
        "label": torch.tensor([2, 8]),
        "iteration_normalized": torch.tensor([1.0, 1.0]),
    }

    save_sirt_dataset([batch], path)
    dataset = SIRTDataset(path, noise_aware=False)

    assert len(dataset) == 2
    torch.testing.assert_close(
        dataset[0]["sirt_reconstructions"],
        torch.ones(4, 4),
    )
    torch.testing.assert_close(
        dataset[1]["sirt_reconstructions"],
        torch.full((4, 4), 3.0),
    )
    assert dataset[0]["label"].item() == 2
    assert dataset[1]["label"].item() == 8


def test_noise_aware_mode_preserves_image_label_iteration_pairs(tmp_path):
    path = tmp_path / "multiple_pairs.pt"

    batch = {
        "sirt_reconstructions": [
            torch.stack(
                [
                    torch.full((1, 4, 4), 1.0),
                    torch.full((1, 4, 4), 2.0),
                ]
            ),
            torch.stack(
                [
                    torch.full((1, 4, 4), 3.0),
                    torch.full((1, 4, 4), 4.0),
                ]
            ),
        ],
        "label": torch.tensor([6, 9]),
        "iteration_normalized": [
            torch.tensor([0.25, 0.4]),
            torch.tensor([1.0, 0.8]),
        ],
    }

    save_sirt_dataset([batch], path)
    dataset = SIRTDataset(path, noise_aware=True)

    assert len(dataset) == 4

    expected = [
        (1.0, 6, 0.25),
        (3.0, 6, 1.0),
        (2.0, 9, 0.4),
        (4.0, 9, 0.8)]

    for index, (image_value, label, iteration) in enumerate(expected):
        sample = dataset[index]
        torch.testing.assert_close(
            sample["sirt_reconstructions"],
            torch.full((4, 4), image_value),
        )
        assert sample["label"].item() == label
        assert sample["iteration_normalized"] == pytest.approx(iteration)
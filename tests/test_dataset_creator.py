import torch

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
            "iteration_normalized": [0.5, 1.0],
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
            "iteration_normalized": [0.5, 1.0],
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
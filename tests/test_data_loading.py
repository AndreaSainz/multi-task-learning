from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

from multitask_ct.data.config import DatasetConfig, LoaderConfig
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.loading import create_data_loaders


class TinyCTDataset(Dataset):
    def __init__(self, training=True, n=60, classes=6):
        self.training = training
        self.data = SimpleNamespace(
            targets=torch.arange(n, dtype=torch.long) % classes
        )

    def __len__(self):
        return len(self.data.targets)

    def __getitem__(self, idx):
        return {
            "index": torch.tensor(idx),
            "label": self.data.targets[idx],
        }


def indices(loader):
    return set(int(i) for i in loader.dataset.indices)


def test_train_loader_selects_requested_number_and_is_reproducible():
    dataset = TinyCTDataset(training=True)

    config = LoaderConfig(
        batch_size=4,
        sample_count=24,
        seed=123,
        shuffle=False,
    )

    first = create_data_loaders(dataset, config)
    second = create_data_loaders(dataset, config)

    assert len(first.dataset) == 24
    assert indices(first) == indices(second)


def test_train_and_validation_subsets_are_disjoint():
    dataset = TinyCTDataset(training=True)

    train_loader, val_loader = create_data_loaders(
        dataset,
        LoaderConfig(
            batch_size=4,
            sample_count=24,
            validation_count=12,
            seed=11,
            shuffle=False,
        ),
    )

    train_indices = indices(train_loader)
    val_indices = indices(val_loader)

    assert len(train_indices) == 24
    assert len(val_indices) == 12
    assert train_indices.isdisjoint(val_indices)


def test_validation_loader_does_not_shuffle():
    dataset = TinyCTDataset(training=True)
    train_loader, val_loader = create_data_loaders(
        dataset,
        LoaderConfig(
            batch_size=4,
            sample_count=24,
            validation_count=12,
            seed=11,
            shuffle=True,
        ),
    )

    assert train_loader.batch_size == 4
    assert val_loader.batch_size == 4
    assert val_loader.sampler.__class__.__name__ == "SequentialSampler"


def test_test_dataset_returns_one_loader():
    dataset = TinyCTDataset(training=False)

    loader = create_data_loaders(
        dataset,
        LoaderConfig(
            batch_size=5,
            sample_count=15,
            validation_count=4,  # ignored for test datasets
            shuffle=False,
        ),
    )

    assert len(loader.dataset) == 15


@pytest.mark.parametrize(
    "config",
    [
        LoaderConfig(batch_size=0),
        LoaderConfig(batch_size=-1),
        LoaderConfig(sample_count=0),
        LoaderConfig(sample_count=1000),
        LoaderConfig(validation_count=-1),
    ],
)
def test_loader_rejects_invalid_counts(config):
    dataset = TinyCTDataset(training=True)

    with pytest.raises(ValueError):
        create_data_loaders(dataset, config)


def test_factory_maps_config_to_dataset_arguments(monkeypatch):
    import multitask_ct.data.factory as factory_module

    captured = {}

    class FakeCTDataset:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(factory_module, "CTDataset", FakeCTDataset)

    config = DatasetConfig(
        dataset_name="fashion_mnist",
        split="test",
        dimension=(40, 50),
        num_angles=12,
        sigma=0.2,
        max_len=7,
        device="cpu",
    )

    create_ct_dataset(operator="fake-operator", config=config)

    assert captured["training"] is False
    assert captured["testing"] is True
    assert captured["dataset_name"] == "fashion_mnist"
    assert captured["dimension"] == (40, 50)
    assert captured["num_angles"] == 12
    assert captured["max_len"] == 7
    assert captured["A"] == "fake-operator"
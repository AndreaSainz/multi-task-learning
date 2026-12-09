import numpy as np
import pytest
import torch
import multitask_ct.data.factory as factory_module
from torch.utils.data import Dataset
from multitask_ct.data.config import DatasetConfig, LoaderConfig
from types import SimpleNamespace
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.loading import (
    _select_stratified,
    create_data_loaders,
)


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
    "config_values",
    [
        {"batch_size": 0},
        {"batch_size": -1},
        {"sample_count": 0},
        {"validation_count": -1},
    ],
)
def test_loader_config_rejects_invalid_values(config_values):
    with pytest.raises(ValueError):
        LoaderConfig(**config_values)

def test_create_data_loaders_rejects_sample_count_larger_than_dataset():
    dataset = TinyCTDataset(training=True, n=60)
    config = LoaderConfig(batch_size=4, sample_count=1000)

    with pytest.raises(ValueError):
        create_data_loaders(dataset, config)




def test_factory_maps_config_to_dataset_arguments(monkeypatch):
    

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
        sinogram_noise_std=0.2,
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





def test_select_stratified_preserves_class_balance_and_is_reproducible():
    labels = np.arange(120) % 6
    indices = np.arange(120)

    selected, remaining = _select_stratified(
        indices, labels, count=60, seed=17
    )
    selected_again, remaining_again = _select_stratified(
        indices, labels, count=60, seed=17
    )

    assert len(selected) == 60
    assert len(remaining) == 60
    assert set(selected).isdisjoint(set(remaining))

    # Hay 6 clases con 20 ejemplos cada una. Al seleccionar la mitad,
    # deben quedar 10 ejemplos de cada clase en cada grupo.
    np.testing.assert_array_equal(
        np.bincount(labels[selected], minlength=6),
        np.full(6, 10),
    )
    np.testing.assert_array_equal(
        np.bincount(labels[remaining], minlength=6),
        np.full(6, 10),
    )
    np.testing.assert_array_equal(selected, selected_again)
    np.testing.assert_array_equal(remaining, remaining_again)


@pytest.mark.parametrize("count", [None, 120])
def test_select_stratified_selects_every_index_when_count_is_none_or_full(count):
    indices = np.arange(120)
    labels = np.arange(120) % 6

    selected, remaining = _select_stratified(
        indices, labels, count=count, seed=17
    )

    np.testing.assert_array_equal(selected, indices)
    assert remaining.size == 0


@pytest.mark.parametrize("count", [0, -1, 121])
def test_select_stratified_rejects_invalid_count(count):
    indices = np.arange(120)
    labels = np.arange(120) % 6

    with pytest.raises(ValueError):
        _select_stratified(indices, labels, count=count, seed=17)
import pytest
import torch
from multitask_ct.data.data_loader import CTDataset
import multitask_ct.data.data_loader as data_loader
from multitask_ct.data.data_loader import (
    CTDataset,
    FashionMnistDataset,
    MnistDataset,
)

def test_max_normalize_and_denormalize_round_trip():
    dataset = object.__new__(CTDataset)
    sinogram = torch.tensor(
        [[[0.0, 2.0], [1.0, 4.0]]],
        dtype=torch.float64,
    )

    normalized, max_value = dataset.max_normalize(sinogram)
    restored = dataset.max_denormalize(normalized, max_value)

    torch.testing.assert_close(max_value, torch.tensor(4.0, dtype=torch.float64))
    torch.testing.assert_close(normalized.max(), torch.tensor(1.0, dtype=torch.float64))
    torch.testing.assert_close(restored, sinogram)


def test_max_normalize_returns_zeros_for_zero_sinogram():
    dataset = object.__new__(CTDataset)
    sinogram = torch.zeros(1, 3, 4)

    normalized, max_value = dataset.max_normalize(sinogram)

    assert max_value.item() == 0
    assert torch.isfinite(normalized).all()
    torch.testing.assert_close(normalized, sinogram)


def make_dataset():
    dataset = object.__new__(CTDataset)

    dataset.training = True
    dataset.testing = False
    dataset.dimension = (40, 44)
    dataset.H, dataset.W = dataset.dimension
    dataset.device = torch.device("cpu")
    dataset.cut = False
    dataset.seed = 17
    dataset.max_len = None
    dataset.sinogram_noise_std = 0.0
    dataset.i_0 = 100_000

    dataset.data = [
        (torch.full((1, 28, 28), 0.5), torch.tensor(3)),
    ]

    # Sustitutos pequeños para no necesitar operadores CT ni ruido real.
    dataset.A = lambda image: image
    dataset.AT = lambda sinogram: sinogram
    dataset.noise = lambda sinogram, generator: sinogram

    dataset.noisy_images = False
    dataset.image_noise_std = 0.0
    dataset.sirt_images = False
    dataset.sirt_iterations = 3
    dataset.sirt_alpha = 1.0
    dataset.M = torch.ones(1, 40, 44)
    dataset.D = torch.ones(1, 40, 44)

    return dataset


class FakeOperator:
    @property
    def T(self):
        return self

    def __call__(self, image):
        return image


def patch_ct_dataset_dependencies(monkeypatch):
    import multitask_ct.data.data_loader as data_loader

    calls = []

    class FakeVisionDataset:
        def __init__(self, *, root, train, download, transform):
            calls.append({
                "root": root,
                "train": train,
                "download": download,
                "transform": transform})

        def __len__(self):
            return 5

        def __getitem__(self, index):
            return torch.zeros(1, 28, 28), torch.tensor(index)

    def fake_normalization(A, AT, B, H, W, angles, device, num_extra_dims):
        M = torch.ones(B, angles, H, device=device)
        D = torch.ones(B, H, W, device=device)
        return M, D

    monkeypatch.setattr(data_loader, "MNIST", FakeVisionDataset)
    monkeypatch.setattr(data_loader, "FashionMNIST", FakeVisionDataset)
    monkeypatch.setattr(data_loader, "to_autograd", lambda operator, **kwargs: operator)
    monkeypatch.setattr(data_loader, "normalization_matrices", fake_normalization)

    return calls



def test_constructor_selects_dataset_split_and_sorts_sirt_iterations(monkeypatch):
    calls = patch_ct_dataset_dependencies(monkeypatch)

    dataset = CTDataset(
        training=False,
        testing=True,
        A=FakeOperator(),
        dimension=(40, 44),
        num_angles=6,
        sirt_images=True,
        sirt_iterations=[3, 1],
        max_len=3,
        device="cpu",
        dataset_name="fashion_mnist")

    assert calls[0]["train"] is False
    assert calls[0]["download"] is True
    assert dataset.sirt_iterations == [1, 3]
    assert len(dataset) == 3


@pytest.mark.parametrize(
    ("max_len", "expected_length"),
    [
        (None, 5),
        (2, 2),
        (10, 5),
    ])

def test_len_is_capped_by_max_len(monkeypatch, max_len, expected_length):
    patch_ct_dataset_dependencies(monkeypatch)

    dataset = CTDataset(
        training=True,
        testing=False,
        A=FakeOperator(),
        max_len=max_len,
        device="cpu")

    assert len(dataset) == expected_length


@pytest.mark.parametrize(
    ("training", "testing"),
    [
        (False, False),
        (True, True),
    ])

def test_constructor_rejects_invalid_train_test_split(training, testing):
    with pytest.raises(ValueError):
        CTDataset(
            training=training,
            testing=testing,
            A=None,
            device="cpu")


def test_constructor_rejects_unknown_dataset_name():
    with pytest.raises(ValueError, match="Unknown dataset_name"):
        CTDataset(
            training=True,
            testing=False,
            A=None,
            dataset_name="unknown",
            device="cpu") 

def test_getitem_default_branch_returns_expected_fields():
    dataset = make_dataset()

    sample = dataset[0]

    assert {
        "mnist_image",
        "ground_truth_small",
        "noisy_sinogram",
        "ground_truth_image",
        "label",
        "centre",
    } == set(sample)

    assert sample["mnist_image"].shape == (1, 28, 28)
    assert sample["ground_truth_image"].shape == (1, 40, 44)
    assert sample["noisy_sinogram"].shape == (1, 40, 44)
    assert sample["label"].item() == 3
    assert sample["centre"].shape == (2,)



def test_getitem_sirt_integer_returns_final_reconstruction(monkeypatch):
    dataset = make_dataset()
    dataset.sirt_images = True
    dataset.sirt_iterations = 2

    def add_one_step(A, AT, x, y, D, M, alpha):
        update = torch.ones_like(x)
        return x + update, update

    monkeypatch.setattr(data_loader, "sirt_method", add_one_step)

    sample = dataset[0]

    assert sample["iteration_normalized"] == 1.0
    assert len(sample["sirt_reconstructions"]) == 1
    torch.testing.assert_close(
        sample["sirt_reconstructions"][0],
        torch.full((28, 28), 2.0),
    )

def test_noise_recovers_clean_sinogram_when_photon_count_is_exact(monkeypatch):
    dataset = make_dataset()
    dataset.i_0 = 10_000
    dataset.sinogram_noise_std = 0.0
    sinogram = torch.tensor([[[0.2, 0.5], [1.0, 2.0]]])

    # Simula que el conteo de fotones devuelve exactamente su valor esperado.
    monkeypatch.setattr(torch, "poisson", lambda rates: rates)

    result = dataset.noise(sinogram, torch.Generator().manual_seed(1))

    torch.testing.assert_close(result, sinogram)


def test_noise_gaussian_component_is_reproducible_from_generator(monkeypatch):
    dataset = make_dataset()
    del dataset.noise
    dataset.i_0 = 10_000
    dataset.sinogram_noise_std = 0.2
    sinogram = torch.tensor([[[0.2, 0.5], [1.0, 2.0]]])

    monkeypatch.setattr(torch, "poisson", lambda rates: rates)

    result_a = dataset.noise(
        sinogram, torch.Generator().manual_seed(10)
    )
    result_b = dataset.noise(
        sinogram, torch.Generator().manual_seed(10)
    )
    result_c = dataset.noise(
        sinogram, torch.Generator().manual_seed(20)
    )

    torch.testing.assert_close(result_a, result_b)
    assert not torch.equal(result_a, result_c)


@pytest.mark.parametrize(
    ("wrapper", "expected_source"),
    [
        (MnistDataset, "mnist"),
        (FashionMnistDataset, "fashion_mnist"),
    ],
)

def test_dataset_wrappers_select_their_source(monkeypatch, wrapper, expected_source):
    class FakeMNIST:
        source_name = "mnist"

        def __init__(self, **kwargs):
            pass

        def __len__(self):
            return 5

        def __getitem__(self, index):
            return torch.zeros(1, 28, 28), torch.tensor(index)

    class FakeFashionMNIST(FakeMNIST):
        source_name = "fashion_mnist"

    monkeypatch.setattr(data_loader, "MNIST", FakeMNIST)
    monkeypatch.setattr(data_loader, "FashionMNIST", FakeFashionMNIST)
    monkeypatch.setattr(data_loader, "to_autograd", lambda operator, **kwargs: operator)
    monkeypatch.setattr(
        data_loader,
        "normalization_matrices",
        lambda A, AT, B, H, W, angles, device, num_extra_dims: (
            torch.ones(B, angles, H, device=device),
            torch.ones(B, H, W, device=device),
        ),
    )

    dataset = wrapper(
        training=True,
        testing=False,
        A=FakeOperator(),
        device="cpu",
    )

    assert dataset.data.source_name == expected_source

@pytest.mark.parametrize(
    ("image_noise_std", "error"),
    [
        (-0.1, ValueError),
        ((0.1,), ValueError),
        ((0.1, "bad"), TypeError),
        ("0.1", TypeError),
        (float("nan"), ValueError),
        (float("inf"), ValueError),
    ],
)
def test_constructor_rejects_invalid_image_noise_std(monkeypatch, image_noise_std, error):
    patch_ct_dataset_dependencies(monkeypatch)

    with pytest.raises(error):
        CTDataset(
            training=True,
            testing=False,
            A=FakeOperator(),
            noisy_images=True,
            image_noise_std=image_noise_std,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("sirt_iterations", "error"),
    [
        (0, ValueError),
        ([], ValueError),
        ([0, 2], ValueError),
        ((3, 2), ValueError),
        ((0, 2), ValueError),
        ("3", TypeError),
        (True, TypeError),
    ],
)
def test_constructor_rejects_invalid_sirt_iterations(monkeypatch, sirt_iterations, error):
    patch_ct_dataset_dependencies(monkeypatch)

    with pytest.raises(error):
        CTDataset(
            training=True,
            testing=False,
            A=FakeOperator(),
            sirt_images=True,
            sirt_iterations=sirt_iterations,
            device="cpu",
        )


@pytest.mark.parametrize(
    ("max_len", "error"),
    [
        (-1, ValueError),
        (1.5, TypeError),
        (True, TypeError),
    ],
)
def test_constructor_rejects_invalid_max_len(monkeypatch, max_len, error):
    patch_ct_dataset_dependencies(monkeypatch)

    with pytest.raises(error):
        CTDataset(
            training=True,
            testing=False,
            A=FakeOperator(),
            max_len=max_len,
            device="cpu",
        )
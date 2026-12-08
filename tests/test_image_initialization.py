import pytest
import torch

from multitask_ct.utils.image_cropping import extract_crops
from multitask_ct.utils.image_initilization import (
    true_images_lines,
    true_images_pixels,
)


def test_true_images_lines_masks_the_requested_central_band():
    x_true = torch.ones(1, 1, 40, 40)
    centre = torch.tensor([[20, 20]])

    result = true_images_lines(
        x_true=x_true,
        centre_true=centre,
        H=40,
        W=40,
        noise=False,
        noise_range=None,
        central_lines=True,
        n_lines=4,
    )

    crop = extract_crops(result, centre)

    assert result.shape == x_true.shape
    assert torch.count_nonzero(crop[:, :, :, 12:16]) == 0
    assert torch.all(crop[:, :, :, :12] == 1)
    assert torch.all(crop[:, :, :, 16:] == 1)


@pytest.mark.parametrize("percentage_pixels", [0.1, 10.0])
def test_true_images_pixels_masks_the_requested_fraction(percentage_pixels):
    x_true = torch.ones(2, 1, 40, 40)
    centres = torch.tensor([[20, 20], [20, 20]])

    result = true_images_pixels(
        x_true=x_true,
        centre_true=centres,
        H=40,
        W=40,
        noise=False,
        noise_range=None,
        percentage_pixels=percentage_pixels,
    )

    crops = extract_crops(result, centres)

    # 0.1 and 10 both mean 10%; int(0.1 * 28 * 28) is 78.
    expected_nonzero_pixels = 28 * 28 - 78
    nonzero_per_image = torch.count_nonzero(
        crops, dim=(1, 2, 3)
    )

    assert result.shape == x_true.shape
    assert torch.all(nonzero_per_image == expected_nonzero_pixels)

@pytest.mark.parametrize(
    ("n_lines", "expected_nonzero"),
    [
        (0, 28 * 28),
        (28, 0),
    ],
)
def test_true_images_lines_accepts_valid_line_count_boundaries(
    n_lines,
    expected_nonzero,
):
    x_true = torch.ones(1, 1, 40, 40)
    centre = torch.tensor([[20, 20]])

    result = true_images_lines(
        x_true=x_true,
        centre_true=centre,
        H=40,
        W=40,
        noise=False,
        noise_range=None,
        central_lines=True,
        n_lines=n_lines,
    )

    crop = extract_crops(result, centre)
    assert torch.count_nonzero(crop).item() == expected_nonzero


def test_true_images_lines_masks_requested_random_columns(monkeypatch):
    from multitask_ct.utils import image_initilization

    monkeypatch.setattr(
        image_initilization.random,
        "sample",
        lambda population, k: [2, 5, 7],
    )

    x_true = torch.ones(1, 1, 40, 40)
    centre = torch.tensor([[20, 20]])

    result = true_images_lines(
        x_true=x_true,
        centre_true=centre,
        H=40,
        W=40,
        noise=False,
        noise_range=None,
        central_lines=False,
        n_lines=3,
    )

    crop = extract_crops(result, centre)

    assert torch.count_nonzero(crop[:, :, :, [2, 5, 7]]) == 0
    assert torch.count_nonzero(crop).item() == 28 * (28 - 3)
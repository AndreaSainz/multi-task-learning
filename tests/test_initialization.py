import torch

from multitask_ct.utils.image_cropping import extract_crops
from multitask_ct.utils.image_initilization import (
    true_images_lines,
    true_images_pixels,
)


def make_centered_digit(batch=1):
    x = torch.zeros(batch, 1, 40, 40)
    x[:, :, 6:34, 6:34] = 1.0
    centres = torch.tensor([[20, 20]] * batch)
    return x, centres


def test_true_images_lines_masks_central_lines():
    x, centres = make_centered_digit()

    result = true_images_lines(
        x, centres, 40, 40,
        noise=False,
        noise_range=(0.0, 0.0),
        central_lines=True,
        n_lines=4,
    )

    crop = extract_crops(result, centres)
    assert result.shape == x.shape
    assert torch.count_nonzero(crop[:, :, :, 12:16]) == 0
    assert torch.count_nonzero(crop[:, :, :, :12]) > 0


def test_true_images_lines_zero_lines_preserves_crop():
    x, centres = make_centered_digit()

    result = true_images_lines(
        x, centres, 40, 40,
        noise=False,
        noise_range=(0.0, 0.0),
        central_lines=True,
        n_lines=0,
    )

    torch.testing.assert_close(result, x)


def test_true_images_pixels_zero_percent_preserves_crop():
    x, centres = make_centered_digit()

    result = true_images_pixels(
        x, centres, 40, 40,
        noise=False,
        noise_range=(0.0, 0.0),
        percentage_pixels=0,
    )

    torch.testing.assert_close(result, x)


def test_true_images_pixels_one_hundred_percent_masks_crop():
    x, centres = make_centered_digit()

    result = true_images_pixels(
        x, centres, 40, 40,
        noise=False,
        noise_range=(0.0, 0.0),
        percentage_pixels=100,
    )

    crop = extract_crops(result, centres)
    assert torch.count_nonzero(crop) == 0
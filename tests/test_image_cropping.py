import pytest
import torch

from multitask_ct.utils.image_cropping import (
    extract_crops,
    insert_crop,
    insert_crop_grad_in_image,
)


def test_extract_crops_accepts_bhw_and_adds_channel():
    x = torch.arange(2 * 40 * 40, dtype=torch.float32).reshape(2, 40, 40)

    crops = extract_crops(x, centre=(20, 20))

    assert crops.shape == (2, 1, 28, 28)
    torch.testing.assert_close(crops[0, 0], x[0, 6:34, 6:34])


def test_extract_crops_uses_a_different_center_for_each_image():
    x = torch.arange(2 * 40 * 40, dtype=torch.float32).reshape(2, 1, 40, 40)
    centres = torch.tensor([[14, 14], [26, 26]])

    crops = extract_crops(x, centres)

    assert crops.shape == (2, 1, 28, 28)
    torch.testing.assert_close(crops[0], x[0, :, 0:28, 0:28])
    torch.testing.assert_close(crops[1], x[1, :, 12:40, 12:40])


@pytest.mark.parametrize(
    "bad_centres",
    [
        (1, 2, 3),
        torch.tensor([[10, 10]]),
        torch.tensor([[10, 10], [20, 20], [30, 30]]),
    ],
)
def test_extract_crops_rejects_invalid_centers(bad_centres):
    x = torch.zeros(2, 1, 40, 40)

    with pytest.raises(ValueError):
        extract_crops(x, bad_centres)


def test_extract_crops_rejects_crop_outside_image():
    x = torch.zeros(1, 1, 40, 40)

    with pytest.raises(ValueError, match="extends beyond"):
        extract_crops(x, centre=(10, 10))


def test_insert_crop_supports_one_center_for_the_whole_batch():
    x = torch.zeros(2, 1, 40, 40)
    crop = torch.stack([
        torch.ones(1, 28, 28),
        torch.full((1, 28, 28), 2.0),
    ])

    result = insert_crop(x, crop, centre=(20, 20))

    assert result.shape == x.shape
    torch.testing.assert_close(result[0, :, 6:34, 6:34], crop[0])
    torch.testing.assert_close(result[1, :, 6:34, 6:34], crop[1])
    assert torch.count_nonzero(result[:, :, :6, :]) == 0


def test_insert_crop_supports_per_sample_centers():
    x = torch.zeros(2, 1, 40, 40)
    crop = torch.ones(2, 1, 28, 28)
    centres = torch.tensor([[14, 14], [26, 26]])

    result = insert_crop(x, crop, centres)

    torch.testing.assert_close(result[0, :, 0:28, 0:28], crop[0])
    torch.testing.assert_close(result[1, :, 12:40, 12:40], crop[1])


def test_insert_crop_grad_is_zero_outside_crop_by_default():
    x = torch.ones(1, 1, 40, 40)
    grad_crop = torch.full((1, 1, 28, 28), 3.0)

    grad = insert_crop_grad_in_image(
        x, grad_crop, centre=(20, 20), scale_param=None
    )

    torch.testing.assert_close(grad[:, :, 6:34, 6:34], grad_crop)
    assert torch.count_nonzero(grad[:, :, :6, :]) == 0
    assert torch.count_nonzero(grad[:, :, 34:, :]) == 0


def test_insert_crop_grad_scaled_fill_is_finite():
    x = torch.ones(1, 1, 40, 40)
    grad_crop = torch.ones(1, 1, 28, 28)

    grad = insert_crop_grad_in_image(
        x, grad_crop, centre=(20, 20),
        scale_param=0.5,
        fill_mode="scaled_x",
    )

    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad[:, :, 6:34, 6:34], grad_crop)


def test_extract_crops_preserves_channels_dtype_and_device():
    x = torch.arange(
        2 * 40 * 40,
        dtype=torch.float64,
    ).reshape(1, 2, 40, 40)

    crops = extract_crops(x, centre=(20, 20))

    assert crops.shape == (1, 2, 28, 28)
    assert crops.dtype == x.dtype
    assert crops.device == x.device
    torch.testing.assert_close(crops, x[:, :, 6:34, 6:34])


def test_insert_crop_grad_supports_a_different_center_per_image():
    x = torch.ones(2, 1, 40, 40)
    grad_crop = torch.stack([
        torch.ones(1, 28, 28),
        torch.full((1, 28, 28), 2.0),
    ])
    centres = torch.tensor([[14, 14], [26, 26]])

    result = insert_crop_grad_in_image(
        x,
        grad_crop,
        centres,
        scale_param=None,
    )

    expected = torch.zeros_like(x)
    expected[0, :, 0:28, 0:28] = grad_crop[0]
    expected[1, :, 12:40, 12:40] = grad_crop[1]

    torch.testing.assert_close(result, expected)


def test_insert_crop_grad_scaled_fill_uses_documented_scale():
    x = torch.ones(1, 1, 40, 40)
    grad_crop = torch.full((1, 1, 28, 28), 2.0)
    scale_param = 0.5

    result = insert_crop_grad_in_image(
        x,
        grad_crop,
        centre=(20, 20),
        scale_param=scale_param,
        fill_mode="scaled_x",
    )

    scale = grad_crop.norm() / (x.norm() + 1e-8)
    expected = scale_param * x * scale
    expected[:, :, 6:34, 6:34] = grad_crop

    torch.testing.assert_close(result, expected)
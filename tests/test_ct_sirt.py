import pytest
import torch

from multitask_ct.ct.sirt import (
    normalization_matrices,
    sirt_method,
    sirt_step,
)


def identity(x):
    return x


def test_sirt_method_returns_expected_update():
    x = torch.zeros(2, 1, 4, 4)
    y = torch.ones_like(x)
    D = torch.ones_like(x)
    M = torch.ones_like(y)
    alpha = 0.25

    updated, applied_update = sirt_method(
        identity, identity, x, y, D, M, alpha
    )

    expected = torch.full_like(x, 0.25)
    torch.testing.assert_close(applied_update, expected)
    torch.testing.assert_close(updated, expected)


def test_sirt_method_does_not_modify_input():
    x = torch.zeros(1, 1, 3, 3)
    original = x.clone()
    y = torch.ones_like(x)

    sirt_method(
        identity,
        identity,
        x,
        y,
        torch.ones_like(x),
        torch.ones_like(y),
        0.1,
    )

    torch.testing.assert_close(x, original)


def test_sirt_zero_residual_gives_zero_update():
    x = torch.rand(2, 1, 5, 5)
    y = x.clone()

    updated, applied_update = sirt_method(
        identity, identity, x, y,
        torch.ones_like(x),
        torch.ones_like(y),
        0.5,
    )

    torch.testing.assert_close(applied_update, torch.zeros_like(x))
    torch.testing.assert_close(updated, x)


def test_sirt_step_matches_unnormalized_formula():
    x = torch.zeros(1, 1, 2, 2)
    y = torch.ones_like(x)
    alpha = 0.3

    updated, applied_update = sirt_step(identity, identity, x, y, alpha)

    expected = torch.full_like(x, alpha)
    torch.testing.assert_close(applied_update, expected)
    torch.testing.assert_close(updated, expected)


@pytest.mark.parametrize("num_extra_dims", [1, 2])
def test_normalization_matrices_have_expected_shapes(num_extra_dims):
    batch, height, width, angles = 2, 4, 5, 6

    def forward(image):
        if num_extra_dims == 1:
            return torch.full((batch, angles, height), 2.0)
        return torch.full((batch, 1, angles, height), 2.0)

    def transpose(sinogram):
        if num_extra_dims == 1:
            return torch.full((batch, height, width), 4.0)
        return torch.full((batch, 1, height, width), 4.0)

    M, D = normalization_matrices(
        forward,
        transpose,
        batch,
        height,
        width,
        angles,
        device="cpu",
        num_extra_dims=num_extra_dims,
    )

    expected_measurement_shape = (
        (batch, angles, height)
        if num_extra_dims == 1
        else (batch, 1, angles, height)
    )
    expected_image_shape = (
        (batch, height, width)
        if num_extra_dims == 1
        else (batch, 1, height, width)
    )

    assert M.shape == expected_measurement_shape
    assert D.shape == expected_image_shape
    torch.testing.assert_close(M, torch.full_like(M, 0.5))
    torch.testing.assert_close(D, torch.full_like(D, 0.25))


def test_normalization_matrices_rejects_invalid_extra_dims():
    with pytest.raises(ValueError, match="Unsupported num_extra_dims"):
        normalization_matrices(
            identity, identity,
            B=1, H=4, W=4, angles=4,
            device="cpu",
            num_extra_dims=3,
        )

def test_sirt_method_applies_measurement_and_image_weights():
    x = torch.zeros(1, 1, 2, 2)
    y = torch.ones_like(x)
    D = torch.full_like(x, 3.0)
    M = torch.full_like(y, 2.0)

    updated, applied_update = sirt_method(
        identity, identity, x, y, D, M, alpha=0.25
    )

    expected = torch.full_like(x, 1.5)
    torch.testing.assert_close(applied_update, expected)
    torch.testing.assert_close(updated, expected)


def test_sirt_step_with_zero_residual_returns_unchanged_image():
    x = torch.rand(2, 1, 4, 4)

    updated, applied_update = sirt_step(
        identity, identity, x, x.clone(), alpha=0.5
    )

    torch.testing.assert_close(applied_update, torch.zeros_like(x))
    torch.testing.assert_close(updated, x)


def test_normalization_matrices_stay_finite_when_operators_return_zero():
    batch, height, width, angles = 2, 4, 5, 6

    def zero_forward(image):
        return image.new_zeros((batch, angles, height))

    def zero_transpose(sinogram):
        return sinogram.new_zeros((batch, height, width))

    M, D = normalization_matrices(
        zero_forward,
        zero_transpose,
        B=batch,
        H=height,
        W=width,
        angles=angles,
        device="cpu",
        num_extra_dims=1,
    )

    assert torch.isfinite(M).all()
    assert torch.isfinite(D).all()
    # zero if the columns do not contain information
    torch.testing.assert_close(M, torch.zeros_like(M))
    torch.testing.assert_close(D, torch.zeros_like(D))
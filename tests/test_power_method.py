import torch
import pytest
from multitask_ct.utils.power_method import power_method


class DiagonalOperator:
    """A small symmetric operator with singular values 1 and 3."""

    domain_shape = (2,)

    def __call__(self, x):
        diagonal = torch.tensor([1.0, 3.0], device=x.device)
        return diagonal * x

    @property
    def T(self):
        return self


def test_power_method_estimates_known_operator_norm():
    torch.manual_seed(0)

    estimate = power_method(
        DiagonalOperator(),
        maxiter=500,
        tol=1e-7,
        device="cpu",
    )

    torch.testing.assert_close(
        estimate,
        torch.tensor(3.0),
        atol=1e-4,
        rtol=1e-4,
    )

class ZeroOperator:
    domain_shape = (2,)

    def __call__(self, x):
        return torch.zeros_like(x)

    @property
    def T(self):
        return self


def test_power_method_returns_zero_for_zero_operator():
    estimate = power_method(ZeroOperator(), device="cpu")

    torch.testing.assert_close(estimate, torch.tensor(0.0))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"maxiter": 0}, "maxiter"),
        ({"maxiter": 1.5}, "maxiter"),
        ({"tol": 0.0}, "tol"),
        ({"tol": float("nan")}, "tol"),
    ],
)
def test_power_method_rejects_invalid_parameters(kwargs, message):
    with pytest.raises(ValueError, match=message):
        power_method(DiagonalOperator(), device="cpu", **kwargs)
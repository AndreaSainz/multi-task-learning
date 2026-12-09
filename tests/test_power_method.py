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

    def __init__(self):
        self.transpose_requested = False

    def __call__(self, x):
        if not torch.isfinite(x).all():
            raise AssertionError("The operator received non-finite values.")
        return torch.zeros_like(x)

    @property
    def T(self):
        self.transpose_requested = True
        return self


def test_power_method_returns_zero_without_normalizing_zero_vector():
    operator = ZeroOperator()

    estimate = power_method(operator, device="cpu")

    torch.testing.assert_close(estimate, torch.tensor(0.0))
    assert not operator.transpose_requested
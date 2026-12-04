import torch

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
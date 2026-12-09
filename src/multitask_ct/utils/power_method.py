import torch 
import tomosipo as ts
import numpy as np
import math
from numbers import Integral, Real
####################################### Lipschitz constant of A ###################################################

def power_method(
    op ,
    maxiter: int = 100,
    tol: float = 1e-6,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Estimate operator norm by power iteration using torch.

    Parameters
    ----------
    op : Operator
        The operator for which to estimate the norm.
    maxiter : int
        Number of power iterations.
    tol : float
        Absolute tolerance for convergence. (TODO: consider adding relative tolerance?)
    device : torch.device | str | None
        Device for computations. If None, use operator's device.

    Returns
    -------
    operator_norm_estimate : torch.Tensor
        Estimated operator norm.
    """

    if isinstance(maxiter, bool) or not isinstance(maxiter, Integral) or maxiter < 1:
        raise ValueError("maxiter must be a positive integer.")
    if ( isinstance(tol, bool) or not isinstance(tol, Real) or not math.isfinite(float(tol)) or tol <= 0):
        raise ValueError("tol must be a positive finite number.")


    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


    arr_old = torch.randn(*op.domain_shape, device=device)
    error = tol + 1
    i = 0
    while error >= tol:

        # very verbose and inefficient for now
        omega = op(arr_old)
        alpha = torch.linalg.norm(omega)
        if alpha == 0:
            return alpha

        u = (1.0 / alpha) * omega
        z = op.T(u)
        beta = torch.linalg.norm(z)
        arr = (1.0 / beta) * z
        error = torch.linalg.norm(op(arr) - beta * u)
        operator_norm_estimate = beta
        arr_old = arr
        i += 1
        if i >= maxiter:
            return operator_norm_estimate

    return operator_norm_estimate


if __name__ == "__main__":
    ### data
    H = 100
    W = 100
    num_angles = 60

    # define CT geometry
    vg = ts.volume(shape=(1,H,W))                                 # Volume
    angles = np.linspace(0, np.pi, num_angles, endpoint=True)     # Angles
    pg = ts.parallel(angles=angles, shape=(1, H))                 # Parallel beam structure
    A = ts.operator(vg,pg)
    operator_norm_estimate = power_method(A)
    print(f"Lipschitz constant: {operator_norm_estimate}")





# H = 100
# W = 100
# num_angles = 30
# angles = [0, pi]
# geometry = paralel
# Lipschitz constant: 53.595951080322266


# H = 100
# W = 100
# num_angles = 60
# angles = [0, pi]
# geometry = paralel
# Lipschitz constant: 75.77665710449219



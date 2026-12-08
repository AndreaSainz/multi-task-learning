import torch


def normalization_matrices(A_torch, AT_torch, B, H, W, angles, device, num_extra_dims=2):
    """Compute reciprocal projection and image normalization weights.

    The function applies the forward and transpose operators to tensors of
    ones, then takes the reciprocal of each result with a small lower bound
    to avoid division by zero.

    Parameters
    ----------
    A_torch : callable
        Forward projection operator.
    AT_torch : callable
        Transpose projection operator.
    B : int
        Batch size used to create the input tensors.
    H, W : int
        Height and width of the image volume.
    angles : int
        Number of projection angles.
    device : str or torch.device
        Device on which to create the tensors of ones.
    num_extra_dims : {1, 2}, default=2
        Tensor layout to pass to the operators. ``1`` uses image shape
        ``(B, H, W)`` and sinogram shape ``(B, angles, H)``. ``2`` uses
        ``(B, 1, H, W)`` and ``(B, 1, angles, H)``.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``(M, D)``, where ``M`` contains measurement weights and ``D``
        contains image-volume weights.

    Raises
    ------
    ValueError
        If ``num_extra_dims`` is neither 1 nor 2.
    """

    eps = 1e-8

    # create the input tensor for A and AT
    if num_extra_dims == 1:
        image = torch.ones((B, H, W), device=device)
        sinogram = torch.ones((B, angles, H), device=device)
    elif num_extra_dims == 2:
        image = torch.ones((B, 1, H, W), device=device)
        sinogram = torch.ones((B, 1, angles, H), device=device)
    else:
        raise ValueError(f"Unsupported num_extra_dims: {num_extra_dims}")


    row_sums = A_torch(image)
    col_sums = AT_torch(sinogram)

    # Handle division by zero: set M,D = 0 where row_sum or col_sums <= 0
    M = torch.where( row_sums > eps, 1.0 / torch.clamp(row_sums, min=eps), torch.zeros_like(row_sums))  # measurements
    D = torch.where( col_sums > eps, 1.0 / torch.clamp(col_sums, min=eps), torch.zeros_like(col_sums))  # image

    return M , D


def sirt_method(A_torch, AT_torch, x, y, D, M, alpha):
    """Perform one normalized SIRT update.

    Parameters
    ----------
    A_torch : callable
        Forward projection operator.
    AT_torch : callable
        Transpose projection operator.
    x : torch.Tensor
        Current image estimate.
    y : torch.Tensor
        Measured sinogram.
    D : torch.Tensor
        Image-volume normalization weights.
    M : torch.Tensor
        Measurement normalization weights.
    alpha : float
        Relaxation parameter controlling the update size.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The updated estimate and the applied update, ``(x_new, step_data)``.
    """
    Ax = A_torch(x)
    r = (y - Ax) * M
    AT_r = AT_torch(r) 
    update = AT_r * D
    step_data = alpha * update
    x_new = x + step_data
    return x_new, step_data


def sirt_step(A_torch, AT_torch, x, y, alpha):

    """Perform one unnormalized SIRT-style update.

    This version applies the transpose operator to the residual without the
    normalization weights used by :func:`sirt_method`.

    Parameters
    ----------
    A_torch : callable
        Forward projection operator.
    AT_torch : callable
        Transpose projection operator.
    x : torch.Tensor
        Current image estimate.
    y : torch.Tensor
        Measured sinogram.
    alpha : float
        Relaxation parameter controlling the update size.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        The updated estimate and the applied update, ``(x_new, step_data)``.
    """
    
    Ax = A_torch(x)
    r = y - Ax
    AT_r = AT_torch(r)
    step_data = alpha * AT_r
    x_new = x + step_data
    return x_new, step_data
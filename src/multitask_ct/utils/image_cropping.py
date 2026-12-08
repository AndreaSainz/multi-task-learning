import torch

def extract_crops(x, centre):
    """
    Extract a 28x28 crop centered at the specified coordinates for each image
    in a batch.

    Parameters
    ----------
        x : torch.Tensor
        Batch of grayscale images with shape ``(B, H, W)``, or batch of
        images with explicit channels and shape ``(B, C, H, W)``.
    centre : tuple[int, int] or torch.Tensor
        Centre coordinates in ``(y, x)`` order. A single pair is applied to
        every image. Alternatively, provide one pair per image with shape
        ``(B, 2)``.

    Returns
    -------
    torch.Tensor
        Crops with shape ``(B, C, 28, 28)``. Grayscale inputs receive a
        channel dimension, so ``(B, H, W)`` returns ``(B, 1, 28, 28)``.

    Raises
    ------
    ValueError
        If ``x`` or ``centre`` has an unsupported shape, the number of centres
        does not match the batch size, or a crop extends beyond an image.
    """
    if x.ndim == 3:
        # Grayscale batch: (B, H, W) -> (B, 1, H, W)
        x = x.unsqueeze(1)
    elif x.ndim != 4:
        raise ValueError(
            f"x must have shape (B, H, W) or (B, C, H, W); "
            f"got {tuple(x.shape)}.")


    B, C, H, W = x.shape
    centres = torch.as_tensor(centre, device=x.device)
    
    if centres.ndim == 1:
        if centres.numel() != 2:
            raise ValueError("A single centre must contain (y, x) coordinates.")
        centres = centres.unsqueeze(0).expand(B, -1)
    elif centres.shape != (B, 2):
        raise ValueError(
            f"centre must have shape (2,) or ({B}, 2); "
            f"got {tuple(centres.shape)}.")

    crops = torch.zeros(B, C, 28, 28, device=x.device, dtype=x.dtype)

    for b in range(B):
        cy = int(centres[b, 0].item())
        cx = int(centres[b, 1].item())
        top, bottom = cy - 14, cy + 14
        left, right = cx - 14, cx + 14

        #check that centres are valid
        if top < 0 or bottom > H or left < 0 or right > W:
            raise ValueError(
                f"Crop centred at ({cy}, {cx}) extends beyond image "
                f"boundaries {(H, W)}.")

        crops[b] = x[b, :, top:bottom, left:right]

    return crops




def insert_crop(x, crop, centre):
    """
    Insert a batch of image crops into the corresponding positions of a
    batch of full-size images.

    Parameters
    ----------
        x : torch.Tensor
            Batch of full-size images with shape (B, 1, H, W).

        crop : torch.Tensor
            Batch of image crops with shape (B, 1, 28, 28). Each crop is inserted
            into the corresponding image in x.

        centre : torch.Tensor
            Tensor containing the center coordinates of each crop with shape
            (B, 2). For each sample, centre[b, 0] corresponds to the vertical
            (y) coordinate and centre[b, 1] corresponds to the horizontal
            (x) coordinate.

    Returns
    -------
    torch.Tensor
        Batch of images with the corresponding crops inserted at the
        positions specified by centre. The returned tensor has the same
        shape as x.

    Notes
    -----
    For each sample, the crop is inserted into a 28 x 28 region centred at
    the coordinates specified by centre.
    """

    B, C, H, W = x.shape

    #checking centers are compatible
    centres = torch.as_tensor(centre, device=x.device)
    if centres.ndim == 1:
        if centres.numel() != 2:
            raise ValueError("A single centre must contain (y, x) coordinates.")
        centres = centres.unsqueeze(0).expand(B, -1)
    elif centres.shape != (B, 2):
        raise ValueError(
            f"centre must have shape (2,) or ({B}, 2); "
            f"got {tuple(centres.shape)}.")


    #checking crop is compatible with x
    expected_crop_shape = (B, C, 28, 28)
    if crop.shape != expected_crop_shape:
        raise ValueError(
            f"crop must have shape {expected_crop_shape}; "
            f"got {tuple(crop.shape)}.")

    for b in range(B):
        cy = int(centres[b, 0].item())
        cx = int(centres[b, 1].item())
        top, bottom = cy - 14, cy + 14
        left, right = cx - 14, cx + 14

        if top < 0 or bottom > H or left < 0 or right > W:
            raise ValueError(
                f"Crop centred at ({cy}, {cx}) extends beyond image "
                f"boundaries {(H, W)}."
            )

        x[b, :, top:bottom, left:right] = crop[b]
    
    return x

def insert_crop_grad_in_image(x, grad_crop, centre, scale_param, fill_mode="none"):
    """
    Insert a crop gradient into the corresponding position of each image
    in a batch.

    Parameters
    ----------
    x : torch.Tensor
        Batch of input images with shape (B, 1, H, W).

    grad_crop : torch.Tensor
        Batch of gradients corresponding to the extracted image crops, with
        shape (B, 1, 28, 28).

    centre : torch.Tensor
        Tensor containing the center coordinates of each image with shape
        (B, 2). For each sample, centre[b, 0] corresponds to the
        vertical (y) coordinate and centre[b, 1] corresponds to the
        horizontal (x) coordinate.

    scale_param : float
        Scaling factor applied to the gradient when fill_mode is
        "scaled_x".

    fill_mode : str, optional
        Determines how the gradient outside the crop is initialized.

        - "none" : initialize the gradient to zero outside the crop.
        -  "scaled_x"  : initialize the gradient using a scaled version
          of the input image  x .

        Default is "none" .

    Returns
    -------
    torch.Tensor
        Full-size gradient tensor with the same shape as x. The
        corresponding grad_crop is inserted at the position specified
        by centre for each image.

    Notes
    -----
    When fill_mode="scaled_x", the input image is scaled according to
    the ratio between the norm of grad_crop and the norm of x before
    applying scale_param.
    """
    B, C, H, W = x.shape
    grad_F = torch.zeros_like(x)

    #checking the centers are compatible
    centres = torch.as_tensor(centre, device=x.device)
    if centres.ndim == 1:
        if centres.numel() != 2:
            raise ValueError("A single centre must contain (y, x) coordinates.")
        centres = centres.unsqueeze(0).expand(B, -1)
    elif centres.shape != (B, 2):
        raise ValueError(
            f"centre must have shape (2,) or ({B}, 2); "
            f"got {tuple(centres.shape)}.")

    #checking grad_crop is compatible with x
    expected_crop_shape = (B, C, 28, 28)
    if grad_crop.shape != expected_crop_shape:
        raise ValueError(
            f"grad_crop must have shape {expected_crop_shape}; "
            f"got {tuple(grad_crop.shape)}."
        )


    if fill_mode == "scaled_x":
        x_scaled = x.clone()
        scale = grad_crop.norm() / (x_scaled.norm() + 1e-8)
        grad_F = scale_param * x_scaled * scale

    for b in range(B):
        cy = int(centres[b, 0].item())
        cx = int(centres[b, 1].item())

        top, bottom = cy - 14, cy + 14
        left, right = cx - 14, cx + 14

        if top < 0 or bottom > H or left < 0 or right > W:
            raise ValueError(
                f"Crop centred at ({cy}, {cx}) extends beyond image "
                f"boundaries {(H, W)}."
            )

        grad_F[b, :, top:bottom, left:right] = grad_crop[b]

    return grad_F


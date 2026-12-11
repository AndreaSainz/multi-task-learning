from collections.abc import Sequence

import numpy as np
import torch

from ..ct.sirt import sirt_method

# these two functions is to make sure that the values are in the correct shape and type for the diffusion model or the DPS itself
def _batch_vector(value, *, batch_size, device, dtype, name):
    """Convert a scalar or a batch-sized value to a 1D tensor."""
    tensor = torch.as_tensor(value, device=device, dtype=dtype)

    if tensor.ndim == 0:
        tensor = tensor.expand(batch_size)
    elif tensor.shape != (batch_size,):
        raise ValueError(
            f"{name} must be a scalar or have shape ({batch_size},); "
            f"got {tuple(tensor.shape)}."
        )

    return tensor


def _image_batch_shape(image_shape, batch_size):
    """Return a batch image shape from CHW, HW, or BCHW input."""
    shape = tuple(int(size) for size in image_shape)

    if any(size <= 0 for size in shape):
        raise ValueError(f"All image dimensions must be positive; got {shape}.")

    if len(shape) == 2:  # (H, W), assume one channel
        return (batch_size, 1, *shape)

    if len(shape) == 3:  # (C, H, W)
        return (batch_size, *shape)

    if len(shape) == 4:  # (B, C, H, W)
        if shape[0] != batch_size:
            raise ValueError(
                f"image_shape batch size must be {batch_size}; got {shape[0]}."
            )
        return shape

    raise ValueError(
        "image_shape must be (H, W), (C, H, W), or (B, C, H, W); "
        f"got {shape}."
    )

# * in the parameters is to call parameter by name no by position, because there are many parameters to not mess up

#one step of DPS. This function is necessary because in the whole pipeline we might need to stop DPS i an iteration to recalculate the values of the tasks
def dps_step(x_t, timestep, y, digit_class, *, next_timestep, score_model, context_mask, alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab, A_torch, AT_torch, 
    iter_sirt, D, M, zeta, diffusion_step_noise_scale, num_diffusion_steps, noise=None):
    """Perform one reverse diffusion step with an SIRT data-consistency update.

    ``noise`` can be supplied to make the step deterministic, which is useful
    for testing. If it is omitted, standard Gaussian noise is sampled.
    """

    
    if x_t.ndim != 4:
        raise ValueError(f"x_t must have shape (B, C, H, W); got {tuple(x_t.shape)}.")

    if y.shape[0] != x_t.shape[0]:
        raise ValueError("x_t and y must have the same batch size.")

    if not 0 <= timestep < num_diffusion_steps:
        raise ValueError(f"timestep must be in [0, {num_diffusion_steps - 1}]; " f"got {timestep}.")

    if not -1 <= next_timestep < timestep:
        raise ValueError( "next_timestep must be -1 or lower than timestep; got timestep={timestep}, next_timestep={next_timestep}.")

     if next_timestep == -1:
        alpha_bar_next = torch.ones_like(alpha_bar_t)
    else:
        alpha_bar_next = alphabar_t[next_timestep]

    batch_size = x_t.shape[0]
    device = x_t.device
    dtype = x_t.dtype
    
    digit_class = _batch_vector( digit_class, batch_size=batch_size, device=device, dtype=torch.long, name="digit_class")
    context_mask = _batch_vector( context_mask, batch_size=batch_size, device=device, dtype=dtype, name="context_mask")

    # The model was trained with normalized times in (0, 1].
    t_input = torch.full( (batch_size,), (timestep + 1) / num_diffusion_steps, device=device, dtype=dtype)
    
    # This sampler uses the score model for inference; it does not
    # differentiate through the model.
    with torch.no_grad():
        eps_hat = score_model(x_t, digit_class, t_input, context_mask)
        score_value = - eps_hat / sqrtmab[timestep]

    if eps_hat.shape != x_t.shape:
        raise ValueError( "score_model must return a tensor with the same shape as x_t; " f"got {tuple(eps_hat.shape)} and {tuple(x_t.shape)}.")

    alpha_bar_t = alphabar_t[timestep]
    denominator = 1 - alpha_bar

    if torch.any(denominator <= 0):
        raise ValueError(f"alphabar_t[{timestep}] must be less than 1 for this update.")

    # Cumulative change in noise between timestep and next_timestep.
    alpha_jump = alpha_bar_t / alpha_bar_next
    beta_jump = 1 - alpha_jump

    # one step DPS 
    # new image based on the diffusion process (clean image).  Estimate the clean image x_0 from the predicted noise
    x_0 = (x_t + (1-alphabar_t[timestep])*score_value)/sqrtab[timestep]


    # posterior mean (last value of diffusion_step_noise_scale should be 0)
    # DDPM posterior mean for the transition x_t -> x_{t-1}.
    posterior_mean = ( torch.sqrt(alpha_jump) * (1 - alpha_bar_next) / denominator * x_t + torch.sqrt(alpha_bar_next) * beta_jump / denominator * x_0)
    posterior_variance = ( (1 - alpha_bar_next) / denominator * beta_jump)
    posterior_std = torch.sqrt(torch.clamp(posterior_variance, min=0.0))

    if noise is None:
        noise = torch.randn(x_t.shape,device=device,dtype=dtype,)
    elif noise.shape != x_t.shape:
        raise ValueError(
            f"noise must have shape {tuple(x_t.shape)}; got {tuple(noise.shape)}.")
    else:
        noise = noise.to(device=device, dtype=dtype)

    x_prev = posterior_mean + diffusion_step_noise_scale * posterior_std * noise

    # Reconstruction step (make sure the image looks similar to the data)
    for k in iter_sirt:
        _ , data_consistency_update = sirt_method(A_torch, AT_torch, x_0, y, D, M, zeta)
        x_0 = x_prev + data_consistency_update
    
    return x_prev.detach(), x_0.detach()



def dps_reconstruct(y, digit_class, *, score_model, alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab, 
    context_mask, A_torch, AT_torch, iter_sirt, D, M, image_shape, num_steps, zeta_scale, diffusion_step_noise_scale, generator=None):

    """Run a complete DPS reconstruction and return the reconstructed images.

    Parameters
    ----------
    y : torch.Tensor
        Measured sinograms, with batch dimension first.
    digit_class : int or torch.Tensor
        Class label, either shared across the batch or one label per image.
    score_model : callable
        Conditional diffusion model predicting the noise in ``x_t``.
    alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab : torch.Tensor
        Diffusion schedules loaded from the trained model checkpoint. They
        must share a device and have the same length. The final schedule
        entry is reserved by the training schedule, so the sampler uses
        ``len(alpha_t) - 1`` diffusion timesteps.
    context_mask : float or torch.Tensor
        Context mask, either shared across the batch or one value per image.
    A_torch, AT_torch : callable
        Forward and transpose CT operators.
    D, M : torch.Tensor
        SIRT normalization tensors.
    image_shape : sequence[int]
        Image shape as ``(H, W)``, ``(C, H, W)``, or ``(B, C, H, W)``.
    num_steps : int
        Number of reverse diffusion steps. Must be between 1 and the number
        of available diffusion timesteps.
    zeta_scale, diffusion_step_noise_scale : float
        Maximum SIRT correction and Gaussian noise scales.
    generator : torch.Generator, optional
        Random generator used to initialize the image and sample step noise.
    """

    #checks
    if not isinstance(y, torch.Tensor) or y.ndim < 2:
        raise ValueError("y must be a tensor with a batch dimension.")

    if y.shape[0] == 0:
        raise ValueError("y must contain at least one sample.")

    schedules = {
        "alpha_t": alpha_t,
        "beta_t": beta_t,
        "alphabar_t": alphabar_t,
        "sqrtab": sqrtab,
        "sqrtmab": sqrtmab,
    }

    for name, schedule in schedules.items():
        if not isinstance(schedule, torch.Tensor) or schedule.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional tensor.")

    schedule_lengths = {schedule.numel() for schedule in schedules.values()}
    if len(schedule_lengths) != 1:
        lengths = {name: schedule.numel() for name, schedule in schedules.items()}
        raise ValueError(f"Diffusion schedules must have equal lengths; got {lengths}.")

    schedule_devices = {schedule.device for schedule in schedules.values()}
    if schedule_devices != {y.device}:
        raise ValueError("y and all diffusion schedules must be on the same device.")

    # ddpm_schedules creates T + 1 values; the sampler uses indices 0 ... T-1.
    num_diffusion_steps = alpha_t.numel() - 1

    if num_diffusion_steps < 1:
        raise ValueError("Diffusion schedules must contain at least two entries.")

    if not isinstance(num_steps, int) or isinstance(num_steps, bool):
        raise TypeError("num_steps must be an integer.")

    if not 1 <= num_steps <= num_diffusion_steps:
        raise ValueError(
            f"num_steps must be between 1 and {num_diffusion_steps}; "
            f"got {num_steps}."
        )

    if zeta_scale < 0 or diffusion_step_noise_scale < 0:
        raise ValueError("zeta_scale and diffusion_step_noise_scale must be non-negative.")


    batch_size = y.shape[0]
    shape = _image_batch_shape(image_shape, batch_size)


    # this line assure that if you want to iterate less than the diffusion number of steps you take the correct iterations.
    # With one requested step, start atthe noisiest available timestep.
    if num_steps == 1:
        timesteps = [num_diffusion_steps - 1]
    else:
        timesteps = np.linspace( 0, num_diffusion_steps - 1, num_steps,).astype(int).tolist()

    iters = np.unique(np.linspace(0, num_diffusion_steps-1, num_steps).astype(int))
    

    #The schedules are indexed by sampling position, not by diffusion
    # timestep. In reverse order, both strengths decrease toward zero.
    zeta_schedule = torch.linspace(0.0, zeta_scale, num_steps)
    diffusion_step_noise_schedule = torch.linspace(0.0, diffusion_step_noise_scale, num_steps)
    
    # initilize the image
    x = torch.randn((batch_size, 1, 28, 28), device=device)

    #DPS 
    # Process selected timesteps from highest noise to lowest noise.
    for schedule_index in reversed(range(len(timesteps))):
        timestep = timesteps[schedule_index]

        if schedule_index > 0:
            next_timestep = timesteps[schedule_index - 1]
        else:
            next_timestep = -1

        #this is for reproducibilty
        step_noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)

        #use function for one step
        x, _ = dps_step(
            x,
            timestep,
            y,
            digit_class,
            next_timestep=next_timestep,
            score_model=score_model,
            context_mask=context_mask,
            alpha_t=alpha_t,
            beta_t=beta_t,
            alphabar_t=alphabar_t,
            sqrtab=sqrtab,
            sqrtmab=sqrtmab,
            A_torch=A_torch,
            AT_torch=AT_torch,
            iter_sirt =iter_sirt,
            D=D,
            M=M,
            zeta=zeta_schedule[schedule_index],
            diffusion_step_noise_scale=diffusion_step_noise_schedule[schedule_index],
            num_diffusion_steps=num_diffusion_steps,
            noise=step_noise
        )

    return x




    
from collections.abc import Sequence

import numpy as np
import torch

from multitask_ct.ct.sirt import sirt_method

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


# * in the parameters is to call parameter by name no by position, because there are many parameters to not mess up

#one step of DPS. This function is necessary because in the whole pipeline we might need to stop DPS i an iteration to recalculate the values of the tasks
def dps_step(x_t, timestep, y, digit_class, *, next_timestep, score_model, context_mask, alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab, A_torch, AT_torch, 
            iter_sirt, D, M, zeta, diffusion_step_noise_scale, num_diffusion_steps, correction_method="sirt", noise=None,):
    """
    Perform one reverse diffusion step with data correction.

    Estimate the clean image from the predicted diffusion noise and
    compute the DDPM posterior transition to the selected timestep.

    Data correction can use either iterative SIRT updates or the
    gradient of the measurement loss with respect to the noisy image.

    Parameters
    ----------
    x_t : torch.Tensor
        Current noisy images with shape (B, C, H, W).
    timestep : int
        Current diffusion timestep.
    y : torch.Tensor
        Measured sinograms with batch dimension first.
    digit_class : int or torch.Tensor
        Class conditioning for the diffusion model.
    next_timestep : int
        Destination timestep. Use -1 for the clean image.
    score_model : callable
        Conditional diffusion model that predicts noise.
    context_mask : float or torch.Tensor
        Context conditioning for the diffusion model.
    alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab : torch.Tensor
        Diffusion schedules.
    A_torch, AT_torch : callable
        Forward projection and transpose operators.
    iter_sirt : int
        Number of SIRT iterations per step. Used in SIRT mode.
    D, M : torch.Tensor
        SIRT normalization weights.
    zeta : float or torch.Tensor
        SIRT relaxation parameter or base gradient correction weight.
        In gradient mode, the weight is divided by the residual norm.
    diffusion_step_noise_scale : float or torch.Tensor
        Multiplier for the posterior noise standard deviation.
    num_diffusion_steps : int
        Number of available diffusion timesteps.
    correction_method : {"sirt", "gradient"}, default="sirt"
        Data correction method.
    noise : torch.Tensor or None, optional
        Gaussian noise supplied for deterministic testing.
        Sampled internally when omitted.

    Returns
    -------
    torch.Tensor
        Corrected image at the destination timestep.

    Notes
    -----
    SIRT updates are computed on the estimated clean image and added
    to the reverse diffusion proposal.

    Gradient correction differentiates the squared measurement loss
    with respect to x_t and normalizes the update by the residual norm.

    The gradient mode requires differentiable diffusion and projection
    operations.
    """

    # ========================================================
    # 1. Check inputs
    # ========================================================

    if x_t.ndim != 4:
        raise ValueError(f"x_t must have shape (B, C, H, W); got {tuple(x_t.shape)}.")

    if y.shape[0] != x_t.shape[0]:
        raise ValueError( "x_t and y must have the same batch size.")

    if not 0 <= timestep < num_diffusion_steps:
        raise ValueError( f"Invalid timestep: {timestep}.")

    if not -1 <= next_timestep < timestep:
        raise ValueError( "next_timestep must be -1 or lower than timestep.")

    if correction_method not in ("sirt", "gradient"):
        raise ValueError( "correction_method must be 'sirt' or 'gradient'.")

    # ========================================================
    # 2. Prepare model inputs
    # ========================================================

    batch_size = x_t.shape[0]
    device = x_t.device
    dtype = x_t.dtype

    digit_class = _batch_vector(digit_class,batch_size=batch_size,device=device,dtype=torch.long,name="digit_class")
    context_mask = _batch_vector( context_mask, batch_size=batch_size, device=device, dtype=dtype, name="context_mask")
    t_input = torch.full( (batch_size,), (timestep + 1) / num_diffusion_steps, device=device, dtype=dtype)

    # ========================================================
    # 3. Estimate the clean image
    # ========================================================

    if correction_method == "gradient":

        # We need derivatives with respect to x_t.
        x_t_grad = x_t.detach().requires_grad_(True)

        with torch.enable_grad():

            # Predict diffusion noise.
            eps_hat = score_model( x_t_grad, digit_class, t_input, context_mask)

            if eps_hat.shape != x_t.shape:
                raise ValueError("score_model must return a tensor with the same shape as x_t.")

            # Convert predicted noise into score.
            score_value = -eps_hat / sqrtmab[timestep]

            # Estimate the clean image.
            x_0_hat = ( x_t_grad + (1.0 - alphabar_t[timestep]) * score_value) / sqrtab[timestep]

            # =================================================
            # 4A. Original DPS gradient correction
            # =================================================

            # Project the estimated clean image.
            y_hat = A_torch(x_0_hat)

            # Compute the measurement residual.
            residual = y - y_hat

            # Squared L2 data fidelity loss.
            loss = torch.sum(residual**2)
            residual_norm = torch.linalg.vector_norm(residual.reshape(batch_size, -1), dim=1).detach().clamp_min(1e-8)
            residual_norm = residual_norm.reshape(batch_size, 1, 1, 1)

            # Differentiate the loss with respect to x_t.
            data_gradient = torch.autograd.grad( outputs=loss, inputs=x_t_grad)[0]

        # We have obtained the gradient.
        # The rest of the sampling step does not need it.
        x_0_hat = x_0_hat.detach()
        data_gradient = data_gradient.detach()

    else:

        # SIRT does not require differentiating through
        # the diffusion model.
        with torch.no_grad():

            eps_hat = score_model( x_t, digit_class, t_input, context_mask)

            if eps_hat.shape != x_t.shape:
                raise ValueError("score_model must return a tensor with the same shape as x_t.")

            score_value = -eps_hat / sqrtmab[timestep]

            x_0_hat = ( x_t + (1.0 - alphabar_t[timestep]) * score_value) / sqrtab[timestep]

    # ========================================================
    # 5. Compute diffusion transition
    # ========================================================

    with torch.no_grad():

        alpha_bar_t = alphabar_t[timestep]

        denominator = 1.0 - alpha_bar_t

        if denominator <= 0:
            raise ValueError("alpha_bar_t must be less than 1.")

        if next_timestep == -1:
            alpha_bar_next = torch.ones_like(alpha_bar_t)
        else:
            alpha_bar_next = alphabar_t[next_timestep]

        # Cumulative diffusion coefficients (obtained from DDPM equations)
        alpha_jump = alpha_bar_t / alpha_bar_next
        beta_jump = 1.0 - alpha_jump

        # Posterior mean
        posterior_mean = ( torch.sqrt(alpha_jump) * (1.0 - alpha_bar_next) / denominator * x_t.detach()
            + torch.sqrt(alpha_bar_next) * beta_jump / denominator * x_0_hat )

        # Posterior variance
        posterior_variance = ( (1.0 - alpha_bar_next) / denominator * beta_jump)

        # Posterior standard deviation
        posterior_std = torch.sqrt(torch.clamp(posterior_variance,min=0.0))

        # ====================================================
        # 6. Sample diffusion noise
        # ====================================================

        if noise is None:

            noise = torch.randn( x_t.shape, device=device, dtype=dtype)

        elif noise.shape != x_t.shape:

            raise ValueError(f"noise must have shape {tuple(x_t.shape)}; got {tuple(noise.shape)}.")

        else:

            noise = noise.to(device=device, dtype=dtype)

        # ====================================================
        # 7. Diffusion proposal
        # ====================================================

        x_next = (posterior_mean+ diffusion_step_noise_scale * posterior_std * noise)

        # ====================================================
        # 8A. SIRT correction
        # ====================================================

        if correction_method == "sirt":

            for k in range(iter_sirt):

                x_0_hat, data_consistency_update = sirt_method( A_torch, AT_torch, x_0_hat, y, D, M, zeta)

                x_next = x_next + data_consistency_update

        # ====================================================
        # 8B. Original DPS gradient correction
        # ====================================================

        elif correction_method == "gradient":

            x_next = x_next - (zeta/residual_norm) * data_gradient


    return x_next.detach()



def dps_reconstruct(y, digit_class, *, score_model, alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab, 
    context_mask, A_torch, AT_torch, iter_sirt, D, M, image_shape, num_steps, zeta_scale, zeta_bool, 
    diffusion_step_noise_scale, diff_step_bool= False, correction_method="sirt", generator=None):

    """
    Reconstruct images from measured sinograms using reverse diffusion.

    Run a sequence of DPS steps over the selected diffusion timesteps.
    Each step combines a diffusion transition with either SIRT or
    gradient-based data correction.

    Parameters
    ----------
    y : torch.Tensor
        Measured sinograms with batch dimension first.
    digit_class : int or torch.Tensor
        Class conditioning for the diffusion model.
    score_model : callable
        Conditional diffusion model that predicts noise.
    alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab : torch.Tensor
        Diffusion schedules from the trained model.
    context_mask : float or torch.Tensor
        Context conditioning for the diffusion model.
    A_torch, AT_torch : callable
        Forward projection and transpose operators.
    iter_sirt : int
        Number of SIRT iterations per diffusion step.
    D, M : torch.Tensor
        SIRT normalization weights.
    image_shape : sequence[int]
        Requested image shape. The current implementation initializes
        images with shape (B, 1, 28, 28).
    num_steps : int
        Number of reverse diffusion steps to perform.
    zeta_scale : float
        Base weight for data correction.
    zeta_bool : bool
        Whether to decrease the base correction weight over the
        reverse diffusion process.
    diffusion_step_noise_scale : float
        Base multiplier for the posterior noise standard deviation.
    diff_step_bool : bool, default=False
        Whether to decrease the noise multiplier over the reverse
        diffusion process.
    correction_method : {"sirt", "gradient"}, default="sirt"
        Data correction method used at each step.
    generator : torch.Generator or None, optional
        Random generator used for initial and step noise.

    Returns
    -------
    torch.Tensor
        Reconstructed images with shape (B, 1, 28, 28).

    Notes
    -----
    In gradient mode, the correction weight is normalized by the
    measurement residual norm at each step.

    In SIRT mode, the correction uses the selected relaxation weight
    and the SIRT normalization tensors.
    """
    
    #checks
    if not isinstance(y, torch.Tensor) or y.ndim < 2:
        raise ValueError("y must be a tensor with a batch dimension.")

    device = y.device

    if y.shape[0] == 0:
        raise ValueError("y must contain at least one sample.")

    schedules = {"alpha_t": alpha_t, "beta_t": beta_t, "alphabar_t": alphabar_t, "sqrtab": sqrtab, "sqrtmab": sqrtmab}

    for name, schedule in schedules.items():
        if not isinstance(schedule, torch.Tensor) or schedule.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional tensor.")

    schedule_lengths = {schedule.numel() for schedule in schedules.values()}
    if len(schedule_lengths) != 1:
        lengths = {name: schedule.numel() for name, schedule in schedules.items()}
        raise ValueError(f"Diffusion schedules must have equal lengths; got {lengths}.")

    schedule_devices = {schedule.device for schedule in schedules.values()}
    if schedule_devices != {device}:
        raise ValueError("y and all diffusion schedules must be on the same device.")

    # ddpm_schedules creates T + 1 values; the sampler uses indices 0 ... T-1.
    num_diffusion_steps = alpha_t.numel() - 1

    if num_diffusion_steps < 1:
        raise ValueError("Diffusion schedules must contain at least two entries.")

    if not isinstance(num_steps, int) or isinstance(num_steps, bool):
        raise TypeError("num_steps must be an integer.")

    if not 1 <= num_steps <= num_diffusion_steps:
        raise ValueError(f"num_steps must be between 1 and {num_diffusion_steps}; got {num_steps}.")

    if zeta_scale < 0 or diffusion_step_noise_scale < 0:
        raise ValueError("zeta_scale and diffusion_step_noise_scale must be non-negative.")


    batch_size = y.shape[0]


    # this line assure that if you want to iterate less than the diffusion number of steps you take the correct iterations.
    # With one requested step, start atthe noisiest available timestep.
    if num_steps == 1:
        timesteps = [num_diffusion_steps - 1]
    else:
        timesteps = np.linspace(0, num_diffusion_steps - 1, num_steps).astype(int).tolist()

    #The schedules are indexed by sampling position, not by diffusion
    # timestep. In reverse order, both strengths decrease toward zero.
    if zeta_bool:
        zeta_schedule = torch.linspace(0.0, zeta_scale, num_steps)
    
    if diff_step_bool:
        diffusion_step_noise_schedule = torch.linspace(0.0, diffusion_step_noise_scale, num_steps)
    
    # initilize the image
    x = torch.randn((batch_size, 1, 28, 28), device=device, generator=generator)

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
        if zeta_bool:
            zeta=zeta_schedule[schedule_index]
        else:
            zeta=zeta_scale
            
        
        if diff_step_bool:
            diffusion_step_noise_scale = diffusion_step_noise_schedule[schedule_index]
        else:
            diffusion_step_noise_scale=diffusion_step_noise_scale
        

        #use function for one step
        x = dps_step(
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
            zeta=zeta,
            diffusion_step_noise_scale=diffusion_step_noise_scale,
            correction_method=correction_method,
            num_diffusion_steps=num_diffusion_steps,
            noise=step_noise)

    ## NO SE SI ESTE CLIPPING ESTA BIEN, PERO SI NO SE ME VAN DEL RANGO
    return x.clamp(0.0, 1.0)
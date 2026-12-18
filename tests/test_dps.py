import pytest
import torch

import multitask_ct.reconstruction.dps as dps


# ============================================================
# Fixtures and helpers
# ============================================================

@pytest.fixture
def schedules():
    """Small, deterministic diffusion schedule."""
    T = 6

    beta_t = torch.linspace(0.01, 0.07, T + 1, dtype=torch.float64)

    alpha_t = 1.0 - beta_t
    alphabar_t = torch.cumprod(alpha_t, dim=0)

    return {
        "alpha_t": alpha_t,
        "beta_t": beta_t,
        "alphabar_t": alphabar_t,
        "sqrtab": torch.sqrt(alphabar_t),
        "sqrtmab": torch.sqrt(1.0 - alphabar_t),
        "num_diffusion_steps": T,
    }


@pytest.fixture
def example_image():
    """Small image with known pixel values."""
    return torch.tensor(
        [[[[0.1, 0.3],
           [0.5, 0.7]]]],
        dtype=torch.float64,
    )


def identity(x):
    """Identity forward or transpose operator."""
    return x


def zero_score(x, digit, t, context_mask):
    """Model that predicts zero noise."""
    return torch.zeros_like(x)


def run_step(
    x_t,
    y,
    schedules,
    *,
    timestep,
    next_timestep,
    score_model=zero_score,
    noise=None,
    noise_scale=0.0,
    iter_sirt=0,
    zeta=0.0,
    A_torch=identity,
    AT_torch=identity,
    correction_method="sirt",
):
    if noise is None:
        noise = torch.zeros_like(x_t)

    return dps.dps_step(
        x_t=x_t,
        timestep=timestep,
        y=y,
        digit_class=0,
        next_timestep=next_timestep,
        score_model=score_model,
        context_mask=0.0,
        alpha_t=schedules["alpha_t"],
        beta_t=schedules["beta_t"],
        alphabar_t=schedules["alphabar_t"],
        sqrtab=schedules["sqrtab"],
        sqrtmab=schedules["sqrtmab"],
        A_torch=A_torch,
        AT_torch=AT_torch,
        iter_sirt=iter_sirt,
        D=torch.ones_like(x_t),
        M=torch.ones_like(y),
        zeta=zeta,
        diffusion_step_noise_scale=noise_scale,
        num_diffusion_steps=schedules["num_diffusion_steps"],
        correction_method=correction_method,
        noise=noise,
    )


# ============================================================
# 1. Recover the clean image estimate
# ============================================================
# this tests is for checking that the long mathematical equation in dps_step is correct 
# (because we are giving the exact noise in all steps so we must recover the original image)
def test_recovers_clean_image_from_known_noise( schedules, example_image):
    """
    If the model predicts the exact noise used in the forward
    diffusion process, the estimated clean image must match
    the original image.
    """
    timestep = 4
    x_0_true = example_image

    epsilon = torch.tensor([[[[0.2, -0.5], [0.8, -0.1]]]], dtype=x_0_true.dtype)

    # Forward diffusion:
    # x_t = sqrt(alpha_bar_t) * x_0
    #       + sqrt(1 - alpha_bar_t) * epsilon
    x_t = ( schedules["sqrtab"][timestep] * x_0_true + schedules["sqrtmab"][timestep] * epsilon)

    def exact_score(x, digit, t, context_mask):
        return epsilon

    # Jump directly to the clean image.
    # No SIRT correction or additional noise.
    result = run_step(
        x_t,
        torch.zeros_like(x_t),
        schedules,
        timestep=timestep,
        next_timestep=-1,
        score_model=exact_score,
    )

    torch.testing.assert_close(
        result,
        x_0_true,
    )


# ============================================================
# 2. Standard adjacent DDPM transition
# ============================================================

def test_adjacent_transition_matches_ddpm(schedules, example_image):
    """
    For consecutive timesteps, the general jump formula
    must match the standard one-step DDPM formula.
    """
    timestep = 3
    next_timestep = 2

    x_t = example_image
    y = torch.zeros_like(x_t)

    epsilon = torch.full_like(x_t, 0.15)
    noise = torch.full_like(x_t, 0.4)
    noise_scale = 0.7

    def score_model(x, digit, t, context_mask):
        return epsilon

    result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=next_timestep,
        score_model=score_model,
        noise=noise,
        noise_scale=noise_scale,
    )

    alpha_t = schedules["alpha_t"][timestep]
    beta_t = schedules["beta_t"][timestep]
    alpha_bar_t = schedules["alphabar_t"][timestep]
    alpha_bar_prev = schedules["alphabar_t"][timestep - 1]

    # Estimate of the clean image.
    x_0_hat = (x_t - schedules["sqrtmab"][timestep] * epsilon) / schedules["sqrtab"][timestep]

    # Standard DDPM posterior mean.
    expected_mean = (torch.sqrt(alpha_t)* (1.0 - alpha_bar_prev)/ (1.0 - alpha_bar_t)* x_t
        + torch.sqrt(alpha_bar_prev)* beta_t/ (1.0 - alpha_bar_t)* x_0_hat)

    # Standard DDPM posterior variance.
    expected_variance = (beta_t* (1.0 - alpha_bar_prev)/ (1.0 - alpha_bar_t))

    expected = (expected_mean+ noise_scale * torch.sqrt(expected_variance) * noise)

    torch.testing.assert_close(result,expected)


# ============================================================
# 3. Transition between non-consecutive timesteps
# ============================================================

def test_skipped_transition_uses_selected_timestep( schedules, example_image):
    """
    A jump from t=4 to s=1 must use the cumulative change
    between those two timesteps.
    """
    timestep = 4
    next_timestep = 1

    x_t = example_image
    y = torch.zeros_like(x_t)

    epsilon = torch.full_like(x_t, -0.2)
    noise = torch.full_like(x_t, 0.3)
    noise_scale = 0.5

    def score_model(x, digit, t, context_mask):
        return epsilon

    result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=next_timestep,
        score_model=score_model,
        noise=noise,
        noise_scale=noise_scale,
    )

    alpha_bar_t = schedules["alphabar_t"][timestep]
    alpha_bar_next = schedules["alphabar_t"][next_timestep]

    # Compute the cumulative alpha directly from the
    # individual alpha values between s and t.
    alpha_jump = torch.prod( schedules["alpha_t"][next_timestep + 1:timestep + 1])

    beta_jump = 1.0 - alpha_jump

    x_0_hat = ( x_t - schedules["sqrtmab"][timestep] * epsilon) / schedules["sqrtab"][timestep]

    expected_mean = ( torch.sqrt(alpha_jump) * (1.0 - alpha_bar_next) / (1.0 - alpha_bar_t) * x_t
        + torch.sqrt(alpha_bar_next) * beta_jump / (1.0 - alpha_bar_t) * x_0_hat)

    expected_variance = ( beta_jump * (1.0 - alpha_bar_next) / (1.0 - alpha_bar_t))

    expected = ( expected_mean + noise_scale * torch.sqrt(expected_variance) * noise)

    torch.testing.assert_close( result, expected)

    # The result should differ from taking only one
    # adjacent step, 4 -> 3.
    adjacent_result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=timestep - 1,
        score_model=score_model,
        noise=noise,
        noise_scale=noise_scale,
    )

    assert not torch.allclose(result, adjacent_result)


# ============================================================
# 4. Final step must not add noise
# ============================================================

def test_final_step_has_no_random_noise( schedules, example_image):
    """
    The transition to the clean image must have zero
    posterior variance, even if noise is supplied.
    """
    timestep = 0
    next_timestep = -1

    x_t = example_image
    y = torch.zeros_like(x_t)

    result_a = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=next_timestep,
        noise=torch.zeros_like(x_t),
        noise_scale=10.0)

    result_b = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=next_timestep,
        noise=torch.full_like(x_t, 100.0),
        noise_scale=10.0,)

    # Different noise tensors must give the same result.
    torch.testing.assert_close( result_a, result_b,)

    # With a zero-score model, the clean estimate is
    # x_t / sqrt(alpha_bar_t).
    expected_x_0 = x_t / schedules["sqrtab"][timestep]

    torch.testing.assert_close( result_a, expected_x_0,)


# ============================================================
# 5. Supplied noise must have the expected effect
# ============================================================

def test_supplied_noise_has_expected_scale( schedules, example_image):
    """
    Changing only the supplied noise must change the result
    by noise_scale * posterior_std * noise.
    """
    timestep = 4
    next_timestep = 1

    x_t = example_image
    y = torch.zeros_like(x_t)

    noise_scale = 0.7

    noise_a = torch.zeros_like(x_t)
    noise_b = torch.ones_like(x_t)

    result_a = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=next_timestep,
        noise=noise_a,
        noise_scale=noise_scale,
    )

    result_b = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=next_timestep,
        noise=noise_b,
        noise_scale=noise_scale,
    )

    alpha_bar_t = schedules["alphabar_t"][timestep]
    alpha_bar_next = schedules["alphabar_t"][next_timestep]

    alpha_jump = torch.prod( schedules["alpha_t"][next_timestep + 1:timestep + 1])

    beta_jump = 1.0 - alpha_jump

    posterior_std = torch.sqrt( beta_jump * (1.0 - alpha_bar_next) / (1.0 - alpha_bar_t))

    expected_difference = ( noise_scale * posterior_std * (noise_b - noise_a))

    torch.testing.assert_close( result_b - result_a, expected_difference,)


# ============================================================
# 6. SIRT data-consistency correction
# ============================================================

def test_sirt_correction_reduces_residual( schedules, example_image):
    """
    With an identity operator and a stable SIRT weight,
    the corrected image must be closer to the measurement.
    """
    x_0_hat = example_image
    y = torch.full_like(x_0_hat, 0.9)

    timestep = 0

    # Construct x_t so that the clean estimate is x_0_hat
    # when the score model predicts zero noise.
    x_t = schedules["sqrtab"][timestep] * x_0_hat

    # No data correction.
    result_without_sirt = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        iter_sirt=1,
        zeta=0.0,
    )

    # One SIRT correction.
    result_with_sirt = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        iter_sirt=1,
        zeta=0.25,
    )

    # For A = A^T = identity and D = M = 1:
    # update = zeta * (y - x_0_hat)
    expected = x_0_hat + 0.25 * (y - x_0_hat)

    torch.testing.assert_close( result_without_sirt, x_0_hat)

    torch.testing.assert_close( result_with_sirt, expected)

    residual_without_sirt = torch.linalg.vector_norm( y - result_without_sirt)

    residual_with_sirt = torch.linalg.vector_norm( y - result_with_sirt)

    assert residual_with_sirt < residual_without_sirt


# ============================================================
# 7. Multiple SIRT iterations
# ============================================================

def test_multiple_sirt_iterations_update_clean_estimate(
    schedules,
    example_image,
):
    """
    Each SIRT iteration must use the clean estimate
    updated by the previous SIRT iteration.
    """
    x_0_hat = example_image
    y = torch.full_like(x_0_hat, 0.9)

    timestep = 0
    zeta = 0.25
    iter_sirt = 3

    x_t = schedules["sqrtab"][timestep] * x_0_hat

    estimates_seen = []

    def recording_forward_operator(x):
        estimates_seen.append(x.clone())
        return x

    result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        iter_sirt=iter_sirt,
        zeta=zeta,
        A_torch=recording_forward_operator,
        AT_torch=identity,
    )

    assert len(estimates_seen) == iter_sirt

    # First SIRT iteration uses the original estimate.
    torch.testing.assert_close( estimates_seen[0], x_0_hat,)

    # Second iteration must use the updated estimate.
    expected_second_estimate = ( x_0_hat + zeta * (y - x_0_hat))

    torch.testing.assert_close( estimates_seen[1], expected_second_estimate,)

    # Third iteration must use the estimate from
    # the second iteration.
    expected_third_estimate = ( expected_second_estimate + zeta * (y - expected_second_estimate))

    torch.testing.assert_close( estimates_seen[2], expected_third_estimate,)

    # For the identity operator, repeated SIRT updates
    # have a closed-form result.
    expected_result = ( y + (x_0_hat - y) * (1.0 - zeta) ** iter_sirt)

    torch.testing.assert_close(result,expected_result)


# ============================================================
# 8. Invalid timesteps
# ============================================================

@pytest.mark.parametrize(
    "timestep, next_timestep",
    [
        (-1, -1),   # Invalid current timestep.
        (6, 0),     # Outside the available schedule.
        (2, 2),     # Cannot stay at the same timestep.
        (2, 3),     # Cannot move forward.
        (2, -2),    # Invalid terminal index.
    ],
)
def test_rejects_invalid_timesteps(
    schedules,
    example_image,
    timestep,
    next_timestep,
):
    with pytest.raises(ValueError):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=timestep,
            next_timestep=next_timestep,
        )


# ============================================================
# 9. Invalid model output shape
# ============================================================

def test_rejects_wrong_score_shape(
    schedules,
    example_image,
):
    def wrong_score(x, digit, t, context_mask):
        return torch.zeros(
            1,
            dtype=x.dtype,
            device=x.device,
        )

    with pytest.raises(ValueError, match="same shape"):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=2,
            next_timestep=1,
            score_model=wrong_score,
        )


# ============================================================
# 10. Invalid noise shape
# ============================================================

def test_rejects_wrong_noise_shape(
    schedules,
    example_image,
):
    wrong_noise = torch.zeros(
        1, 1, 3, 3,
        dtype=example_image.dtype,
    )

    with pytest.raises(ValueError, match="noise must have shape"):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=2,
            next_timestep=1,
            noise=wrong_noise,
        )


# ============================================================
# 11. Reconstruction timestep selection
# ============================================================

def test_reconstruct_uses_selected_timesteps(
    schedules,
    monkeypatch,
):
    """
    Check that the reconstruction calls dps_step with
    the correct current and destination timesteps.
    """
    seen = []

    def fake_step(
        x_t,
        timestep,
        y,
        digit_class,
        *,
        next_timestep,
        **kwargs,
    ):
        seen.append((timestep, next_timestep))
        return x_t

    monkeypatch.setattr(
        dps,
        "dps_step",
        fake_step,
    )

    y = torch.zeros(
        2, 1, 28, 28,
        dtype=torch.float64,
    )

    result = dps.dps_reconstruct(
        y=y,
        digit_class=torch.tensor([1, 2]),
        score_model=zero_score,
        alpha_t=schedules["alpha_t"],
        beta_t=schedules["beta_t"],
        alphabar_t=schedules["alphabar_t"],
        sqrtab=schedules["sqrtab"],
        sqrtmab=schedules["sqrtmab"],
        context_mask=0.0,
        A_torch=identity,
        AT_torch=identity,
        iter_sirt=1,
        D=torch.ones_like(y),
        M=torch.ones_like(y),
        image_shape=(1, 28, 28),
        num_steps=3,
        zeta_scale=0.1,
        diffusion_step_noise_scale=0.0
    )

    # With T=6 and num_steps=3, the selected
    # timesteps are [0, 2, 5].
    assert seen == [
        (5, 2),
        (2, 0),
        (0, -1),
    ]

    assert result.shape == (2, 1, 28, 28)
    


# test to check that T4--> T1 is equal than doing T4--> T3-->T2-->T1
def test_direct_jump_matches_consecutive_steps_without_sirt(
    schedules,
    example_image,
):
    """
    Check that 4 -> 1 matches 4 -> 3 -> 2 -> 1
    when the clean image is known and the noises
    are coupled correctly.
    """

    x_0_true = example_image
    generator = torch.Generator().manual_seed(123)

    def sample_noise():
        return torch.randn(
            x_0_true.shape,
            dtype=x_0_true.dtype,
            device=x_0_true.device,
            generator=generator
        )

    # --------------------------------------------------------
    # 1. Create x_4 from a known clean image.
    # --------------------------------------------------------

    epsilon_forward = sample_noise()

    x_4 = (schedules["sqrtab"][4] * x_0_true + schedules["sqrtmab"][4] * epsilon_forward)

    # --------------------------------------------------------
    # 2. Perfect noise predictor.
    #    Recover the same x_0_true at every timestep.
    # --------------------------------------------------------

    def exact_score(x, digit, t, context_mask):
        timestep = (t * schedules["num_diffusion_steps"]).round().long() - 1

        sqrtab_t = schedules["sqrtab"][timestep]
        sqrtmab_t = schedules["sqrtmab"][timestep]

        sqrtab_t = sqrtab_t.reshape(-1, 1, 1, 1)
        sqrtmab_t = sqrtmab_t.reshape(-1, 1, 1, 1)

        return (x - sqrtab_t * x_0_true) / sqrtmab_t

    # --------------------------------------------------------
    # 3. Call the actual DPS implementation without SIRT.
    # --------------------------------------------------------

    def step(x, t, s, noise):
        y = torch.zeros_like(x)

        return dps.dps_step(
            x_t=x,
            timestep=t,
            y=y,
            digit_class=0,
            next_timestep=s,
            score_model=exact_score,
            context_mask=0.0,
            alpha_t=schedules["alpha_t"],
            beta_t=schedules["beta_t"],
            alphabar_t=schedules["alphabar_t"],
            sqrtab=schedules["sqrtab"],
            sqrtmab=schedules["sqrtmab"],
            A_torch=identity,
            AT_torch=identity,
            iter_sirt=0,
            D=torch.ones_like(x),
            M=torch.ones_like(y),
            zeta=0.0,
            diffusion_step_noise_scale=1.0,
            num_diffusion_steps=schedules[
                "num_diffusion_steps"
            ],
            noise=noise,
        )

    # --------------------------------------------------------
    # 4. Calculate the consecutive-step coefficients.
    #    Use the original DDPM formulas.
    # --------------------------------------------------------

    def adjacent_coefficients(t):
        alpha_t = schedules["alpha_t"][t]
        beta_t = schedules["beta_t"][t]

        alpha_bar_t = schedules["alphabar_t"][t]
        alpha_bar_prev = schedules["alphabar_t"][t - 1]

        a = ( torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))

        variance = ( beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t))

        sigma = torch.sqrt(variance)

        return a, sigma

    a_4, sigma_4 = adjacent_coefficients(4)
    a_3, sigma_3 = adjacent_coefficients(3)
    a_2, sigma_2 = adjacent_coefficients(2)

    # --------------------------------------------------------
    # 5. Generate independent noises for each adjacent step.
    # --------------------------------------------------------

    z_4 = sample_noise()
    z_3 = sample_noise()
    z_2 = sample_noise()

    # --------------------------------------------------------
    # 6. Execute the consecutive path.
    # --------------------------------------------------------

    x_3 = step(x_4, 4, 3, z_4)
    x_2 = step(x_3, 3, 2, z_3)
    x_1_consecutive = step(x_2, 2, 1, z_2)

    # --------------------------------------------------------
    # 7. Combine the noises analytically.
    # --------------------------------------------------------

    w_4 = a_2 * a_3 * sigma_4
    w_3 = a_2 * sigma_3
    w_2 = sigma_2

    sigma_combined = torch.sqrt(w_4**2 + w_3**2 + w_2**2)

    z_jump = ( w_4 * z_4 + w_3 * z_3 + w_2 * z_2) / sigma_combined

    # --------------------------------------------------------
    # 8. Independently calculate the jump variance.
    # --------------------------------------------------------

    alpha_jump = torch.prod(
        schedules["alpha_t"][2:5]
    )

    alpha_bar_4 = schedules["alphabar_t"][4]
    alpha_bar_1 = schedules["alphabar_t"][1]

    sigma_jump = torch.sqrt(
        (1.0 - alpha_bar_1)
        / (1.0 - alpha_bar_4)
        * (1.0 - alpha_jump)
    )

    # The combined noise must have the same variance
    # as the theoretical direct jump.
    torch.testing.assert_close(
        sigma_combined,
        sigma_jump,
    )

    # --------------------------------------------------------
    # 9. Execute the direct jump.
    # --------------------------------------------------------

    x_1_direct = step(
        x_4,
        4,
        1,
        z_jump,
    )

    # --------------------------------------------------------
    # 10. Compare both final images.
    # --------------------------------------------------------

    torch.testing.assert_close(
        x_1_direct,
        x_1_consecutive,
        rtol=1e-10,
        atol=1e-10,
    )


def test_gradient_matches_analytical_gradient(
    schedules,
    example_image,
):
    timestep = 3
    zeta = 0.1

    x_t = example_image
    y = torch.full_like(x_t, 0.9)

    # Estimate the clean image with a zero-noise prediction.
    x_0_hat = x_t / schedules["sqrtab"][timestep]

    # Analytical gradient with respect to x_t.
    expected_gradient = (
        2.0
        * (x_0_hat - y)
        / schedules["sqrtab"][timestep]
    )

    # Diffusion proposal without data correction.
    diffusion_result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        correction_method="sirt",
        iter_sirt=0,
    )

    # Apply the DPS gradient correction.
    gradient_result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        correction_method="gradient",
        zeta=zeta,
    )

    expected_result = (
        diffusion_result - zeta * expected_gradient
    )

    torch.testing.assert_close(
        gradient_result,
        expected_result,
    )


def test_gradient_through_score_model(
    schedules,
    example_image,
):
    timestep = 3
    zeta = 0.1
    model_weight = 0.2

    x_t = example_image
    y = torch.full_like(x_t, 0.9)

    def linear_score(x, digit, t, context_mask):
        return model_weight * x

    sqrtab_t = schedules["sqrtab"][timestep]
    sqrtmab_t = schedules["sqrtmab"][timestep]

    # Clean image estimate.
    x_0_hat = (
        x_t - sqrtmab_t * model_weight * x_t
    ) / sqrtab_t

    # Derivative of x_0_hat with respect to x_t.
    dx0_dxt = (
        1.0 - sqrtmab_t * model_weight
    ) / sqrtab_t

    # Analytical gradient.
    expected_gradient = (
        2.0 * (x_0_hat - y) * dx0_dxt
    )

    # Diffusion proposal without correction.
    diffusion_result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        score_model=linear_score,
        correction_method="sirt",
        iter_sirt=0,
    )

    # DPS gradient correction.
    gradient_result = run_step(
        x_t,
        y,
        schedules,
        timestep=timestep,
        next_timestep=-1,
        score_model=linear_score,
        correction_method="gradient",
        zeta=zeta,
    )

    expected_result = (
        diffusion_result - zeta * expected_gradient
    )

    torch.testing.assert_close(
        gradient_result,
        expected_result,
    )



def test_sirt_and_gradient_match_when_zeta_is_zero(
    schedules,
    example_image,
):
    x_t = example_image
    y = torch.full_like(x_t, 0.9)
    noise = torch.ones_like(x_t)

    result_sirt = run_step(
        x_t,
        y,
        schedules,
        timestep=4,
        next_timestep=1,
        correction_method="sirt",
        iter_sirt=1,
        zeta=0.0,
        noise=noise,
        noise_scale=1.0,
    )

    result_gradient = run_step(
        x_t,
        y,
        schedules,
        timestep=4,
        next_timestep=1,
        correction_method="gradient",
        zeta=0.0,
        noise=noise,
        noise_scale=1.0,
    )

    torch.testing.assert_close(
        result_sirt,
        result_gradient,
    )
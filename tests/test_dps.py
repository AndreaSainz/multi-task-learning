"""
Unit tests for diffusion posterior reconstruction.

The tests cover reverse diffusion transitions, SIRT corrections,
normalized DPS gradients, timestep selection, parameter schedules,
input validation, and reproducibility.

Controlled diffusion models and identity operators are used to
compare the implementation with analytical results.

These tests do not evaluate reconstruction quality with the
trained diffusion model or the real CT operators.
"""

import pytest
import torch

import multitask_ct.reconstruction.dps as dps


# ============================================================
# Fixtures and helpers
# ============================================================

@pytest.fixture
def schedules():
    """Create a small, deterministic diffusion schedule."""
    T = 6

    beta_t = torch.linspace(
        0.01, 0.07, T + 1, dtype=torch.float64
    )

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
    """Return a known image with shape (1, 1, 2, 2)."""
    return torch.tensor(
        [[[[0.1, 0.3],
           [0.5, 0.7]]]],
        dtype=torch.float64,
    )


def identity(x):
    """Identity projection operator."""
    return x


def zero_score(x, digit, t, context_mask):
    """Predict zero diffusion noise."""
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
    """Run one DPS step with controlled inputs."""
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


def run_reconstruction(schedules, **overrides):
    """Run reconstruction with controlled default parameters."""
    y = torch.zeros(2, 1, 28, 28)

    arguments = {
        "y": y,
        "digit_class": torch.tensor([1, 2]),
        "score_model": zero_score,
        "alpha_t": schedules["alpha_t"],
        "beta_t": schedules["beta_t"],
        "alphabar_t": schedules["alphabar_t"],
        "sqrtab": schedules["sqrtab"],
        "sqrtmab": schedules["sqrtmab"],
        "context_mask": 0.0,
        "A_torch": identity,
        "AT_torch": identity,
        "iter_sirt": 0,
        "D": torch.ones_like(y),
        "M": torch.ones_like(y),
        "image_shape": (1, 28, 28),
        "num_steps": 3,
        "zeta_scale": 0.1,
        "zeta_bool": False,
        "diffusion_step_noise_scale": 1.0,
        "diff_step_bool": False,
        "correction_method": "sirt",
    }

    arguments.update(overrides)

    return dps.dps_reconstruct(**arguments)


# ============================================================
# 1. Clean image estimation
# ============================================================

def test_recovers_clean_image_from_known_noise(
    schedules, example_image
):
    t = 4
    x_0 = example_image
    epsilon = torch.tensor(
        [[[[0.2, -0.5], [0.8, -0.1]]]],
        dtype=x_0.dtype,
    )

    x_t = (
        schedules["sqrtab"][t] * x_0
        + schedules["sqrtmab"][t] * epsilon
    )

    def exact_score(x, digit, time, context_mask):
        return epsilon

    result = run_step(
        x_t,
        torch.zeros_like(x_t),
        schedules,
        timestep=t,
        next_timestep=-1,
        score_model=exact_score,
    )

    torch.testing.assert_close(result, x_0)


# ============================================================
# 2. Consecutive DDPM transition
# ============================================================

def test_adjacent_transition_matches_ddpm(
    schedules, example_image
):
    t = 3
    x_t = example_image
    y = torch.zeros_like(x_t)

    epsilon = torch.full_like(x_t, 0.15)
    noise = torch.full_like(x_t, 0.4)
    noise_scale = 0.7

    def score_model(x, digit, time, context_mask):
        return epsilon

    result = run_step(
        x_t,
        y,
        schedules,
        timestep=t,
        next_timestep=t - 1,
        score_model=score_model,
        noise=noise,
        noise_scale=noise_scale,
    )

    alpha = schedules["alpha_t"][t]
    beta = schedules["beta_t"][t]
    ab_t = schedules["alphabar_t"][t]
    ab_prev = schedules["alphabar_t"][t - 1]

    x_0_hat = (
        x_t - schedules["sqrtmab"][t] * epsilon
    ) / schedules["sqrtab"][t]

    expected_mean = (
        torch.sqrt(alpha)
        * (1.0 - ab_prev)
        / (1.0 - ab_t)
        * x_t
        + torch.sqrt(ab_prev)
        * beta
        / (1.0 - ab_t)
        * x_0_hat
    )

    expected_std = torch.sqrt(
        beta * (1.0 - ab_prev) / (1.0 - ab_t)
    )

    expected = expected_mean + noise_scale * expected_std * noise

    torch.testing.assert_close(result, expected)


# ============================================================
# 3. Skipped transition
# ============================================================

def test_skipped_transition_uses_selected_timestep(
    schedules, example_image
):
    t = 4
    s = 1
    x_t = example_image
    y = torch.zeros_like(x_t)

    epsilon = torch.full_like(x_t, -0.2)
    noise = torch.full_like(x_t, 0.3)
    noise_scale = 0.5

    def score_model(x, digit, time, context_mask):
        return epsilon

    result = run_step(
        x_t,
        y,
        schedules,
        timestep=t,
        next_timestep=s,
        score_model=score_model,
        noise=noise,
        noise_scale=noise_scale,
    )

    ab_t = schedules["alphabar_t"][t]
    ab_s = schedules["alphabar_t"][s]

    # Independently compute the cumulative alpha product.
    alpha_jump = torch.prod(
        schedules["alpha_t"][s + 1:t + 1]
    )
    beta_jump = 1.0 - alpha_jump

    x_0_hat = (
        x_t - schedules["sqrtmab"][t] * epsilon
    ) / schedules["sqrtab"][t]

    expected_mean = (
        torch.sqrt(alpha_jump)
        * (1.0 - ab_s)
        / (1.0 - ab_t)
        * x_t
        + torch.sqrt(ab_s)
        * beta_jump
        / (1.0 - ab_t)
        * x_0_hat
    )

    expected_std = torch.sqrt(
        beta_jump * (1.0 - ab_s) / (1.0 - ab_t)
    )

    expected = expected_mean + noise_scale * expected_std * noise

    torch.testing.assert_close(result, expected)

    adjacent = run_step(
        x_t,
        y,
        schedules,
        timestep=t,
        next_timestep=t - 1,
        score_model=score_model,
        noise=noise,
        noise_scale=noise_scale,
    )

    assert not torch.allclose(result, adjacent)


# ============================================================
# 4. Final step
# ============================================================

def test_final_step_has_no_random_noise(
    schedules, example_image
):
    x_t = example_image
    y = torch.zeros_like(x_t)

    results = []

    for noise in (
        torch.zeros_like(x_t),
        torch.full_like(x_t, 100.0),
    ):
        results.append(
            run_step(
                x_t,
                y,
                schedules,
                timestep=0,
                next_timestep=-1,
                noise=noise,
                noise_scale=10.0,
            )
        )

    expected = x_t / schedules["sqrtab"][0]

    torch.testing.assert_close(results[0], results[1])
    torch.testing.assert_close(results[0], expected)


# ============================================================
# 5. Supplied noise scale
# ============================================================

def test_supplied_noise_has_expected_scale(
    schedules, example_image
):
    t = 4
    s = 1
    x_t = example_image
    y = torch.zeros_like(x_t)
    scale = 0.7

    noise_a = torch.zeros_like(x_t)
    noise_b = torch.ones_like(x_t)

    result_a = run_step(
        x_t, y, schedules,
        timestep=t,
        next_timestep=s,
        noise=noise_a,
        noise_scale=scale,
    )

    result_b = run_step(
        x_t, y, schedules,
        timestep=t,
        next_timestep=s,
        noise=noise_b,
        noise_scale=scale,
    )

    alpha_jump = torch.prod(
        schedules["alpha_t"][s + 1:t + 1]
    )

    ab_t = schedules["alphabar_t"][t]
    ab_s = schedules["alphabar_t"][s]

    posterior_std = torch.sqrt(
        (1.0 - alpha_jump)
        * (1.0 - ab_s)
        / (1.0 - ab_t)
    )

    expected_difference = (
        scale * posterior_std * (noise_b - noise_a)
    )

    torch.testing.assert_close(
        result_b - result_a,
        expected_difference,
    )


# ============================================================
# 6. Direct jump versus consecutive steps
# ============================================================

def test_direct_jump_matches_consecutive_steps_without_sirt(
    schedules, example_image
):
    x_0 = example_image
    generator = torch.Generator().manual_seed(123)

    def sample_noise():
        return torch.randn(
            x_0.shape,
            dtype=x_0.dtype,
            generator=generator,
        )

    x_4 = (
        schedules["sqrtab"][4] * x_0
        + schedules["sqrtmab"][4] * sample_noise()
    )

    # The oracle always reconstructs the same clean image.
    def exact_score(x, digit, t, context_mask):
        indices = (
            (t * schedules["num_diffusion_steps"])
            .round().long() - 1
        )

        sqrtab_t = schedules["sqrtab"][indices].reshape(
            -1, 1, 1, 1
        )
        sqrtmab_t = schedules["sqrtmab"][indices].reshape(
            -1, 1, 1, 1
        )

        return (x - sqrtab_t * x_0) / sqrtmab_t

    def coefficients(t):
        ab_t = schedules["alphabar_t"][t]
        ab_prev = schedules["alphabar_t"][t - 1]

        a = (
            torch.sqrt(schedules["alpha_t"][t])
            * (1.0 - ab_prev)
            / (1.0 - ab_t)
        )

        sigma = torch.sqrt(
            schedules["beta_t"][t]
            * (1.0 - ab_prev)
            / (1.0 - ab_t)
        )

        return a, sigma

    a_4, sigma_4 = coefficients(4)
    a_3, sigma_3 = coefficients(3)
    a_2, sigma_2 = coefficients(2)

    z_4 = sample_noise()
    z_3 = sample_noise()
    z_2 = sample_noise()

    y = torch.zeros_like(x_0)

    x_3 = run_step(
        x_4, y, schedules,
        timestep=4, next_timestep=3,
        score_model=exact_score,
        noise=z_4, noise_scale=1.0,
    )

    x_2 = run_step(
        x_3, y, schedules,
        timestep=3, next_timestep=2,
        score_model=exact_score,
        noise=z_3, noise_scale=1.0,
    )

    consecutive = run_step(
        x_2, y, schedules,
        timestep=2, next_timestep=1,
        score_model=exact_score,
        noise=z_2, noise_scale=1.0,
    )

    # Combine the independent Gaussian noises.
    w_4 = a_2 * a_3 * sigma_4
    w_3 = a_2 * sigma_3
    w_2 = sigma_2

    sigma_combined = torch.sqrt(
        w_4**2 + w_3**2 + w_2**2
    )

    alpha_jump = torch.prod(schedules["alpha_t"][2:5])

    sigma_jump = torch.sqrt(
        (1.0 - schedules["alphabar_t"][1])
        / (1.0 - schedules["alphabar_t"][4])
        * (1.0 - alpha_jump)
    )

    torch.testing.assert_close(sigma_combined, sigma_jump)

    z_jump = (
        w_4 * z_4 + w_3 * z_3 + w_2 * z_2
    ) / sigma_combined

    direct = run_step(
        x_4, y, schedules,
        timestep=4, next_timestep=1,
        score_model=exact_score,
        noise=z_jump, noise_scale=1.0,
    )

    torch.testing.assert_close(
        direct, consecutive, rtol=1e-10, atol=1e-10
    )


# ============================================================
# 7. SIRT correction
# ============================================================

def test_sirt_correction_reduces_residual(
    schedules, example_image
):
    x_0 = example_image
    y = torch.full_like(x_0, 0.9)
    x_t = schedules["sqrtab"][0] * x_0

    without_correction = run_step(
        x_t, y, schedules,
        timestep=0,
        next_timestep=-1,
        correction_method="sirt",
        iter_sirt=1,
        zeta=0.0,
    )

    corrected = run_step(
        x_t, y, schedules,
        timestep=0,
        next_timestep=-1,
        correction_method="sirt",
        iter_sirt=1,
        zeta=0.25,
    )

    expected = x_0 + 0.25 * (y - x_0)

    torch.testing.assert_close(without_correction, x_0)
    torch.testing.assert_close(corrected, expected)

    assert torch.linalg.vector_norm(y - corrected) < (
        torch.linalg.vector_norm(y - without_correction)
    )


def test_multiple_sirt_iterations_update_estimate(
    schedules, example_image
):
    x_0 = example_image
    y = torch.full_like(x_0, 0.9)
    x_t = schedules["sqrtab"][0] * x_0

    seen = []
    zeta = 0.25
    iterations = 3

    def recording_operator(x):
        seen.append(x.clone())
        return x

    result = run_step(
        x_t, y, schedules,
        timestep=0,
        next_timestep=-1,
        correction_method="sirt",
        iter_sirt=iterations,
        zeta=zeta,
        A_torch=recording_operator,
    )

    assert len(seen) == iterations

    for k in range(iterations):
        expected_input = y + (x_0 - y) * (1.0 - zeta)**k
        torch.testing.assert_close(seen[k], expected_input)

    expected = y + (x_0 - y) * (1.0 - zeta)**iterations

    torch.testing.assert_close(result, expected)


# ============================================================
# 8. Normalized DPS gradient
# ============================================================

def test_gradient_matches_normalized_analytical_gradient(
    schedules, example_image
):
    t = 3
    zeta = 0.1
    x_t = example_image
    y = torch.full_like(x_t, 0.9)

    x_0_hat = x_t / schedules["sqrtab"][t]

    gradient = (
        2.0 * (x_0_hat - y) / schedules["sqrtab"][t]
    )

    residual_norm = torch.linalg.vector_norm(
        y - x_0_hat
    ).clamp_min(1e-8)

    result = run_step(
        x_t, y, schedules,
        timestep=t,
        next_timestep=-1,
        correction_method="gradient",
        zeta=zeta,
    )

    expected = x_0_hat - zeta * gradient / residual_norm

    torch.testing.assert_close(result, expected)


def test_gradient_through_score_model(
    schedules, example_image
):
    t = 3
    zeta = 0.1
    model_weight = 0.2

    x_t = example_image
    y = torch.full_like(x_t, 0.9)

    def linear_score(x, digit, time, context_mask):
        return model_weight * x

    coefficient = (
        1.0 - schedules["sqrtmab"][t] * model_weight
    ) / schedules["sqrtab"][t]

    x_0_hat = coefficient * x_t

    gradient = 2.0 * (x_0_hat - y) * coefficient

    residual_norm = torch.linalg.vector_norm(
        y - x_0_hat
    ).clamp_min(1e-8)

    result = run_step(
        x_t, y, schedules,
        timestep=t,
        next_timestep=-1,
        score_model=linear_score,
        correction_method="gradient",
        zeta=zeta,
    )

    expected = x_0_hat - zeta * gradient / residual_norm

    torch.testing.assert_close(result, expected)


def test_gradient_normalization_is_independent_per_image(
    schedules, example_image
):
    x_t = example_image.repeat(2, 1, 1, 1)

    y = torch.cat([
        torch.full_like(example_image, 0.9),
        torch.full_like(example_image, 5.0),
    ], dim=0)

    batched = run_step(
        x_t, y, schedules,
        timestep=3,
        next_timestep=-1,
        correction_method="gradient",
        zeta=0.1,
    )

    individual = []

    for i in range(2):
        individual.append(
            run_step(
                x_t[i:i + 1],
                y[i:i + 1],
                schedules,
                timestep=3,
                next_timestep=-1,
                correction_method="gradient",
                zeta=0.1,
            )
        )

    expected = torch.cat(individual, dim=0)

    torch.testing.assert_close(batched, expected)


def test_zero_residual_is_finite(
    schedules, example_image
):
    t = 3
    x_t = example_image

    y = x_t / schedules["sqrtab"][t]

    result = run_step(
        x_t, y, schedules,
        timestep=t,
        next_timestep=-1,
        correction_method="gradient",
        zeta=0.1,
    )

    assert torch.isfinite(result).all()
    torch.testing.assert_close(result, y)


def test_sirt_and_gradient_match_when_zeta_is_zero(
    schedules, example_image
):
    x_t = example_image
    y = torch.full_like(x_t, 0.9)
    noise = torch.ones_like(x_t)

    sirt_result = run_step(
        x_t, y, schedules,
        timestep=4,
        next_timestep=1,
        correction_method="sirt",
        iter_sirt=1,
        zeta=0.0,
        noise=noise,
        noise_scale=1.0,
    )

    gradient_result = run_step(
        x_t, y, schedules,
        timestep=4,
        next_timestep=1,
        correction_method="gradient",
        zeta=0.0,
        noise=noise,
        noise_scale=1.0,
    )

    torch.testing.assert_close(sirt_result, gradient_result)


# ============================================================
# 9. Input validation
# ============================================================

@pytest.mark.parametrize(
    "timestep, next_timestep",
    [(-1, -1), (6, 0), (2, 2), (2, 3), (2, -2)],
)
def test_rejects_invalid_timesteps(
    schedules, example_image, timestep, next_timestep
):
    with pytest.raises(ValueError):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=timestep,
            next_timestep=next_timestep,
        )


def test_rejects_wrong_score_shape(
    schedules, example_image
):
    def wrong_score(x, digit, t, context_mask):
        return torch.zeros(1, dtype=x.dtype, device=x.device)

    with pytest.raises(ValueError, match="same shape"):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=2,
            next_timestep=1,
            score_model=wrong_score,
        )


def test_rejects_wrong_noise_shape(
    schedules, example_image
):
    with pytest.raises(ValueError, match="noise must have shape"):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=2,
            next_timestep=1,
            noise=torch.zeros(1, 1, 3, 3),
        )


def test_rejects_invalid_correction_method(
    schedules, example_image
):
    with pytest.raises(ValueError, match="correction_method"):
        run_step(
            example_image,
            torch.zeros_like(example_image),
            schedules,
            timestep=2,
            next_timestep=1,
            correction_method="invalid",
        )


# ============================================================
# 10. Reconstruction schedules
# ============================================================

@pytest.mark.parametrize("scheduled", [False, True])
def test_reconstruction_zeta_schedule(
    schedules, monkeypatch, scheduled
):
    seen = []

    def fake_step(x_t, timestep, y, digit_class, **kwargs):
        seen.append((
            timestep,
            kwargs["next_timestep"],
            float(kwargs["zeta"]),
            kwargs["correction_method"],
        ))
        return x_t

    monkeypatch.setattr(dps, "dps_step", fake_step)

    result = run_reconstruction(
        schedules,
        zeta_bool=scheduled,
        zeta_scale=0.2,
        correction_method="gradient",
    )

    assert [(t, s) for t, s, _, _ in seen] == [
        (5, 2), (2, 0), (0, -1)
    ]

    expected = [0.2, 0.1, 0.0] if scheduled else [0.2] * 3

    assert [z for _, _, z, _ in seen] == pytest.approx(expected)
    assert all(method == "gradient" for _, _, _, method in seen)
    assert result.shape == (2, 1, 28, 28)


@pytest.mark.parametrize("scheduled", [False, True])
def test_reconstruction_noise_schedule(
    schedules, monkeypatch, scheduled
):
    seen = []

    def fake_step(x_t, timestep, y, digit_class, **kwargs):
        seen.append(float(kwargs["diffusion_step_noise_scale"]))
        return x_t

    monkeypatch.setattr(dps, "dps_step", fake_step)

    run_reconstruction(
        schedules,
        diff_step_bool=scheduled,
        diffusion_step_noise_scale=0.8,
    )

    expected = [0.8, 0.4, 0.0] if scheduled else [0.8] * 3

    assert seen == pytest.approx(expected)


# ============================================================
# 11. Reproducibility
# ============================================================

def test_reconstruction_is_reproducible(schedules):
    first = run_reconstruction(
        schedules,
        generator=torch.Generator().manual_seed(123),
    )

    second = run_reconstruction(
        schedules,
        generator=torch.Generator().manual_seed(123),
    )

    torch.testing.assert_close(first, second, rtol=0, atol=0)
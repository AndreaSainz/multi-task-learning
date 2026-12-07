import pytest
import torch

import multitask_ct.reconstruction.dps as dps


class ZeroScore:
    def __init__(self):
        self.calls = []

    def __call__(self, x, digit, t, context_mask):
        self.calls.append((x.clone(), digit.clone(), t.clone(), context_mask.clone()))
        return torch.zeros_like(x)


def no_data_update(A, AT, x, y, D, M, alpha):
    return x, torch.zeros_like(x)


def test_dps_step_returns_correct_clean_estimate_and_shape(
    diffusion_schedules,
    monkeypatch,
):
    monkeypatch.setattr(dps, "sirt_method", no_data_update)

    x_t = torch.ones(2, 1, 4, 4)
    y = torch.zeros_like(x_t)
    model = ZeroScore()

    x_prev, x_0 = dps.dps_step(
        x_t,
        timestep=2,
        y=y,
        digit_class=3,
        score_model=model,
        context_mask=0.0,
        alpha_t=diffusion_schedules["alpha_t"],
        beta_t=diffusion_schedules["beta_t"],
        alphabar_t=diffusion_schedules["alphabar_t"],
        sqrtab=diffusion_schedules["sqrtab"],
        sqrtmab=diffusion_schedules["sqrtmab"],
        A_torch=lambda x: x,
        AT_torch=lambda x: x,
        D=torch.ones_like(x_t),
        M=torch.ones_like(y),
        zeta=0.0,
        diffusion_step_noise_scale=0.0,
        num_diffusion_steps=diffusion_schedules["num_diffusion_steps"],
        noise=torch.zeros_like(x_t),
    )

    expected_x0 = x_t / diffusion_schedules["sqrtab"][2]

    assert x_prev.shape == x_t.shape
    assert x_0.shape == x_t.shape
    torch.testing.assert_close(x_0, expected_x0)
    assert model.calls[0][1].tolist() == [3, 3]
    assert model.calls[0][3].tolist() == [0.0, 0.0]


def test_dps_step_uses_supplied_noise(diffusion_schedules, monkeypatch):
    monkeypatch.setattr(dps, "sirt_method", no_data_update)

    x_t = torch.ones(1, 1, 2, 2)
    y = torch.zeros_like(x_t)
    noise = torch.full_like(x_t, 2.0)

    result_with_noise, _ = dps.dps_step(
        x_t, 2, y, 1,
        score_model=lambda x, c, t, m: torch.zeros_like(x),
        context_mask=1.0,
        alpha_t=diffusion_schedules["alpha_t"],
        beta_t=diffusion_schedules["beta_t"],
        alphabar_t=diffusion_schedules["alphabar_t"],
        sqrtab=diffusion_schedules["sqrtab"],
        sqrtmab=diffusion_schedules["sqrtmab"],
        A_torch=lambda x: x,
        AT_torch=lambda x: x,
        D=torch.ones_like(x_t),
        M=torch.ones_like(y),
        zeta=0.0,
        diffusion_step_noise_scale=0.1,
        num_diffusion_steps=4,
        noise=noise,
    )

    result_without_noise, _ = dps.dps_step(
        x_t, 2, y, 1,
        score_model=lambda x, c, t, m: torch.zeros_like(x),
        context_mask=1.0,
        alpha_t=diffusion_schedules["alpha_t"],
        beta_t=diffusion_schedules["beta_t"],
        alphabar_t=diffusion_schedules["alphabar_t"],
        sqrtab=diffusion_schedules["sqrtab"],
        sqrtmab=diffusion_schedules["sqrtmab"],
        A_torch=lambda x: x,
        AT_torch=lambda x: x,
        D=torch.ones_like(x_t),
        M=torch.ones_like(y),
        zeta=0.0,
        diffusion_step_noise_scale=0.0,
        num_diffusion_steps=4,
        noise=noise,
    )

    torch.testing.assert_close(
        result_with_noise - result_without_noise,
        torch.full_like(x_t, 0.2),
    )


@pytest.mark.parametrize("timestep", [-1, 4])
def test_dps_step_rejects_out_of_range_timestep(
    timestep, diffusion_schedules, monkeypatch
):
    monkeypatch.setattr(dps, "sirt_method", no_data_update)
    x = torch.zeros(1, 1, 2, 2)

    with pytest.raises(ValueError, match="timestep"):
        dps.dps_step(
            x, timestep, x, 0,
            score_model=lambda x, c, t, m: torch.zeros_like(x),
            context_mask=1.0,
            alpha_t=diffusion_schedules["alpha_t"],
            beta_t=diffusion_schedules["beta_t"],
            alphabar_t=diffusion_schedules["alphabar_t"],
            sqrtab=diffusion_schedules["sqrtab"],
            sqrtmab=diffusion_schedules["sqrtmab"],
            A_torch=lambda x: x,
            AT_torch=lambda x: x,
            D=torch.ones_like(x),
            M=torch.ones_like(x),
            zeta=0.0,
            diffusion_step_noise_scale=0.0,
            num_diffusion_steps=4,
            noise=torch.zeros_like(x),
        )


def test_dps_step_rejects_model_output_with_wrong_shape(
    diffusion_schedules, monkeypatch
):
    monkeypatch.setattr(dps, "sirt_method", no_data_update)
    x = torch.zeros(2, 1, 4, 4)

    with pytest.raises(ValueError, match="same shape"):
        dps.dps_step(
            x, 2, x, 1,
            score_model=lambda x, c, t, m: torch.zeros(1),
            context_mask=1.0,
            alpha_t=diffusion_schedules["alpha_t"],
            beta_t=diffusion_schedules["beta_t"],
            alphabar_t=diffusion_schedules["alphabar_t"],
            sqrtab=diffusion_schedules["sqrtab"],
            sqrtmab=diffusion_schedules["sqrtmab"],
            A_torch=lambda x: x,
            AT_torch=lambda x: x,
            D=torch.ones_like(x),
            M=torch.ones_like(x),
            zeta=0.0,
            diffusion_step_noise_scale=0.0,
            num_diffusion_steps=4,
            noise=torch.zeros_like(x),
        )


def test_dps_reconstruct_uses_descending_selected_timesteps(
    diffusion_schedules, monkeypatch
):
    seen = []

    def fake_step(x_t, timestep, y, digit_class, **kwargs):
        seen.append(timestep)
        return x_t, torch.zeros_like(x_t)

    monkeypatch.setattr(dps, "dps_step", fake_step)

    y = torch.zeros(2, 1, 5, 5)
    result = dps.dps_reconstruct(
        y,
        digit_class=torch.tensor([1, 2]),
        score_model=object(),
        alpha_t=diffusion_schedules["alpha_t"],
        beta_t=diffusion_schedules["beta_t"],
        alphabar_t=diffusion_schedules["alphabar_t"],
        sqrtab=diffusion_schedules["sqrtab"],
        sqrtmab=diffusion_schedules["sqrtmab"],
        context_mask=torch.zeros(2),
        A_torch=lambda x: x,
        AT_torch=lambda x: x,
        D=torch.ones(2, 1, 5, 5),
        M=torch.ones_like(y),
        image_shape=(1, 5, 5),
        num_steps=2,
        zeta_scale=0.1,
        diffusion_step_noise_scale=0.0,
        generator=torch.Generator().manual_seed(1),
    )

    assert result.shape == (2, 1, 5, 5)
    assert seen == [3, 0]
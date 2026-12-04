import pytest
import torch


@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def diffusion_schedules(device):
    """Small deterministic DDPM schedules for DPS unit tests."""
    num_steps = 4
    beta = torch.linspace(0.01, 0.04, num_steps + 1, device=device)
    alpha = 1.0 - beta
    alpha_bar = torch.cumprod(alpha, dim=0)

    return {
        "alpha_t": alpha,
        "beta_t": beta,
        "alphabar_t": alpha_bar,
        "sqrtab": torch.sqrt(alpha_bar),
        "sqrtmab": torch.sqrt(1.0 - alpha_bar),
        "num_diffusion_steps": num_steps,
    }
import torch

from multitask_ct.models.classifier import CNNClassifier
from multitask_ct.models.denoiser import ResUNetDenoiser
from multitask_ct.models.localizator import CenterRegressor
from multitask_ct.models.score_unet import ContextUnet, ddpm_schedules
from multitask_ct.models.task1_model import ClassifierNet


def test_cnn_classifier_output_shape():
    model = CNNClassifier(num_classes=10).eval()
    x = torch.rand(2, 1, 28, 28)

    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()


def test_noise_aware_classifier_requires_noise_level():
    model = CNNClassifier(noise_aware=True).eval()
    x = torch.rand(2, 1, 28, 28)

    try:
        model(x)
    except ValueError as exc:
        assert "noise_level" in str(exc)
    else:
        raise AssertionError("Expected ValueError when noise_level is missing.")


def test_noise_aware_classifier_accepts_per_sample_noise():
    model = CNNClassifier(noise_aware=True).eval()
    x = torch.rand(2, 1, 28, 28)
    sigma = torch.tensor([0.1, 0.3])

    with torch.no_grad():
        logits = model(x, noise_level=sigma)

    assert logits.shape == (2, 10)


def test_denoiser_preserves_input_shape_for_odd_size():
    model = ResUNetDenoiser(in_channels=1, base_channels=8).eval()
    x = torch.rand(2, 1, 29, 31)

    with torch.no_grad():
        result = model(x)

    assert result.shape == x.shape
    assert torch.isfinite(result).all()


def test_center_regressor_returns_xy_inside_canvas():
    height, width = 100, 120
    model = CenterRegressor(height, width).eval()
    x = torch.rand(2, 1, height, width)

    with torch.no_grad():
        centres = model(x)

    assert centres.shape == (2, 2)
    assert torch.all(centres[:, 0] >= 0)
    assert torch.all(centres[:, 0] <= width - 1)
    assert torch.all(centres[:, 1] >= 0)
    assert torch.all(centres[:, 1] <= height - 1)


def test_canvas_classifier_output_shape():
    model = ClassifierNet(num_classes=10).eval()
    x = torch.rand(2, 1, 100, 100)

    with torch.no_grad():
        logits = model(x)

    assert logits.shape == (2, 10)


def test_context_unet_output_matches_input():
    model = ContextUnet(in_channels=1, n_feat=8, n_classes=10).eval()
    x = torch.rand(2, 1, 28, 28)
    labels = torch.tensor([1, 9])
    time = torch.tensor([0.1, 0.9])
    context_mask = torch.zeros(2)

    with torch.no_grad():
        output = model(x, labels, time, context_mask)

    assert output.shape == x.shape


def test_ddpm_schedules_are_consistent():
    schedules = ddpm_schedules(beta1=1e-4, beta2=0.02, T=10)

    assert schedules["alpha_t"].shape == (11,)
    assert schedules["beta_t"].shape == (11,) if "beta_t" in schedules else True
    torch.testing.assert_close(
        schedules["alpha_t"],
        1.0 - schedules["sqrt_beta_t"] ** 2,
    )
    torch.testing.assert_close(
        schedules["alphabar_t"],
        torch.cumprod(schedules["alpha_t"], dim=0),
    )
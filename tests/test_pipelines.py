from types import SimpleNamespace

import torch

import multitask_ct.pipelines.pipelines as pipelines


def test_bayes_initial_ssim_history_matches_initial_image(monkeypatch, tmp_path):
    monkeypatch.setattr(
        pipelines,
        "sirt_step",
        lambda A, AT, x, y, alpha: (x + 0.1, torch.full_like(x, 0.1)),
    )
    monkeypatch.setattr(
        pipelines,
        "extract_crops",
        lambda image, centre: image,
    )

    def mean_metric(image, target, **kwargs):
        return image.flatten(1).mean(dim=1)

    monkeypatch.setattr(pipelines, "compute_psnr_results", mean_metric)
    monkeypatch.setattr(pipelines, "compute_ssim", mean_metric)

    x = torch.full((2, 1, 4, 4), 0.5)

    result = pipelines.inverse_gradient_only_pipeline(
        y=torch.zeros_like(x),
        x=x,
        A_torch=None,
        AT_torch=None,
        alpha=0.1,
        gamma=0.1,
        prior_gradient_noise_std=0.0,
        R_ini=1,
        R_min=1,
        R_max=1,
        I=0,
        decay_iters=0,
        H=4,
        W=4,
        x_true=torch.zeros_like(x),
        centre_true=torch.tensor([[1, 1], [2, 2]]),
        digit_true=torch.tensor([2, 4]),
        regularizer="bayes",
        batch_id=1,
        results_dir=tmp_path,
        name="test",
        accelerator=SimpleNamespace(is_main_process=False),
        verbose_images=False,
        verbose_metrics=False,
        verbose_convergence=False,
        verbose_gradient=False,
        logger=None,
        class_model=None,
        den_model=None,
    )

    ssim_history = result[-1]
    initial_metrics = ssim_history[0]

    torch.testing.assert_close(
        initial_metrics["ssim_x_class"],
        initial_metrics["ssim_x"],
    )
    torch.testing.assert_close(
        initial_metrics["ssim_x_deno"],
        initial_metrics["ssim_x"],
    )
    torch.testing.assert_close(
        initial_metrics["ssim_x_class_crop"],
        initial_metrics["ssim_x_crop"],
    )
    torch.testing.assert_close(
        initial_metrics["ssim_x_deno_crop"],
        initial_metrics["ssim_x_crop"],
    )
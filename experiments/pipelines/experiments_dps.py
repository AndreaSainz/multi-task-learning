"""
Evaluate DPS reconstruction quality and runtime.

Compare full and reduced diffusion schedules using the same
MNIST phantoms, sinograms and random seeds.

Results include per-image metrics, summary statistics,
reconstructed tensors and visual comparisons.
"""

import argparse
import json
import random
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import os
from accelerate import Accelerator
from multitask_ct.data.presets import DEFAULT_LOADER_CONFIG, MNIST_CT_60
from dataclasses import replace
from tomosipo.torch_support import to_autograd
from multitask_ct.ct.operators import ct_operator
from multitask_ct.ct.sirt import normalization_matrices
from multitask_ct.data.config import DatasetConfig
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.loading import create_data_loaders
from multitask_ct.utils.experiment_info import save_experiment_info
from multitask_ct.models.score_unet import ContextUnet, ddpm_schedules
from multitask_ct.reconstruction.dps import dps_reconstruct
from multitask_ct.utils.plots import images_plots
from multitask_ct.utils.metrics import compute_mse,compute_psnr_results,compute_ssim
from multitask_ct.utils.logger import setup_logger

torch.backends.cudnn.enabled = False


def plot_dps_comparison(
    ground_truth,
    reconstructions,
    steps_values,
    zeta_values,
    results_dir,
    name,
    batch_id,
):
    """Plot ground truth and DPS reconstructions for each configuration."""

    nrows = len(steps_values)
    ncols = len(zeta_values) + 1

    # Common intensity range, including the ground truth.
    images = [ground_truth, *reconstructions.values()]

    vmin = min(image.min().item() for image in images)
    vmax = max(image.max().item() for image in images)

    if vmin == vmax:
        vmax = vmin + 1e-6

    fig = plt.figure(
        figsize=(3 * ncols + 1, 2.7 * nrows),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(
        nrows,
        ncols + 1,
        width_ratios=[1] * ncols + [0.05],
    )

    for row, num_steps in enumerate(steps_values):

        # First column: ground truth.
        ax = fig.add_subplot(grid[row, 0])

        ax.imshow(
            ground_truth[0, 0].detach().cpu().numpy(),
            cmap="gray",
            vmin=vmin,
            vmax=vmax,
            interpolation="nearest",
        )

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_ylabel(
            f"Steps = {num_steps}",
            fontsize=12,
            labelpad=12,
        )

        if row == 0:
            ax.set_title("Ground Truth", fontsize=13)

        # Remaining columns: DPS reconstructions.
        for col, zeta in enumerate(zeta_values, start=1):

            ax = fig.add_subplot(grid[row, col])

            image = reconstructions[(num_steps, zeta)]

            im = ax.imshow(
                image[0, 0].detach().cpu().numpy(),
                cmap="gray",
                vmin=vmin,
                vmax=vmax,
                interpolation="nearest",
            )

            ax.set_xticks([])
            ax.set_yticks([])

            for spine in ax.spines.values():
                spine.set_visible(False)

            if row == 0:
                ax.set_title(
                    rf"$\zeta = {zeta:g}$",
                    fontsize=13,
                )

    # Shared colorbar spanning all rows.
    cax = fig.add_subplot(grid[:, -1])

    fig.colorbar(
        im,
        cax=cax,
        label="Pixel intensity",
    )

    fig.suptitle(
        f"DPS reconstruction — Batch {batch_id}",
        fontsize=16,
    )

    fig.savefig(
        os.path.join(
            results_dir,
            f"{batch_id}_comparison_{name}.png",
        ),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)




accelerator = Accelerator()
device = accelerator.device

# Dataset
data_config = replace(
    MNIST_CT_60,
    split="test",
    dimension=(28, 28),
    device=str(device))

loader_config = replace(
    DEFAULT_LOADER_CONFIG,
    batch_size=1,
    sample_count=10,
    validation_count=0,
    shuffle=False)

H, W = data_config.dimension
batch_size = loader_config.batch_size

# DPS parameters
correction_method = "gradient"  # "gradient" or "sirt"
zeta_values = [0.0, 0.01, 0.025, 0.05, 0.075, 0.1, 0.3, 0.5, 0.8, 1.0]
zeta_bool = False
iter_sirt = 1  # Only used when correction_method = "sirt"
diffusion_step_noise_scale = 1.0
diff_step_bool = False

# Full number of steps is obtained from the checkpoint.
reduced_steps = [100]

# Model
cdm_checkpoint = ("checkpoints/diffusion_model/model_39.pth")

# Seeds
seed = data_config.seed
torch.manual_seed(seed)
np.random.seed(seed)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

# Results
name = "dps_gradient_evaluation"

results_dir = f"experiments/Results/DPS/{name}"

os.makedirs(results_dir, exist_ok=True)
os.makedirs("logs", exist_ok=True)

logger = setup_logger("logs",name,accelerator=accelerator)


# ======================================================================
# CT operator and dataset
# ======================================================================

A = ct_operator( H, W, data_config.angle_range, data_config.num_angles, data_config.geometry)
A_torch = to_autograd( A, is_2d=True, num_extra_dims=2)
AT_torch = to_autograd( A.T, is_2d=True, num_extra_dims=2)

M, D = normalization_matrices( A_torch, AT_torch, 1, H, W, data_config.num_angles, device, num_extra_dims=2)
dataset = create_ct_dataset(A, data_config)

test_dataloader = create_data_loaders( dataset, loader_config, logger=logger, is_main_process=accelerator.is_main_process)


# ======================================================================
# Trained diffusion model
# ======================================================================

score_model = ContextUnet( in_channels=1, n_feat=128, n_classes=10)
checkpoint = torch.load( cdm_checkpoint, map_location="cpu")

alpha_t = checkpoint["alpha_t"].to(device)
beta_t = 1.0 - alpha_t
alphabar_t = checkpoint["alphabar_t"].to(device)
sqrtab = checkpoint["sqrtab"].to(device)
sqrtmab = checkpoint["sqrtmab"].to(device)

T_max = len(alpha_t) - 1

model_state = { k.replace("nn_model.", ""): v for k, v in checkpoint.items() if k.startswith("nn_model.")}

score_model.load_state_dict(model_state)
score_model = score_model.to(device)

score_model.eval()

for parameter in score_model.parameters():
    parameter.requires_grad_(False)


# ======================================================================
# Experiment parameters
# ======================================================================

steps_values = list(range(T_max, 50, -100))

if not steps_values:
    steps_values = [T_max]

if T_max > 50:
    steps_values.append(50)

if any(steps < 1 or steps > T_max for steps in steps_values):
    raise ValueError(f"All step counts must be between 1 and {T_max}.")

restoration_parameters = {
    "correction_method": correction_method,
    "zeta_values": zeta_values,
    "zeta_bool": zeta_bool,
    "steps_values": steps_values,
    "iter_sirt": iter_sirt,
    "diffusion_step_noise_scale": diffusion_step_noise_scale,
    "diff_step_bool": diff_step_bool}

logger.info(f"Available diffusion steps: {T_max}")
logger.info(f"Restoration parameters: {restoration_parameters}")

# ======================================================================
# Save experiment information
# ======================================================================

if accelerator.is_main_process:

    save_experiment_info(
        results_dir,
        experiment_type="dps_evaluation",
        experiment_name=name,
        dataset_config=data_config,
        loader_config=loader_config,
        model_info={
            "type": "conditional_diffusion_model",
            "cdm_checkpoint": cdm_checkpoint,
            "n_feat": 128},
        restoration_info={"method": "DPS",**restoration_parameters},
        training_info={"details": "Pretrained diffusion model."},
        notes=("Comparison of full and reduced diffusion schedules with different data correction weights."))


# ======================================================================
# Prepare evaluation data
# ======================================================================


# Generate each sinogram once and reuse it across configurations.
samples = []

for batch_id, batch in enumerate(test_dataloader):

    samples.append({
        "batch_id": batch_id,
        "ground_truth": batch["ground_truth_image"].detach().cpu(),
        "sinogram": batch["noisy_sinogram"].detach().cpu(),
        "label": batch["label"].detach().cpu(),
        "centre": batch["centre"].detach().cpu()})

logger.info(f"Number of evaluation images: {len(samples)}")



# ======================================================================
# DPS reconstruction experiments
# ======================================================================

results = {
    "gt_images": [],
    "gt_digits": [],
    "gt_centers": [],
    "sinograms": [],
    "model_images": [],
    "model_psnr": [],
    "model_ssim": [],
    "model_mse": [],
    "data_errors": [],
    "times": [],
    "parameters": restoration_parameters}

reconstructions = {}

records = []

for sample in samples:

    batch_id = sample["batch_id"]

    ground_truth = sample["ground_truth"].to(device)
    input_data = sample["sinogram"].to(device)
    labels = sample["label"].to(device)
    centres = sample["centre"].to(device)

    B = ground_truth.shape[0]

    results["gt_images"].append(ground_truth.cpu())
    results["gt_digits"].append(labels.cpu())
    results["gt_centers"].append(centres.cpu())
    results["sinograms"].append(input_data.cpu())

    images_dict = {"Ground truth": ground_truth}

    batch_images = []
    batch_psnr = []
    batch_ssim = []
    batch_mse = []
    batch_errors = []
    batch_times = []

    for num_steps in steps_values:

        for zeta in zeta_values:

            # Use the same initialization for each configuration.
            generator = torch.Generator(device=device)
            generator.manual_seed(seed + batch_id)

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            start = time.perf_counter()

            reconstruction = dps_reconstruct(
                y=input_data,
                digit_class=labels,
                score_model=score_model,
                alpha_t=alpha_t,
                beta_t=beta_t,
                alphabar_t=alphabar_t,
                sqrtab=sqrtab,
                sqrtmab=sqrtmab,
                context_mask=0.0,
                A_torch=A_torch,
                AT_torch=AT_torch,
                iter_sirt=iter_sirt,
                D=D,
                M=M,
                image_shape=(1, 28, 28),
                num_steps=num_steps,
                zeta_scale=zeta,
                zeta_bool=zeta_bool,
                diffusion_step_noise_scale=diffusion_step_noise_scale,
                diff_step_bool=diff_step_bool,
                correction_method=correction_method,
                generator=generator)

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            elapsed = time.perf_counter() - start

            if not torch.isfinite(reconstruction).all():
                raise ValueError(f"Non-finite reconstruction at batch {batch_id}, steps={num_steps}, zeta={zeta}.")

            reconstructions[(num_steps, zeta)] = (reconstruction.detach().cpu()
)

            # ==========================================================
            # Metrics
            # ==========================================================

            with torch.no_grad():

                mse = compute_mse( reconstruction, ground_truth)

                psnr = compute_psnr_results( reconstruction, ground_truth, max_val=1.0)

                ssim = compute_ssim( reconstruction, ground_truth, data_range=1.0)

                predicted_sinogram = A_torch(reconstruction)

                data_error = torch.linalg.vector_norm(input_data - predicted_sinogram).item()

            logger.info(
                f"Batch {batch_id} | "
                f"Steps {num_steps} | "
                f"Zeta {zeta} | "
                f"MSE {mse.mean().item():.6f} | "
                f"PSNR {psnr.mean().item():.2f} | "
                f"SSIM {ssim.mean().item():.4f} | "
                f"Time {elapsed:.2f}s")

            # ==========================================================
            # Store results
            # ==========================================================

            batch_images.append(reconstruction.detach().cpu())
            batch_psnr.append(psnr.detach().cpu())
            batch_ssim.append(ssim.detach().cpu())
            batch_mse.append(mse.detach().cpu())
            batch_errors.append(data_error)
            batch_times.append(elapsed)

            config_name = f"Steps={num_steps}, zeta={zeta:g}"

            images_dict[config_name] = reconstruction.detach().cpu()

            records.append({
                "batch_id": batch_id,
                "label": int(labels[0].item()),
                "steps": num_steps,
                "zeta": zeta,
                "method": correction_method,
                "mse": mse.mean().item(),
                "psnr": psnr.mean().item(),
                "ssim": ssim.mean().item(),
                "data_error": data_error,
                "time_seconds": elapsed})

    results["model_images"].append(batch_images)
    results["model_psnr"].append(batch_psnr)
    results["model_ssim"].append(batch_ssim)
    results["model_mse"].append(batch_mse)
    results["data_errors"].append(batch_errors)
    results["times"].append(batch_times)

    # ==============================================================
    # Save visual comparison
    # ==============================================================

    #images_plots(results_dir, name, batch_id, 0, images_dict)
    plot_dps_comparison(ground_truth=ground_truth, reconstructions=reconstructions, steps_values=steps_values, zeta_values=zeta_values, results_dir=results_dir, name=name, batch_id=batch_id)

    # Save progress after each batch.
    torch.save(results, os.path.join(results_dir, f"results_{name}.pt"))

    pd.DataFrame(records).to_csv( os.path.join(results_dir, "results.csv"), index=False)


# ======================================================================
# Final summary
# ======================================================================

results_df = pd.DataFrame(records)

summary = results_df.groupby(["steps", "zeta"])[ ["mse", "psnr", "ssim", "data_error", "time_seconds"]].agg(["mean", "std"])

summary.to_csv(os.path.join(results_dir, "summary.csv"))

logger.info("\nFinal results:")
logger.info("\n" + summary.to_string())

logger.info(f"Results saved in {results_dir}")











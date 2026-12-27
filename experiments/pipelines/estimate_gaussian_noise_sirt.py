"""Estimate the equivalent Gaussian noise of SIRT reconstructions."""

import csv
import math
from dataclasses import replace
from datetime import datetime
from itertools import product
from pathlib import Path

import torch

from torch.utils.data import DataLoader, Subset
from tomosipo.torch_support import to_autograd

from multitask_ct.ct.operators import ct_operator
from multitask_ct.ct.sirt import normalization_matrices, sirt_method
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.presets import MNIST_CT_60


# ---------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------

SEED = 29072000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SHAPE = (28, 28)

# Number of training images per digit.
IMAGES_PER_CLASS = 5

BATCH_SIZE = 5

# SIRT iterations at which we evaluate the reconstruction.
SIRT_ITERATIONS = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

# Number of projection angles.
NUM_ANGLES = [30, 60, 90]

# Angular ranges in degrees.
ANGLE_RANGES = [(0, 180),(0, 120)]

# Number of incident photons.
I_0_VALUES = [10**3, 10**4, 10**5, 10**6]

# Gaussian noise in the normalized sinogram.
SINOGRAM_NOISE_STDS = [0.0, 0.1, 0.2]

# SIRT relaxation parameter.
SIRT_ALPHAS = [0.1, 0.5, 1.0, 1.5]

#clipping to range [0,1] after SIRT
CLIP_EACH_STEP = True

CHECKPOINT_DIR = Path("checkpoints/sirt_noise_estimation")


# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------

def seed_everything(seed):
    """Set the PyTorch random seeds."""

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------
# Select MNIST images
# ---------------------------------------------------------------------

def select_indices(targets, images_per_class, seed):
    """Select the same number of training images for each digit."""

    generator = torch.Generator().manual_seed(seed)
    targets = torch.as_tensor(targets)
    indices = []

    for digit in range(10):

        digit_indices = torch.where(targets == digit)[0]
        permutation = torch.randperm(len(digit_indices),generator=generator)
        selected = digit_indices[permutation[:images_per_class]]
        indices.extend(selected.tolist())

    return indices


# ---------------------------------------------------------------------
# Reconstruction error
# ---------------------------------------------------------------------

def calculate_error(reconstruction, ground_truth):
    """
    Calculate the MSE and mean error for each image.

    The RMSE estimates the equivalent Gaussian noise magnitude.
    """

    error = reconstruction - ground_truth
    mse = error.square().flatten(1).mean(dim=1)
    mean_error = error.flatten(1).mean(dim=1)
    return mse, mean_error


# ---------------------------------------------------------------------
# Run SIRT for one acquisition configuration
# ---------------------------------------------------------------------

@torch.no_grad()
def estimate_sirt_noise(
    *,
    num_angles,
    angle_range,
    i_0,
    sinogram_noise_std,
    selected_indices):
    """Evaluate SIRT at multiple iterations and relaxation values."""

    H, W = IMAGE_SHAPE
    angle_range_rad = tuple(math.radians(angle) for angle in angle_range )

    # -------------------------------------------------------------
    # 1. Dataset configuration
    # -------------------------------------------------------------

    data_config = replace(
        MNIST_CT_60,
        split="train",
        dimension=IMAGE_SHAPE,
        num_angles=num_angles,
        angle_range=angle_range_rad,
        geometry="parallel",
        i_0=i_0,
        sinogram_noise_std=sinogram_noise_std,
        noisy_images=False,
        sirt_images=False,
        seed=SEED,
        device=str(DEVICE),
        max_len=None)

    # -------------------------------------------------------------
    # 2. CT operators
    # -------------------------------------------------------------

    A = ct_operator( H, W, angle_range_rad, num_angles, data_config.geometry)
    A_torch = to_autograd( A, is_2d=True, num_extra_dims=2)
    AT_torch = to_autograd( A.T, is_2d=True, num_extra_dims=2)
    M, D = normalization_matrices( A_torch, AT_torch, 1, H, W, num_angles, DEVICE, num_extra_dims=2)

    # -------------------------------------------------------------
    # 3. Load MNIST training images
    # -------------------------------------------------------------

    dataset = create_ct_dataset(A, data_config)

    if selected_indices is None:
        selected_indices = select_indices(dataset.data.targets, IMAGES_PER_CLASS, SEED)

    subset = Subset(dataset, selected_indices)

    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Store results for each alpha.
    results = {alpha: {"mse": [],"mean_error": []} for alpha in SIRT_ALPHAS}

    iterations = sorted(set(SIRT_ITERATIONS))
    iteration_set = set(iterations)

    max_iterations = max(iterations)

    # -------------------------------------------------------------
    # 4. Generate sinograms and run SIRT
    # -------------------------------------------------------------

    seed_everything(SEED)

    for batch_id, batch in enumerate(loader):

        ground_truth = batch["ground_truth_image"].to(DEVICE)
        y = batch["noisy_sinogram"].to(DEVICE)

        if not torch.isfinite(y).all():
            raise ValueError("The sinogram contains NaN or Inf.")

        # Use the same sinogram for every alpha and iteration.
        for alpha in SIRT_ALPHAS:

            x = torch.zeros_like(ground_truth)

            batch_mse = []
            batch_mean_error = []

            for iteration in range(1, max_iterations + 1):

                x, _ = sirt_method( A_torch, AT_torch, x, y, D, M, alpha)

                if CLIP_EACH_STEP:
                    x = x.clamp(0, 1)

                # Evaluate only the requested iterations.
                if iteration in iteration_set:

                    mse, mean_error = calculate_error(x,ground_truth)

                    batch_mse.append(mse.cpu())
                    batch_mean_error.append(mean_error.cpu())

            # Shape: (batch_size, number_of_iteration_values)
            results[alpha]["mse"].append(torch.stack(batch_mse, dim=1) )
            results[alpha]["mean_error"].append(torch.stack(batch_mean_error, dim=1) )

        print(f"Batch {batch_id + 1}/{len(loader)}", flush=True)

    # -------------------------------------------------------------
    # 5. Aggregate results
    # -------------------------------------------------------------

    for alpha in SIRT_ALPHAS:

        results[alpha]["mse"] = torch.cat( results[alpha]["mse"], dim=0)
        results[alpha]["mean_error"] = torch.cat( results[alpha]["mean_error"], dim=0)
        results[alpha]["rmse"] = ( results[alpha]["mse"].sqrt())

    return results, selected_indices, iterations


# ---------------------------------------------------------------------
# Save checkpoint and calculate summary
# ---------------------------------------------------------------------

def save_results(
    *,
    results,
    selected_indices,
    iterations,
    config,
    checkpoint_path):
    """Save per-image statistics and return aggregate CSV rows."""

    torch.save(
        {   "config": config,
            "iterations": iterations,
            "mnist_indices": torch.tensor(selected_indices),
            "mse": results["mse"],
            "rmse": results["rmse"],
            "mean_error": results["mean_error"],
        }, checkpoint_path)

    rows = []

    for j, iteration in enumerate(iterations):

        mse = results["mse"][:, j]
        rmse = results["rmse"][:, j]
        mean_error = results["mean_error"][:, j]

        # Equivalent noise magnitude over all images and pixels.
        sigma_equiv = mse.mean().sqrt().item()

        # Standard deviation after removing the global mean error.
        error_mean = mean_error.mean().item()
        error_variance = max( mse.mean().item() - error_mean**2, 0.0)
        error_std = math.sqrt(error_variance)

        row = {
            "num_angles": config["num_angles"],
            "angle_start_deg": config["angle_range_deg"][0],
            "angle_end_deg": config["angle_range_deg"][1],
            "i_0": config["i_0"],
            "sinogram_noise_std": config["sinogram_noise_std"],
            "alpha": config["alpha"],
            "clip": config["clip_each_step"],
            "iterations": iteration,
            "num_images": len(rmse),
            "sigma_equiv": sigma_equiv,
            "mean_rmse": rmse.mean().item(),
            "std_rmse": rmse.std(unbiased=False).item(),
            "mean_error": error_mean,
            "error_std": error_std}

        rows.append(row)

    return rows


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():

    if min(SIRT_ITERATIONS) < 1:
        raise ValueError("SIRT iterations must be positive.")

    run_name = datetime.now().strftime("sirt_noise")

    results_dir = CHECKPOINT_DIR / run_name
    results_dir.mkdir(parents=True, exist_ok=False)
    summary_path = results_dir / "summary.csv"

    selected_indices = None

    configurations = list(product(
        NUM_ANGLES,
        ANGLE_RANGES,
        I_0_VALUES,
        SINOGRAM_NOISE_STDS))

    print(f"Device: {DEVICE}")
    print(f"Acquisition configurations: {len(configurations)}")
    print(f"Results directory: {results_dir}")

    writer = None

    with summary_path.open("w", newline="") as file:

        for config_id, ( num_angles, angle_range, i_0, sinogram_noise_std) in enumerate(configurations):

            print(f"\nConfiguration {config_id + 1}/{len(configurations)}")

            print(f"Angles: {num_angles} | Range: {angle_range} | "f"I_0: {i_0} | "f"Sinogram noise: {sinogram_noise_std}")

            results, selected_indices, iterations = (
                estimate_sirt_noise(
                    num_angles=num_angles,
                    angle_range=angle_range,
                    i_0=i_0,
                    sinogram_noise_std=sinogram_noise_std,
                    selected_indices=selected_indices))

            for alpha_id, alpha in enumerate(SIRT_ALPHAS):

                config = {
                    "dataset": "mnist",
                    "split": "train",
                    "seed": SEED,
                    "image_shape": IMAGE_SHAPE,
                    "num_angles": num_angles,
                    "angle_range_deg": angle_range,
                    "geometry": "parallel",
                    "i_0": i_0,
                    "sinogram_noise_std": sinogram_noise_std,
                    "alpha": alpha,
                    "clip_each_step": CLIP_EACH_STEP,
                    "iterations": iterations,
                    "initialization": "zeros"}

                checkpoint_path = results_dir / (f"config_{config_id:03d}_alpha_{alpha_id:02d}.pt")

                rows = save_results(
                    results=results[alpha],
                    selected_indices=selected_indices,
                    iterations=iterations,
                    config=config,
                    checkpoint_path=checkpoint_path)

                if writer is None:

                    writer = csv.DictWriter( file, fieldnames=rows[0].keys())
                    writer.writeheader()

                writer.writerows(rows) 
                file.flush()

                print(f"Saved: {checkpoint_path}")

    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
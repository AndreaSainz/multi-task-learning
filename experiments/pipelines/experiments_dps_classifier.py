import csv
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from accelerate import Accelerator
from tomosipo.torch_support import to_autograd
from multitask_ct.ct.operators import ct_operator
from multitask_ct.ct.sirt import normalization_matrices
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.loading import create_data_loaders
from multitask_ct.data.presets import DEFAULT_LOADER_CONFIG, MNIST_CT_60
from multitask_ct.models.diffusion_model_loading import load_diffusion_model
from multitask_ct.models.diffusion_classifier import DiffusionClassifier
from multitask_ct.models.score_unet import ContextUnet
from multitask_ct.reconstruction.dps import dps_reconstruct
from multitask_ct.utils.experiment_info import save_experiment_info

torch.backends.cudnn.enabled = False

# ---------------------------------------------------------------------
# Experiment parameters
# ---------------------------------------------------------------------

SEED = 29072000

CHECKPOINT_PATH = Path("checkpoints/diffusion_model/model_39.pth")

SAMPLE_COUNT = 30
BATCH_SIZE = 1

NUM_CLASSES = 10
N_FEAT = 128

# from experiments_dps results
STEPS = 50
ZETA = 0.075

CORRECTION_METHOD = "gradient"
ZETA_BOOL = False

DIFFUSION_STEP_NOISE_SCALE = 1.0
DIFF_STEP_BOOL = False

NUM_TRIALS = 32
TEMPERATURE = 1.0

DIGITS = list(range(NUM_CLASSES))


def seed_torch(seed):
    """Reset PyTorch random generators."""
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



# ---------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------

def save_reconstruction_plot( ground_truth, reconstructions, predictions, true_label, sample_id, results_dir):
    """Save the ground truth and the ten conditioned reconstructions."""

    fig, axes = plt.subplots( 1, 11, figsize=(22, 3), constrained_layout=True,)

    axes[0].imshow( ground_truth.squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"GT: {true_label}")
    axes[0].axis("off")

    for digit in DIGITS:
        ax = axes[digit + 1]
        ax.imshow( reconstructions[digit].squeeze().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"Cond: {digit}\nPred: {predictions[digit]}" )
        ax.axis("off")

    fig.savefig(results_dir / f"reconstruction_{sample_id:03d}.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------

def save_summary(rows, results_dir):
    """Summarize classification and reconstruction results."""

    correct_condition = [row for row in rows if row["condition"] == row["true_label"]]
    incorrect_condition = [row for row in rows if row["condition"] != row["true_label"]]

    def summarize(group):
        if not group:
            return {}

        return {
            "count": len(group),
            "accuracy_true_label": float(np.mean([ r["prediction"] == r["true_label"] for r in group])),
            "accuracy_condition": float(np.mean([r["prediction"] == r["condition"] for r in group])),
            "mean_mse": float(np.mean([r["mse"] for r in group])),
            "mean_data_error": float(np.mean([r["data_error"] for r in group]))}

    summary = {
        "all": summarize(rows),
        "correct_condition": summarize(correct_condition),
        "incorrect_condition": summarize(incorrect_condition),
        "by_condition": { str(digit): summarize([r for r in rows if r["condition"] == digit ]) for digit in DIGITS},
        "clean_accuracy": float(np.mean([ r["clean_prediction"] == r["true_label"] for r in rows if r["condition"] == 0])),}

    with (results_dir / "summary.json").open("w") as file:
        json.dump(summary, file, indent=4)

    for name, group in [
        ("all", rows),
        ("correct_condition", correct_condition),
        ("incorrect_condition", incorrect_condition),]:
        matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)

        for row in group:
            matrix[row["true_label"], row["prediction"]] += 1

        np.savetxt( results_dir / f"confusion_{name}.csv", matrix, delimiter=",", fmt="%d")

    print(json.dumps(summary, indent=4))


# ---------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------

def main():

    accelerator = Accelerator()
    device = accelerator.device

    seed_torch(SEED)

    run_name = datetime.now().strftime( "dps_conditioning_%Y%m%d_%H%M%S_%f")

    results_dir = ( Path("experiments/Results/DPS/conditioning") / run_name)
    results_dir.mkdir(parents=True, exist_ok=False)

    # -------------------------------------------------------------
    # 1. Dataset
    # -------------------------------------------------------------

    data_config = replace(
        MNIST_CT_60,
        split="test",
        dimension=(28, 28),
        seed=SEED,
        device=str(device),
        noisy_images=False,
        sirt_images=False,
    )

    loader_config = replace(
        DEFAULT_LOADER_CONFIG,
        batch_size=BATCH_SIZE,
        sample_count=SAMPLE_COUNT,
        validation_count=0,
        seed=SEED,
        num_workers=0,
        shuffle=False,
    )

    # -------------------------------------------------------------
    # 2. CT operators
    # -------------------------------------------------------------

    H, W = data_config.dimension

    A = ct_operator( H, W, data_config.angle_range, data_config.num_angles, data_config.geometry)
    A_torch = to_autograd( A, is_2d=True, num_extra_dims=2)
    AT_torch = to_autograd( A.T, is_2d=True, num_extra_dims=2)

    M, D = normalization_matrices( A_torch, AT_torch, 1, H, W, data_config.num_angles, device, num_extra_dims=2)

    dataset = create_ct_dataset(A, data_config)
    loader = create_data_loaders(dataset, loader_config)

    # -------------------------------------------------------------
    # 3. Diffusion model and classifier
    # -------------------------------------------------------------

    score_model, schedules = load_diffusion_model( CHECKPOINT_PATH, N_FEAT, NUM_CLASSES, device)

    classifier = DiffusionClassifier(
        score_model=score_model,
        alphabar_t=schedules["alphabar_t"],
        num_classes=NUM_CLASSES,
        num_trials=NUM_TRIALS,
        temperature=TEMPERATURE).to(device).eval()

    # -------------------------------------------------------------
    # 4. Save experiment configuration
    # -------------------------------------------------------------

    save_experiment_info(
        results_dir,
        experiment_type="DPS",
        experiment_name=run_name,
        dataset_config=data_config,
        loader_config=loader_config,
        model_info={
            "checkpoint": str(CHECKPOINT_PATH),
            "architecture": "ContextUnet",
            "n_feat": N_FEAT,
            "num_classes": NUM_CLASSES},
        restoration_info={
            "steps": STEPS,
            "zeta": ZETA,
            "zeta_bool": ZETA_BOOL,
            "correction_method": CORRECTION_METHOD,
            "diffusion_step_noise_scale": DIFFUSION_STEP_NOISE_SCALE,
            "diff_step_bool": DIFF_STEP_BOOL,
            "conditioning_digits": DIGITS},
        training_info={
            "classifier_num_trials": NUM_TRIALS,
            "classifier_temperature": TEMPERATURE})

    rows = []
    sample_id = 0

    # -------------------------------------------------------------
    # 5. Reconstruct each sinogram with all ten labels
    # -------------------------------------------------------------

    for batch in loader:

        if BATCH_SIZE != 1:
            raise ValueError("Este pipeline utiliza BATCH_SIZE = 1.")

        y = batch["noisy_sinogram"].to(device)
        ground_truth = batch["ground_truth_image"].to(device)
        true_label = int(batch["label"].item())


        reconstruction_seed = SEED + sample_id
        classification_seed = SEED + 100000 + sample_id

        reconstructions = []
        probabilities = []
        predictions = []

        # Classify the original image as a reference.
        seed_torch(classification_seed)

        clean_probabilities = classifier(ground_truth)
        clean_prediction = int(clean_probabilities.argmax(dim=1).item())

        for digit in DIGITS:

            # Use identical initial and diffusion noise for every digit.
            generator = torch.Generator(device=device)
            generator.manual_seed(reconstruction_seed)

            # DPS reconstruction conditioned on the current digit.
            reconstruction = dps_reconstruct(
                y,
                digit,
                score_model=score_model,
                **schedules,
                context_mask=0.0,
                A_torch=A_torch,
                AT_torch=AT_torch,
                iter_sirt=0,
                D=D,
                M=M,
                image_shape=(1, 28, 28),
                num_steps=STEPS,
                zeta_scale=ZETA,
                zeta_bool=ZETA_BOOL,
                diffusion_step_noise_scale=DIFFUSION_STEP_NOISE_SCALE,
                diff_step_bool=DIFF_STEP_BOOL,
                correction_method=CORRECTION_METHOD,
                generator=generator)

            # Classify the reconstruction using the same classification
            # noise for all ten conditioned images.
            seed_torch(classification_seed)

            probs = classifier(reconstruction)
            prediction = int(probs.argmax(dim=1).item())

            # Reconstruction quality.
            mse = float((reconstruction - ground_truth).square().mean().item())

            with torch.no_grad():
                residual = y - A_torch(reconstruction)
                data_error = float(torch.linalg.vector_norm(residual).item())

            rows.append({
                "sample_id": sample_id,
                "true_label": true_label,
                "condition": digit,
                "prediction": prediction,
                "correct_prediction": int(prediction == true_label),
                "matches_condition": int(prediction == digit),
                "clean_prediction": clean_prediction,
                "confidence": float(probs.max().item()),
                "true_class_probability": float(probs[0, true_label].item()),
                "condition_probability": float(probs[0, digit].item()),
                "mse": mse,
                "data_error": data_error})

            reconstructions.append(reconstruction.detach().cpu())
            probabilities.append(probs.detach().cpu())
            predictions.append(prediction)

            print(
                f"Sample {sample_id} | "
                f"GT {true_label} | "
                f"Condition {digit} | "
                f"Prediction {prediction} | "
                f"MSE {mse:.5f}")

        # ---------------------------------------------------------
        # 6. Save individual results
        # ---------------------------------------------------------

        torch.save(
            {   "ground_truth": ground_truth.cpu(),
                "sinogram": y.cpu(),
                "true_label": true_label,
                "reconstructions": torch.cat( reconstructions, dim=0),
                "probabilities": torch.cat( probabilities, dim=0),
                "predictions": predictions,
                "clean_probabilities": clean_probabilities.cpu()},
            results_dir / f"sample_{sample_id:03d}.pt")

        save_reconstruction_plot(
            ground_truth=ground_truth.cpu(),
            reconstructions=reconstructions,
            predictions=predictions,
            true_label=true_label,
            sample_id=sample_id,
            results_dir=results_dir)

        # Update the CSV after every sinogram.
        with (results_dir / "results.csv").open("w", newline="") as file:
            writer = csv.DictWriter( file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

        sample_id += 1

    # -------------------------------------------------------------
    # 7. Save aggregate results
    # -------------------------------------------------------------

    if rows:
        save_summary(rows, results_dir)

    print(f"Results saved in {results_dir}")


if __name__ == "__main__":
    main()
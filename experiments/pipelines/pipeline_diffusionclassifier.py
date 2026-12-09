import json
import platform
import random
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torchvision
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from multitask_ct.ct.operators import ct_operator
from multitask_ct.data.factory import create_ct_dataset
from multitask_ct.data.loading import create_data_loaders
from multitask_ct.data.presets import DEFAULT_LOADER_CONFIG, MNIST_CT_60
from multitask_ct.models.diffusion_classifier import DiffusionClassifier
from multitask_ct.models.score_unet import ContextUnet
from multitask_ct.utils.plots import save_confusion_matrix

torch.backends.cudnn.enabled = False
# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

SEED = 29072000
CHECKPOINT_PATH = Path("checkpoints/diffusion_model/model_39.pth")

NUM_CLASSES = 10
N_FEAT = 128
NUM_TRIALS = 32
TEMPERATURE = 1.0
IMAGE_NOISE_STD = 0.1
BATCH_SIZE = 32

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DIGITS = list(range(NUM_CLASSES))


def seed_everything(seed):
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Avoid cuDNN selecting different algorithms between runs.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_torch(seed):
    """Reset PyTorch's RNGs, including the CUDA RNGs, to a fixed seed."""
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def expected_calibration_error(y_true, probabilities, num_bins=15):
    """Compute top-label expected calibration error."""
    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = predictions == y_true
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)

    ece = 0.0
    for lower, upper in zip(bin_edges[:-1], bin_edges[1:]):
        in_bin = (confidences > lower) & (confidences <= upper)

        if in_bin.any():
            bin_accuracy = correct[in_bin].mean()
            bin_confidence = confidences[in_bin].mean()
            ece += in_bin.mean() * abs(bin_accuracy - bin_confidence)

    return float(ece)


def calculate_metrics(y_true, probabilities):
    """Calculate classification and probability-quality metrics."""
    predictions = probabilities.argmax(axis=1)
    one_hot_labels = np.eye(NUM_CLASSES)[y_true]

    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision_macro": float(precision_score(y_true, predictions, average="macro", zero_division=0)),
        "recall_macro": float( recall_score(y_true, predictions, average="macro", zero_division=0)),
        "f1_macro": float( f1_score(y_true, predictions, average="macro", zero_division=0)),
        "f1_weighted": float( f1_score(y_true, predictions, average="weighted", zero_division=0)),
        "negative_log_likelihood": float( log_loss(y_true, probabilities, labels=DIGITS)),
        "brier_score": float( np.mean(np.sum((probabilities - one_hot_labels) ** 2, axis=1))),
        "expected_calibration_error": expected_calibration_error( y_true, probabilities),
        "classification_report": classification_report( y_true, predictions, labels=DIGITS, output_dict=True, zero_division=0,
        ),
    }


def save_confusion_outputs(y_true, predictions, name, results_dir):
    """Save raw and row-normalized confusion matrices for one condition."""
    cm = confusion_matrix(y_true, predictions, labels=DIGITS)

    save_confusion_matrix(cm, DIGITS, title=f"MNIST test ({name})", filename=f"confusion_{name}.png", results_dir=str(results_dir),)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0,)

    np.savetxt(results_dir / f"confusion_{name}.csv", cm, delimiter=",", fmt="%d",)
    np.savetxt(results_dir / f"confusion_{name}_normalized.csv", cm_normalized, delimiter=",", fmt="%.4f",)


def save_image_examples(clean_images, noisy_images, labels, results_dir):
    """Save a grid showing clean and noisy examples from the test set."""
    count = len(labels)
    figure, axes = plt.subplots(count, 2, figsize=(5, 2 * count), squeeze=False)

    for index in range(count):
        axes[index, 0].imshow(clean_images[index].squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[index, 0].set_title(f"Clean, label {int(labels[index])}")
        axes[index, 0].axis("off")

        axes[index, 1].imshow(noisy_images[index].squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[index, 1].set_title("Noisy")
        axes[index, 1].axis("off")

    figure.tight_layout()
    figure.savefig(results_dir / "clean_vs_noisy_examples.png", dpi=200)
    plt.close(figure)


def main():
    seed_everything(SEED)

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    run_name = datetime.now().strftime(f"mnist_diffusion_classifier_seed_{SEED}_%Y%m%d_%H%M%S")
    results_dir = Path("experiments/Results/DiffusionClassifier") / run_name
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load the trained conditional diffusion model and its schedule.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu")
    alphabar_t = checkpoint["alphabar_t"].float()

    score_model = ContextUnet(in_channels=1,n_feat=N_FEAT,n_classes=NUM_CLASSES,)

    model_state = {key.removeprefix("nn_model."): value for key, value in checkpoint.items()if key.startswith("nn_model.")}

    if not model_state:
        raise KeyError("Could not find model weights with the expected 'nn_model.' prefix  in the diffusion checkpoint.")

    score_model.load_state_dict(model_state)
    score_model = score_model.to(DEVICE).eval()

    for parameter in score_model.parameters():
        parameter.requires_grad_(False)

    classifier = DiffusionClassifier(score_model=score_model, alphabar_t=alphabar_t, num_classes=NUM_CLASSES, 
                                    num_trials=NUM_TRIALS, temperature=TEMPERATURE,).to(DEVICE)
    classifier.eval()

    # Use the package preset, changing the canvas size to match the
    # diffusion model's 28 x 28 input.
    dataset_config = replace(
        MNIST_CT_60,
        split="test",
        dimension=(28, 28),
        #max_len=500,
        seed=SEED,
        device=str(DEVICE),
        noisy_images=True,
        image_noise_std=IMAGE_NOISE_STD,
        sirt_images=False,
    )

    # Preserve the package loader defaults except for batch size and ordering.
    loader_config = replace(
        DEFAULT_LOADER_CONFIG,
        batch_size=BATCH_SIZE,
        seed=SEED,
        num_workers=0,
        shuffle=False,
    )

    operator = ct_operator(
        dataset_config.dimension[0],
        dataset_config.dimension[1],
        dataset_config.angle_range,
        dataset_config.num_angles,
        dataset_config.geometry,
    )

    test_dataset = create_ct_dataset(operator, dataset_config)
    test_loader = create_data_loaders(test_dataset, loader_config)

    y_true_all = []
    clean_probabilities_all = []
    noisy_probabilities_all = []

    example_clean = None
    example_noisy = None
    example_labels = None

    with torch.inference_mode():
        for batch_index, batch in enumerate(test_loader):
            clean_images = batch["ground_truth_small"].to(DEVICE)
            noisy_images = batch["noisy_ground_truth_image"].to(DEVICE)
            labels = batch["label"].long().to(DEVICE)

            # Use the same diffusion noise draws for clean and noisy inputs
            # in this batch, making their comparison less sensitive to RNG.
            batch_seed = SEED + batch_index
            seed_torch(batch_seed)
            clean_probabilities = classifier(clean_images)

            seed_torch(batch_seed)
            noisy_probabilities = classifier(noisy_images)

            y_true_all.append(labels.cpu().numpy())
            clean_probabilities_all.append(clean_probabilities.cpu().numpy())
            noisy_probabilities_all.append(noisy_probabilities.cpu().numpy())

            if batch_index == 0:
                example_count = min(8, len(labels))
                example_clean = clean_images[:example_count].cpu().squeeze(1).numpy()
                example_noisy = noisy_images[:example_count].cpu().squeeze(1).numpy()
                example_labels = labels[:example_count].cpu().numpy()

    y_true = np.concatenate(y_true_all)
    clean_probabilities = np.concatenate(clean_probabilities_all)
    noisy_probabilities = np.concatenate(noisy_probabilities_all)

    clean_predictions = clean_probabilities.argmax(axis=1)
    noisy_predictions = noisy_probabilities.argmax(axis=1)

    # Confusion matrices and metrics.
    save_confusion_outputs(y_true, clean_predictions, "clean", results_dir)
    save_confusion_outputs(y_true, noisy_predictions, "noisy", results_dir)

    metrics = {
        "clean": calculate_metrics(y_true, clean_probabilities),
        "noisy": calculate_metrics(y_true, noisy_probabilities),
    }

    with (results_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    np.savez_compressed(
        results_dir / "predictions_and_probabilities.npz",
        y_true=y_true,
        clean_probabilities=clean_probabilities,
        noisy_probabilities=noisy_probabilities,
        clean_predictions=clean_predictions,
        noisy_predictions=noisy_predictions,
    )

    save_image_examples(
        example_clean,
        example_noisy,
        example_labels,
        results_dir,
    )

    # Save the effective configuration, including the schedule used by the classifier.
    experiment_config = {
        "seed": SEED,
        "device": str(DEVICE),
        "checkpoint_path": str(CHECKPOINT_PATH.resolve()),
        "model": {
            "class": "ContextUnet",
            "in_channels": 1,
            "n_feat": N_FEAT,
            "n_classes": NUM_CLASSES,
        },
        "classifier": {
            "num_trials": NUM_TRIALS,
            "temperature": TEMPERATURE,
        },
        "diffusion_schedule": {
            "num_steps": int(alphabar_t.numel() - 1),
            "alphabar_t": alphabar_t.tolist(),
        },
        "dataset": asdict(dataset_config),
        "loader": asdict(loader_config),
        "image_noise": {
            "type": "additive_gaussian",
            "standard_deviation": IMAGE_NOISE_STD,
            "clamp_range": [0.0, 1.0],
        },
        "num_test_examples": int(len(y_true)),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    with (results_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(experiment_config, file, indent=2, default=str)

    print(f"Results saved to: {results_dir}")
    print(json.dumps(
        {
            "clean": {k: v for k, v in metrics["clean"].items()
                      if k != "classification_report"},
            "noisy": {k: v for k, v in metrics["noisy"].items()
                      if k != "classification_report"},
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()

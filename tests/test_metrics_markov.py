import math
import pytest
import torch

from multitask_ct.utils.markov_process import (
    build_transition_matrix,
    markov_chain_uniform_noise,
)
from multitask_ct.utils.metrics import (
    compute_mse,
    compute_psnr,
    compute_psnr_results,
    compute_ssim,
    metrics_from_confusion_matrix,
    update_confusion_matrix,
    compute_metric_classifier
)


def test_mse_is_computed_per_image():
    pred = torch.tensor([
        [[[0.0, 0.0]]],
        [[[1.0, 1.0]]],
    ])
    target = torch.zeros_like(pred)

    result = compute_mse(pred, target)

    assert result.shape == (2,)
    torch.testing.assert_close(result, torch.tensor([0.0, 1.0]))


def test_psnr_is_infinite_for_perfect_reconstruction():
    result = compute_psnr(torch.tensor([0.0, 0.1]))

    assert torch.isinf(result[0])
    torch.testing.assert_close(result[1], torch.tensor(10.0))


def test_psnr_results_accepts_bchw():
    target = torch.zeros(2, 1, 28, 28)
    pred = target.clone()
    pred[1] += 0.1

    result = compute_psnr_results(pred, target)

    assert result.shape == (2,)
    assert torch.isinf(result[0])
    assert torch.isfinite(result[1])


def test_ssim_is_one_for_identical_images():
    image = torch.rand(2, 1, 28, 28)

    result = compute_ssim(image, image.clone(), data_range=1.0)

    assert result.shape == (2,)
    torch.testing.assert_close(result, torch.ones(2), atol=1e-5, rtol=1e-5)


def test_confusion_matrix_accumulates_true_rows_predicted_columns():
    cm = torch.zeros(3, 3, dtype=torch.long)
    logits = torch.tensor([
        [5.0, 0.0, 0.0],  # predicts 0
        [0.0, 5.0, 0.0],  # predicts 1
        [0.0, 5.0, 0.0],  # predicts 1
    ])
    targets = torch.tensor([0, 2, 1])

    returned = update_confusion_matrix(cm, logits, targets, num_classes=3)

    assert returned is cm
    expected = torch.tensor([
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
    ])
    torch.testing.assert_close(cm, expected)

def test_update_confusion_matrix_rejects_logits_without_class_dimension():
    cm = torch.zeros(2, 2, dtype=torch.long)
    logits = torch.tensor([0.2, 0.8])
    target = torch.tensor([1])

    with pytest.raises(ValueError, match="logits must have shape"):
        update_confusion_matrix(cm, logits, target, num_classes=2)
        
def test_metrics_from_confusion_matrix_known_values():
    cm = torch.tensor([
        [2, 0],
        [1, 1],
    ])

    metrics = metrics_from_confusion_matrix(cm)

    assert metrics["accuracy"] == 0.75
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["f1"] <= 1

def test_compute_metric_classifier_returns_expected_macro_metrics():
    logits = torch.tensor([
        [5.0, 0.0, 0.0],  # predice 0
        [0.0, 0.0, 5.0],  # predice 2
        [0.0, 5.0, 0.0],  # predice 1
        [0.0, 0.0, 5.0],  # predice 2
    ])
    target = torch.tensor([0, 1, 1, 2])

    result = compute_metric_classifier(
        logits,
        target,
        num_classes=3,
    )

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(5 / 6)
    assert result["recall"] == pytest.approx(5 / 6)
    assert result["f1"] == pytest.approx(7 / 9)


def test_compute_metric_classifier_rejects_column_vector_targets():
    logits = torch.tensor([
        [5.0, 0.0],
        [0.0, 5.0],
    ])
    target = torch.tensor([[0], [1]])

    with pytest.raises(ValueError, match=r"target must have shape \(B,\)"):
        compute_metric_classifier(logits, target, num_classes=2)

def test_transition_matrix_rows_sum_to_one():
    matrix = build_transition_matrix(rho=0.2, num_classes=5)

    torch.testing.assert_close(matrix.sum(dim=1), torch.ones(5))
    torch.testing.assert_close(torch.diag(matrix), torch.full((5,), 0.8))
    assert torch.all(matrix >= 0)


def test_markov_chain_preserves_probability_mass():
    initial = torch.tensor([0.0, 1.0, 0.0, 0.0])
    matrix = build_transition_matrix(rho=0.2, num_classes=4)

    chain = markov_chain_uniform_noise(initial, matrix, num_steps=5)

    assert chain.shape == (6, 4)
    torch.testing.assert_close(chain.sum(dim=1), torch.ones(6))
    assert torch.all(chain >= 0)


def test_zero_markov_steps_returns_only_initial_distribution():
    initial = torch.tensor([1.0, 0.0, 0.0])
    matrix = build_transition_matrix(rho=0.2, num_classes=3)

    chain = markov_chain_uniform_noise(initial, matrix, num_steps=0)

    assert chain.shape == (1, 3)
    torch.testing.assert_close(chain[0], initial)

def test_transition_matrix_rho_zero_is_identity():
    matrix = build_transition_matrix(rho=0.0, num_classes=3)

    torch.testing.assert_close(matrix, torch.eye(3))


def test_transition_matrix_rho_one_has_zero_diagonal():
    matrix = build_transition_matrix(rho=1.0, num_classes=3)

    expected = torch.tensor([
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ])
    torch.testing.assert_close(matrix, expected)


def test_markov_chain_with_rho_zero_keeps_distribution_at_every_step():
    initial = torch.tensor([0.7, 0.2, 0.1])
    matrix = build_transition_matrix(rho=0.0, num_classes=3)

    chain = markov_chain_uniform_noise(initial, matrix, num_steps=4)

    expected = initial.repeat(5, 1)
    torch.testing.assert_close(chain, expected)


def test_markov_chain_with_rho_one_switches_uniformly_after_one_step():
    initial = torch.tensor([1.0, 0.0, 0.0])
    matrix = build_transition_matrix(rho=1.0, num_classes=3)

    chain = markov_chain_uniform_noise(initial, matrix, num_steps=1)

    torch.testing.assert_close(
        chain[1],
        torch.tensor([0.0, 0.5, 0.5]),
    )


def test_markov_chain_matches_known_distribution_after_two_steps():
    initial = torch.tensor([1.0, 0.0, 0.0, 0.0])
    matrix = build_transition_matrix(rho=0.2, num_classes=4)

    chain = markov_chain_uniform_noise(initial, matrix, num_steps=2)

    expected_after_two_steps = torch.tensor([
        49 / 75,
        26 / 225,
        26 / 225,
        26 / 225,
    ])
    torch.testing.assert_close(chain[2], expected_after_two_steps)
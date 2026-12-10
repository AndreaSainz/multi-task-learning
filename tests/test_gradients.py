import pytest
import torch

from multitask_ct.models.normalizing_flow import normalizing_flow_model
from multitask_ct.utils.gradients import nfs_grad


@pytest.fixture
def model(device):
    return normalizing_flow_model(
        L=2,
        K=1,
        input_shape=(1, 28, 28),
        channels=1,
        hidden_channels=16,
        num_classes=10,
        device=str(device),
    ).eval()


def test_nfs_grad_returns_per_sample_nll_gradient(model, device):
    batch_size = 3
    images = torch.rand(batch_size, 1, 28, 28, device=device)
    labels = torch.tensor([1, 4, 7], dtype=torch.long, device=device)

    # Comprueba que el modelo devuelve una NLL por imagen.
    nll = model(images, labels)
    assert nll.shape == (batch_size,)

    # La NLL debe ser el negativo de log p(x | digit).
    log_probability = model.log_prob(images, labels)
    torch.testing.assert_close(nll, -log_probability)

    # Comprueba que nfs_grad devuelve el gradiente de la NLL,
    # y no el de log p con el signo contrario.
    images_with_grad = images.detach().clone().requires_grad_(True)
    expected_gradient = torch.autograd.grad(
        model(images_with_grad, labels).sum(),
        images_with_grad,
    )[0]

    actual_gradient = nfs_grad(images, labels, model)

    torch.testing.assert_close(actual_gradient, expected_gradient)
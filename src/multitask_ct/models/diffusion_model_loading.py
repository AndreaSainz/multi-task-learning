from pathlib import Path
import torch
from multitask_ct.models.score_unet import ContextUnet


def load_diffusion_model(checkpoint_path, n_feat, num_classes, device):
    """Load the trained conditional diffusion model and schedules."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    score_model = ContextUnet( in_channels=1, n_feat=n_feat, n_classes=num_classes,)

    model_state = { key.removeprefix("nn_model."): value for key, value in checkpoint.items() if key.startswith("nn_model.")}

    if not model_state:
        raise KeyError("No nn_model weights were found in the checkpoint.")

    score_model.load_state_dict(model_state)
    score_model = score_model.to(device).eval()

    for parameter in score_model.parameters():
        parameter.requires_grad_(False)

    schedules = {
        "alpha_t": checkpoint["alpha_t"].float().to(device),
        "alphabar_t": checkpoint["alphabar_t"].float().to(device),
        "sqrtab": checkpoint["sqrtab"].float().to(device),
        "sqrtmab": checkpoint["sqrtmab"].float().to(device)}

    schedules["beta_t"] = 1.0 - schedules["alpha_t"]

    return score_model, schedules
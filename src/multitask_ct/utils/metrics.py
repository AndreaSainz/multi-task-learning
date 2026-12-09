import numpy as np
from pytorch_msssim import ssim
import math
import torch
from torch.nn import MSELoss
import torch.nn.functional as F
import numbers


def compute_psnr(mse, max_val=1.0):
    """
    Computes the Peak Signal-to-Noise Ratio (PSNR) from a given MSE value.

    PSNR is a logarithmic metric that quantifies the difference between two images,
    typically used to evaluate reconstruction quality. Higher PSNR values indicate
    better image fidelity.

    Args:
        mse (float or torch.Tensor): 
            Mean squared error between the images.
        max_val (float, optional): 
            Maximum possible pixel value (default: 1.0).

    Returns:
        float: 
            PSNR value in decibels (dB). Returns infinity if MSE is zero.

    Example:
        >>> mse_value = 0.001
        >>> psnr = compute_psnr(mse_value)
    """
    mse = torch.as_tensor(mse)

    if mse.is_complex():
        raise TypeError("mse must contain real values.")
    if not mse.is_floating_point():
        mse = mse.float()
    if not torch.isfinite(mse).all():
        raise ValueError("mse must contain only finite values.")
    if torch.any(mse < 0):
        raise ValueError("mse cannot be negative.")
    if (
        isinstance(max_val, bool)
        or not isinstance(max_val, numbers.Real)
        or not math.isfinite(float(max_val))
        or max_val <= 0
    ):
        raise ValueError("max_val must be a positive finite number.")
        
    
    psnr = torch.empty_like(mse)
    nonzero = mse > 0
    psnr[nonzero] = 10 * torch.log10((max_val ** 2) / mse[nonzero])
    psnr[~nonzero] = float("inf")

    return psnr


def compute_psnr_results(pred, target, max_val=1.0):
    """
    Computes the PSNR between a predicted and a ground truth image.

    This function internally calculates the MSE and then applies the PSNR formula.
    Input tensors must have the same shape.

    Args:
        pred (torch.Tensor): 
            Reconstructed image tensor of shape (B, C, H, W).
        target (torch.Tensor): 
            Ground truth image tensor of the same shape.
        max_val (float, optional): 
            Maximum possible pixel value (default: 1.0).

    Returns:
        float: 
            PSNR value in decibels (dB).

    Example:
        >>> psnr = compute_psnr_results(pred, target)
    """


    #calculate the L2 value for the ground truth and prediction
    mse = compute_mse(pred, target)   # [B]

    return compute_psnr(mse, max_val)


def compute_ssim(reconstructed, ground_truth, data_range):
    """
    Computes the Structural Similarity Index (SSIM) between two images.

    SSIM is a perceptual metric that evaluates image similarity based on luminance,
    contrast, and structural information. Values close to 1.0 indicate high similarity.

    Args:
        reconstructed (torch.Tensor): 
            Reconstructed image tensor of shape (B, C, H, W) or (B, H, W).
        ground_truth (torch.Tensor): 
            Ground truth image tensor of shape (B, C, H, W) or (B, H, W).
        data_range (float): 
            The dynamic range of the input data (e.g., 1.0 or 255).

    Returns:
        float: 
            SSIM value in the range [-1, 1], where 1.0 indicates perfect similarity.

    Example:
        >>> ssim_score = compute_ssim(reconstructed, ground_truth, data_range=1.0)
    """
    # Ensure input tensors are 4D: [B, C, H, W]
    if reconstructed.ndim == 3:
        reconstructed = reconstructed.unsqueeze(1)
    if ground_truth.ndim == 3:
        ground_truth = ground_truth.unsqueeze(1)

    if reconstructed.ndim != 4 or ground_truth.ndim != 4:
        raise ValueError("Images must have shape (B, H, W) or (B, C, H, W).")
    if reconstructed.shape != ground_truth.shape:
        raise ValueError(
            f"Images must have the same shape; got "
            f"{tuple(reconstructed.shape)} and {tuple(ground_truth.shape)}."
        )
    if reconstructed.device != ground_truth.device:
        raise ValueError("Images must be on the same device.")
    if reconstructed.shape[0] == 0:
        raise ValueError("The image batch cannot be empty.")
    if min(reconstructed.shape[-2:]) < 11:
        raise ValueError("SSIM requires image height and width of at least 11.")
    if (
        isinstance(data_range, bool)
        or not isinstance(data_range, numbers.Real)
        or not math.isfinite(float(data_range))
        or data_range <= 0
    ):
        raise ValueError("data_range must be a positive finite number.")
    if not reconstructed.is_floating_point():
        reconstructed = reconstructed.float()
    if not ground_truth.is_floating_point():
        ground_truth = ground_truth.float()


    B = reconstructed.shape[0]
    vals = []

    for b in range(B):
        val = ssim(
            reconstructed[b:b+1],
            ground_truth[b:b+1],
            data_range=data_range
        )
        if isinstance(val, torch.Tensor):
            val = val.detach().cpu().float()
            if val.numel() == 1:
                val = val.squeeze(0)
        else:
            val = torch.tensor(val, dtype=torch.float32)
        vals.append(val)

    return torch.stack(vals)   # [B]



def compute_mse(pred, target):
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError("pred and target must be torch.Tensor objects.")
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have the same shape; "
            f"got {tuple(pred.shape)} and {tuple(target.shape)}."
        )
    if pred.ndim < 2:
        raise ValueError("Inputs must include a batch dimension and data dimensions.")
    if pred.device != target.device:
        raise ValueError("pred and target must be on the same device.")
    if not pred.is_floating_point():
        pred = pred.float()
    if not target.is_floating_point():
        target = target.float()

    return ((pred - target) ** 2).flatten(1).mean(dim=1)


def update_confusion_matrix(cm, logits, target, num_classes=10):
    """
    Accumulates confusion matrix for multiclass classification.
    cm: (C, C) where rows=true, cols=pred
    logits: (B, C)
    target: (B,)
    """
    

    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
        raise ValueError("cm must be a non-empty square matrix.")
    if logits.ndim != 2:
        raise ValueError("logits must have shape (B, num_classes).")

    pred = torch.argmax(logits, dim=1)
    target = target.reshape(-1)

    
    if logits.shape[0] != target.numel():
        raise ValueError("logits and target must contain the same number of samples.")
    if logits.shape[1] != num_classes or cm.shape != (num_classes, num_classes):
        raise ValueError("num_classes must match logits and cm dimensions.")
    if target.is_complex():
        raise TypeError("target labels must be real class indices.")
    if target.is_floating_point() and torch.any(target != target.round()):
        raise ValueError("target labels must be integer class indices.")

    pred = torch.argmax(logits, dim=1).to(cm.device)
    target = target.to(device=cm.device, dtype=torch.long)
    if target.numel() and (torch.any(target < 0) or torch.any(target >= num_classes)):
        raise ValueError("target contains a class index outside the valid range.")

    
    for t, p in zip(target, pred):
        cm[t.long(), p.long()] += 1
    return cm


def metrics_from_confusion_matrix(cm, eps=1e-8):
    """
    Returns accuracy, macro precision, macro recall, macro f1 from confusion matrix.
    """
    if not isinstance(cm, torch.Tensor):
        cm = torch.as_tensor(cm)
    if cm.ndim != 2 or cm.shape[0] != cm.shape[1] or cm.shape[0] == 0:
        raise ValueError("cm must be a non-empty square matrix.")
    if cm.is_complex():
        raise TypeError("cm must contain real counts.")
    if not torch.isfinite(cm).all() or torch.any(cm < 0):
        raise ValueError("cm must contain finite, non-negative counts.")
    if not math.isfinite(float(eps)) or eps <= 0:
        raise ValueError("eps must be a positive finite number.")

    cm = cm.float()
    tp = torch.diag(cm) #[classes]
    fp = cm.sum(dim=0) - tp #[classes]
    fn = cm.sum(dim=1) - tp #[classes]

    precision_per_class = tp / (tp + fp + eps)
    recall_per_class    = tp / (tp + fn + eps)
    f1_per_class        = 2 * precision_per_class * recall_per_class / (precision_per_class + recall_per_class + eps)

    macro_precision = precision_per_class.mean()
    macro_recall    = recall_per_class.mean()
    macro_f1        = f1_per_class.mean()

    accuracy = tp.sum() / (cm.sum() + eps)

    return {
        "accuracy": accuracy.item(),
        "precision": macro_precision.item(),
        "recall": macro_recall.item(),
        "f1": macro_f1.item(),
    }

def compute_metric_classifier(pred, target, num_classes=10):
    """
    Computes macro-averaged precision, recall F1-score and accuracy.
    """
    if pred.ndim != 2:
        raise ValueError("pred must have shape (B, num_classes).")

    if target.ndim != 1:
        raise ValueError("target must have shape (B,).")

    if pred.shape[0] != target.shape[0]:
        raise ValueError("pred and target must contain the same number of samples.")

    # Predicted class labels
    pred_labels = torch.argmax(pred, dim=1)

    # Accuracy
    accuracy = (pred_labels == target).float().mean()

    precision_list = []
    recall_list = []
    f1_list = []

    for c in range(num_classes):
        tp = ((pred_labels == c) & (target == c)).sum().float()
        fp = ((pred_labels == c) & (target != c)).sum().float()
        fn = ((pred_labels != c) & (target == c)).sum().float()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

    return {
        "accuracy": accuracy.item(),
        "precision": torch.mean(torch.stack(precision_list)).item(),
        "recall": torch.mean(torch.stack(recall_list)).item(),
        "f1": torch.mean(torch.stack(f1_list)).item(),
    }



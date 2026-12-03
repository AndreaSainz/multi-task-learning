"""Create stratified data loaders for simulated CT image datasets.

The loader wraps either MNIST or FashionMNIST images in CTDataset, selects
reproducible stratified subsets, and returns PyTorch DataLoaders. This module
keeps the experiment-facing import_data function while dataset configuration
is being migrated.
"""

from multitask_ct.data.data_loader import FashionMnistDataset
import numpy as np
import torch
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torch.utils.data import DataLoader, random_split
import gc

def import_data(training, validation, length_train, length_validation, A, num_angles, sigma_data, i_0, H, W, noisy_images,
                sigma_image, sirt_images, sirt_iterations, sirt_alpha, batch_size, seed, 
            logger, accelerator, device, dataset_name="mnist"):
    """Build a stratified loader from an MNIST-family CT dataset.
    
    The underlying image source is selected with dataset_name. The selected
    dataset split is determined by training. When both training and validation
    are enabled for the training split, validation samples are selected from the
    unused portion of that split.
    
    Parameters
    ----------
    training : bool
        Use the training image split when True; use the test split when False.
    validation : bool
        Return a validation loader as well as the main loader when training is
        True. Ignored for the test split.
    length_train : int
        Number of samples selected for the main loader.
    length_validation : int
        Number of validation samples selected from the remaining training samples.
    A : tomosipo.Operator
        Forward CT operator used to simulate each sample's sinogram.
    num_angles : int
        Number of projection angles associated with A; used to build SIRT
        normalization matrices in CTDataset.
    sigma_data : float
        Gaussian noise standard deviation used by the sinogram noise model.
    i_0 : float
        Incident photon count used by the Poisson noise model.
    H, W : int
        Height and width of the padded phantom canvas.
    noisy_images : bool
        Include Gaussian-corrupted source images in each dataset sample.
    sigma_image : float or tuple[float, float]
        Fixed image-noise standard deviation or the range from which it is drawn.
    sirt_images : bool
        Include SIRT reconstructions in each sample.
    sirt_iterations : int, list[int], or tuple[int, int]
        Iteration count, explicit iteration counts, or an inclusive range used
        to select SIRT reconstructions.
    sirt_alpha : float
        Relaxation parameter for SIRT updates.
    batch_size : int
        Number of samples per batch.
    seed : int
        Seed for stratified sampling and loader shuffling.
    logger : logging.Logger
        Receives the selected training-subset class counts on the main process.
    accelerator : accelerate.Accelerator
        Used to restrict class-count logging to the main process.
    device : str or torch.device
        Device used by CTDataset to construct samples.
    dataset_name : {"mnist", "fashion_mnist"}
        Source image dataset. Defaults to MNIST.
    
    Returns
    -------
    DataLoader or tuple[DataLoader, DataLoader]
        The main loader, or (training_loader, validation_loader) when a
        validation subset is requested from the training split.
    
    Notes
    -----
    The main subset is sampled with stratification over the ten source labels.
    For training data, the validation subset is drawn from the remaining
    training examples. When training is False, the returned main loader contains
    test examples and validation is not created."""


    # Import data with curstom dataloader 
    data = CTDataset(training = training,
                    testing= not training, 
                    A = A, 
                    dimension = (H,W), 
                    num_angles = num_angles, 
                    sigma = sigma_data,
                    i_0 = i_0,
                    noisy_images=noisy_images,
                    sigma_image=sigma_image, 
                    sirt_images=sirt_images ,
                    sirt_iterations=sirt_iterations, 
                    sirt_alpha=sirt_alpha,
                    cut = False,
                    seed = seed,
                    max_len = None,
                    device = device,
                    dataset_name=dataset_name)

    # get the labels from FashionMNIST dataset directly
    labels = np.array(data.data.targets)

    # Suflling and splitting for reproducibility
    g_split = torch.Generator()
    g_split.manual_seed(seed)


    # stratified split (same numer of digits in samples)
    train_idx, val_idx = train_test_split(
        np.arange(len(data)),
        train_size=length_train,
        stratify=labels,
        random_state=seed
    )

    train_data = Subset(data, train_idx)

    # create pytorch dataloader
    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        generator=g_split)
    
    #Check if the dataset is balanced
    labels_bal = torch.tensor(labels[train_idx]) #labels of the trainign dataset
    counts = torch.bincount(labels_bal, minlength=10)

    if accelerator.is_main_process:
        logger.info("Balanced training dataset label counts:")
        for d in range(10):
            logger.info(f"Digit {d}: {counts[d].item()}")


    # In case we need training and validation dataset
    if training and validation:
        data_new = Subset(data, val_idx)
        val_idx_selected, _ = train_test_split(
            np.arange(len(data_new)),
            train_size=length_validation,
            stratify=labels[val_idx],
            random_state=seed)

        val_data = Subset(data_new, val_idx_selected)

        # create pytorch dataloader
        val_dataloader = DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False)
        
        del data, data_new, val_data, train_data
        return train_dataloader, val_dataloader

    del data, train_data

    return train_dataloader

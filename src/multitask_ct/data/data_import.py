"""Create stratified data loaders for simulated CT image datasets.

This module keeps the experiment-facing import_data function. It translates
its legacy argument list into DatasetConfig, creates the dataset through
create_ct_dataset, then samples reproducible stratified subsets.
"""

import numpy as np
import torch
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torch.utils.data import DataLoader, random_split
from multitask_ct.data.config import DatasetConfig
from multitask_ct.data.factory import create_ct_dataset
import gc

def import_data(training, validation, length_train, length_validation, A, num_angles, sigma_data, i_0, H, W, noisy_images,
                sigma_image, sirt_images, sirt_iterations, sirt_alpha, batch_size, seed, 
            logger, accelerator, device, dataset_name="mnist"):
    """Build a stratified loader from an MNIST-family CT dataset.
    
    The source image dataset and split are selected through DatasetConfig.
    Training and validation subsets are drawn from the source training split;
    when training is False, the main loader contains a stratified subset of the
    source test split.
    
    Parameters
    ----------
    training : bool
        Use the training split when True; use the test split when False.
    validation : bool
        Return a validation loader as well when training is True. Ignored for the
        test split.
    length_train : int
        Number of examples selected for the main loader.
    length_validation : int
        Number of validation examples selected from the unused training examples.
    A : tomosipo.Operator
        Forward CT operator supplied to create_ct_dataset.
    num_angles : int
        Number of projection angles used by the CT configuration.
    sigma_data : float
        Gaussian sinogram noise scale.
    i_0 : float
        Incident photon count for the Poisson noise model.
    H, W : int
        Height and width of the padded phantom canvas.
    noisy_images : bool
        Include Gaussian-corrupted source images in each sample.
    sigma_image : float or tuple[float, float]
        Fixed image-noise scale or range for sampling it.
    sirt_images : bool
        Include SIRT reconstructions in each sample.
    sirt_iterations : int, list[int], or tuple[int, int]
        SIRT iteration count or iteration values/range to save.
    sirt_alpha : float
        SIRT relaxation parameter.
    batch_size : int
        Number of examples per batch.
    seed : int
        Seed for subset selection and training-loader shuffling.
    logger : logging.Logger
        Logger receiving class counts on the main process.
    accelerator : accelerate.Accelerator
        Provides the main-process check for logging.
    device : str or torch.device
        Device used by CTDataset.
    dataset_name : {"mnist", "fashion_mnist"}
        Image source; defaults to MNIST.
    
    Returns
    -------
    DataLoader or tuple[DataLoader, DataLoader]
        The main loader, or (training_loader, validation_loader) when validation
        is requested for the training split.
    
    Notes
    -----
    The selected subset is stratified using the source labels. Validation
    examples are selected from the remainder after selecting the main subset."""


    # Import data with curstom dataloader 
    dataset_config = DatasetConfig(
        dataset_name=dataset_name,
        split="train" if training else "test",
        dimension=(H, W),
        num_angles=num_angles,
        sigma=sigma_data,
        i_0=i_0,
        noisy_images=noisy_images,
        sigma_image=sigma_image,
        sirt_images=sirt_images,
        sirt_iterations=sirt_iterations,
        sirt_alpha=sirt_alpha,
        seed=seed,
        device=str(device))

    data = create_ct_dataset(A, dataset_config)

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

"""Sample CT datasets and wrap them in PyTorch DataLoaders."""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from multitask_ct.data.config import LoaderConfig


def _select_stratified(indices, labels, count, seed):
    """Select a stratified subset and return the selected and remaining indices.

    Parameters
    ----------
    indices : numpy.ndarray
        Dataset indices available for selection.
    labels : numpy.ndarray
        Label for each dataset item.
    count : int or None
        Number of indices to select. None selects all available indices.
    seed : int
        Random state used by the stratified split.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Selected indices and the indices left over.
    """
    indices = np.asarray(indices)

    if count is None or count == len(indices):
        return indices, np.array([], dtype=int)

    if count <= 0 or count > len(indices):
        raise ValueError(
            f"count must be between 1 and {len(indices)}; received {count}."
        )

    selected, remaining = train_test_split(
        indices,
        train_size=count,
        stratify=labels[indices],
        random_state=seed,
    )
    return selected, remaining


def create_data_loaders( dataset, config: LoaderConfig, *, logger=None, is_main_process=True):
    """Create a stratified loader, and optionally a validation loader.

    Training datasets can produce separate training and validation loaders.
    For a test dataset, this function returns a single loader.

    Parameters
    ----------
    dataset : CTDataset
        Dataset whose source labels are available through ``dataset.data.targets``.
    config : LoaderConfig
        Batch, sample-count, worker, seed, and shuffle settings.
    logger : logging.Logger or None
        Optional logger for reporting the selected training-label counts.
    is_main_process : bool
        Log label counts only when True.

    Returns
    -------
    DataLoader or tuple[DataLoader, DataLoader]
        One loader, or ``(training_loader, validation_loader)`` when validation
        is requested for a training dataset.

    Raises
    ------
    ValueError
        If the requested validation count or sample count cannot be selected.
    """
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    indices = np.arange(len(dataset))
    labels = np.asarray(dataset.data.targets)[:len(dataset)]

    if len(labels) != len(indices):
        raise ValueError("Dataset labels and dataset length do not match.")

    is_training = dataset.training
    validation_count = config.validation_count if is_training else 0

    if validation_count < 0 or validation_count >= len(indices):
        if validation_count != 0:
            raise ValueError("validation_count must be smaller than the dataset.")

    if validation_count:
        train_count = config.sample_count
        if train_count is None:
            train_count = len(indices) - validation_count

        train_indices, remaining = _select_stratified(
            indices, labels, train_count, config.seed
        )
        validation_indices, _ = _select_stratified(
            remaining, labels, validation_count, config.seed
        )

        train_loader = DataLoader(
            Subset(dataset, train_indices),
            batch_size=config.batch_size,
            shuffle=config.shuffle,
            num_workers=config.num_workers,
            generator=torch.Generator().manual_seed(config.seed),
        )
        validation_loader = DataLoader(
            Subset(dataset, validation_indices),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
        )

        if logger is not None and is_main_process:
            counts = np.bincount(labels[train_indices], minlength=10)
            logger.info("Selected training-label counts: %s", counts.tolist())

        return train_loader, validation_loader

    selected_indices, _ = _select_stratified(
        indices, labels, config.sample_count, config.seed
    )
    loader = DataLoader(
        Subset(dataset, selected_indices),
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
    )

    if is_training and logger is not None and is_main_process:
        counts = np.bincount(labels[selected_indices], minlength=10)
        logger.info("Selected training-label counts: %s", counts.tolist())

    return loader
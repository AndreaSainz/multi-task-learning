from multitask_ct.data.config import DatasetConfig
from multitask_ct.data.data_loader import CTDataset


def create_ct_dataset(operator, config: DatasetConfig) -> CTDataset:
    """Construct CTDataset from an operator and DatasetConfig.
    
    Parameters
    ----------
    operator : tomosipo.Operator
        Forward operator used to simulate the sinogram. CTDataset also obtains
        the corresponding transpose operator from it.
    config : DatasetConfig
        Image source, split, phantom, noise, SIRT, and device settings.
    
    Returns
    -------
    CTDataset
        Dataset that returns simulated CT samples for the selected configuration."""
    return CTDataset(
        training=config.split == "train",
        testing=config.split == "test",
        A=operator,
        dimension=config.dimension,
        num_angles=config.num_angles,
        sinogram_noise_std=config.sinogram_noise_std,
        i_0=config.i_0,
        noisy_images=config.noisy_images,
        image_noise_std=config.image_noise_std,
        sirt_images=config.sirt_images,
        sirt_iterations=config.sirt_iterations,
        sirt_alpha=config.sirt_alpha,
        cut=config.cut,
        seed=config.seed,
        max_len=config.max_len,
        device=config.device,
        dataset_name=config.dataset_name,
    )
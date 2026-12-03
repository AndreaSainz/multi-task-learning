from multitask_ct.data.config import DatasetConfig
from multitask_ct.data.data_loader import CTDataset


def create_ct_dataset(operator, config: DatasetConfig) -> CTDataset:
    """Build an MNIST or FashionMNIST CT dataset from a config."""
    return CTDataset(
        training=config.split == "train",
        testing=config.split == "test",
        A=operator,
        dimension=config.dimension,
        num_angles=config.num_angles,
        sigma=config.sigma,
        i_0=config.i_0,
        noisy_images=config.noisy_images,
        sigma_image=config.sigma_image,
        sirt_images=config.sirt_images,
        sirt_iterations=config.sirt_iterations,
        sirt_alpha=config.sirt_alpha,
        cut=config.cut,
        seed=config.seed,
        max_len=config.max_len,
        device=config.device,
        dataset_name=config.dataset_name,
    )
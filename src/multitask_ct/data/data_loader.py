"""MNIST-family datasets with simulated CT measurements.

CTDataset embeds a source image in a larger canvas, projects it with a
TomoSipo operator, and adds Poisson and Gaussian sinogram noise. It can also
return source-image noise or optional SIRT reconstructions.
"""

from torchvision.datasets import FashionMNIST, MNIST
from torch.utils.data import Dataset
from torchvision import transforms
from tomosipo.torch_support import to_autograd
from multitask_ct.ct.sirt import normalization_matrices, sirt_method
from multitask_ct.utils.image_cropping import extract_crops, insert_crop
import numpy as np
import tomosipo as ts
import random
import torch
import math



class CTDataset(Dataset):
    """Create simulated CT samples from MNIST or FashionMNIST images.

    The class loads the selected torchvision split, places each image on a
    padded phantom canvas, simulates its sinogram, and returns the measurement
    together with labels and ground-truth image/location metadata.
    """
    
    def __init__(self, training, testing, A, dimension=(50, 50), num_angles=60, sinogram_noise_std = 0.1, i_0 = 10**5, constant = 10**2, noisy_images=False,
                image_noise_std=0.1, sirt_images = False, sirt_iterations = 30, sirt_alpha = 1/(53.595951080322266)**2,cut = False,  seed = 29072000, max_len = None,  device="cuda", dataset_name="mnist"):
        """Initialize the image source and CT simulation settings.
        
        Parameters
        ----------
        training : bool
            Select the source dataset's training split.
        testing : bool
            Select the source dataset's test split. Exactly one of training and
            testing must be True.
        A : tomosipo.Operator
            Forward projection operator for the configured CT geometry.
        dimension : tuple[int, int]
            Height and width of the padded phantom canvas.
        num_angles : int
            Number of projection angles used when computing SIRT normalization.
        sinogram_noise_std : float
            Standard deviation of additive Gaussian sinogram noise.
        i_0 : float
            Incident photon count for the Poisson noise model.
        constant : float
            Retained legacy parameter; currently stored but not used in sample
            generation.
        noisy_images : bool
            Add a Gaussian-corrupted version of the source image to each sample.
        image_noise_std : float or tuple[float, float]
            Fixed image-noise level or the bounds for sampling one.
        sirt_images : bool
            Compute SIRT reconstructions for each sample.
        sirt_iterations : int, list[int], or tuple[int, int]
            Number of SIRT steps, steps to save, or an inclusive range from which
            intermediate steps are selected.
        sirt_alpha : float
            SIRT relaxation parameter.
        cut : bool
            Allow the source image to extend beyond the canvas boundaries.
        seed : int
            Base seed added to the item index to seed its local generator for
            placement and Gaussian detector noise. Poisson noise, optional source
            image noise, and random SIRT iteration selection use global generators.
        max_len : int or None
            Optional cap on the number of source examples exposed by the dataset.
        device : str or torch.device
            Device used for source images and CT calculations.
        dataset_name : {"mnist", "fashion_mnist"}
            Select the source image dataset. Defaults to MNIST.
        
        Notes
        -----
        When both noisy_images and sirt_images are enabled, the noisy-image branch
        returns first, so SIRT reconstructions are not computed for that sample."""

        self.training = training
        self.testing = testing

        if self.training and self.testing:
            raise ValueError(
                "You cannot be training and testing with the same dataset. "
                "Set exactly one of (training, testing) to True."
            )
        if self.training == self.testing:
            raise ValueError(
                "Exactly one of training and testing must be True."
            )
        
        self.dimension = dimension
        self.H, self.W = self.dimension
        self.num_angles = num_angles
        self.sinogram_noise_std = sinogram_noise_std
        self.i_0 = i_0
        self.constant = constant

       

        # checking image_noise_std is valid 
        if noisy_images:
            if isinstance(image_noise_std, (int, float)):
                if not math.isfinite(image_noise_std):
                    raise ValueError("image_noise_std must be finite and not NaN.")
                if image_noise_std < 0:
                    raise ValueError("image_noise_std must be non-negative.")

            elif isinstance(image_noise_std, (tuple, list)):
                if len(image_noise_std) != 2:
                    raise ValueError("image_noise_std must contain exactly 2 values")

                if not all(isinstance(s, (int, float)) for s in image_noise_std):
                    raise TypeError("image_noise_std values must be numbers")

                if any(s < 0 for s in image_noise_std):
                    raise ValueError("image_noise_std values must be non-negative")

                image_noise_std = sorted(image_noise_std)

            else:
                raise TypeError(
                    "image_noise_std must be a number or a tuple/list of 2 numbers"
                )


        #checking sirt_iterations is a valid value
        if sirt_images:
            if isinstance(sirt_iterations, bool):
                raise TypeError("sirt_iterations must be an integer or a list of integers.")

            if isinstance(sirt_iterations, int):
                if sirt_iterations < 1:
                    raise ValueError("sirt_iterations must be positive")

            elif isinstance(sirt_iterations, list):
                if not sirt_iterations or any(not isinstance(t, int) or t < 1 for t in sirt_iterations):
                    raise ValueError("The list should contain positive intergers")
            
            elif isinstance(sirt_iterations, tuple):
                if (len(sirt_iterations) != 2 or any(not isinstance(t, int) or t < 1 for t in sirt_iterations) or sirt_iterations[0] > sirt_iterations[1]):
                    raise ValueError("The tuple must contain (min, max) positive integers, with min <= max")

            else:
                raise TypeError("Use a interger or a list")

        if sirt_images and isinstance(sirt_iterations, list):
            sirt_iterations = sorted(sirt_iterations)

        if max_len is not None:
            if isinstance(max_len, bool) or not isinstance(max_len, int):
                raise TypeError("max_len must be None or a non-negative integer.")
            if max_len < 0:
                raise ValueError("max_len must be non-negative.")
                
        # for models training (noisy or sirt images)
        self.noisy_images = noisy_images
        self.image_noise_std = image_noise_std
        self.sirt_images = sirt_images
        self.sirt_iterations = sirt_iterations
        self.sirt_alpha = sirt_alpha

        

        self.cut = cut
        self.seed = seed
        self.max_len = max_len
        self.device = torch.device(device)

        #load dataset 
        transform = transforms.ToTensor()

        dataset_classes = { "mnist": MNIST, "fashion_mnist": FashionMNIST,}

        if dataset_name not in dataset_classes:
            valid_names = ", ".join(dataset_classes)
            raise ValueError( f"Unknown dataset_name {dataset_name!r}. " f"Choose one of: {valid_names}.")

        dataset_class = dataset_classes[dataset_name]
        self.data = dataset_class( root="data", train=self.training, download=True, transform=transform,)

        # Create tomosipo volume and projection geometry
        self.A = to_autograd(A,   is_2d=True, num_extra_dims=1)  
        self.AT = to_autograd(A.T, is_2d=True, num_extra_dims=1)

        #normalization matrices
        self.M ,self.D = normalization_matrices(self.A, self.AT, 1, self.H, self.W, self.num_angles, self.device, num_extra_dims=1)

    
    def __len__(self):
        """Return the number of examples available from the selected source split.
        
        If max_len is set, the result is capped at the source dataset length."""
        if self.max_len is not None:
            return min(self.max_len, len(self.data))
        return len(self.data)


    def __repr__(self):
        """Return a short string describing the configured sample cap, split, sinogram
        noise level, and photon count."""

        return (f"MnistDataset(num_samples={self.max_len}, "
                f"Training={self.training}, "
                f"noise=Poisson+Gaussian(σ={self.sinogram_noise_std}), "
                f"i_0={self.i_0})")


    def max_normalize(self, tensor):
        """Scale a tensor by its maximum value.
        
        Parameters
        ----------
        tensor : torch.Tensor
            Input tensor.
        
        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The normalized tensor and the maximum value used for scaling."""
        # calculatin max from tensor
        max_val = tensor.max()

        if max_val == 0:
            return torch.zeros_like(tensor), max_val

        #Normalising
        norm = tensor  / max_val 
        return norm, max_val
    


    def max_denormalize(self, norm_tensor, max_val):
        """Restore a tensor to the scale recorded before max_normalize.
        
        Parameters
        ----------
        norm_tensor : torch.Tensor
            Tensor in normalized scale.
        max_val : torch.Tensor
            Maximum value returned by max_normalize.
        
        Returns
        -------
        torch.Tensor
            Tensor multiplied by max_val."""
        return norm_tensor * max_val  
    
    
    def noise(self, sinogram, g):
        """Simulate Poisson photon-counting and Gaussian detector noise.
        
        The sinogram is max-normalized, converted to photon counts with a Poisson
        draw, transformed back to the log domain, perturbed with Gaussian noise,
        rescaled, and clamped to non-negative values.
        
        Parameters
        ----------
        sinogram : torch.Tensor
            Clean sinogram produced by the forward operator.
        g : torch.Generator
            Per-item generator used for the Gaussian detector-noise draw.
        
        Returns
        -------
        torch.Tensor
            Noisy sinogram with the same shape as the input."""
        # Nomalised sinogram between [0,1] to add noise
        norm_sino,  max_val =  self.max_normalize(sinogram)

       
        # Simulate measured photons using Poisson noise (counting error)
        measured_photons = torch.poisson(self.i_0 * torch.exp(-norm_sino))

        # Avoid log(0) by setting the minimum to 1
        measured_photons = torch.clamp(measured_photons, min=1.0)

        # Convert back to log domain (using Beer–Lambert Law)
        noisy_sinogram = -torch.log(measured_photons / self.i_0)

        # Adding gaussian noise (detector's imperfections)
        gaussian_noise = torch.randn(sinogram.shape, device=sinogram.device, dtype=sinogram.dtype, generator=g) * self.sinogram_noise_std

        # Final result 
        noisy_sinogram += gaussian_noise

        # reaply the normalization
        noisy_sinogram = self.max_denormalize(noisy_sinogram, max_val)

        # no negative 
        noisy_sinogram = torch.clamp(noisy_sinogram, min=0)

        return noisy_sinogram
    
    def padding_and_translation(self,img, g):
        """Place a source image on the padded phantom canvas.
        
        When cut is False, the full source image is placed inside the canvas. When
        cut is True, it may extend beyond the canvas edges and be clipped by tensor
        slicing.
        
        Parameters
        ----------
        img : torch.Tensor
            Source image with shape (1, h, w).
        g : torch.Generator
            Per-item generator used to choose the placement.
        
        Returns
        -------
        tuple[tuple[int, int], torch.Tensor]
            The centre as (row, column), followed by the padded image with shape
            (1, H, W)."""
        #original image dimension
        _, h, w = img.shape

        #creating 0 image 
        im_prim = torch.zeros((1, self.H, self.W), device=self.device)

        ###### ESTO ESTA SIN IMPLEMENTAR #####
        if self.cut:
            raise ("This modality is not implemented yet. Please select cut = False.")
        else: 
            # poistion of the top-left corner of mnist
            x = torch.randint(0, self.H - h + 1, (1,), generator=g, device=self.device).item()
            y = torch.randint(0, self.W - w + 1, (1,), generator=g, device=self.device).item()


            #place the mnist number on the new image
            im_prim[:, x:x+h, y:y+w] = img

            #calculate the coordinates of the mnist image on the new canvas
            center = (x+round(h/2),y+round(w/2))

        return center,im_prim
    
    def __getitem__(self, idx):
        """Generate one phantom and its simulated CT measurement.
        
        The source image is placed at a seed-controlled location, projected, and
        corrupted with the configured sinogram noise. The returned dictionary always
        contains mnist_image, ground_truth_small, noisy_sinogram, ground_truth_image,
        label and centre. Optional keys depend on noisy_images and sirt_images.
        
        Parameters
        ----------
        idx : int
            Index of the source image. It is added to the dataset seed for the local
            placement and Gaussian-noise generator.
        
        Returns
        -------
        dict[str, object]
            When noisy_images is enabled, noisy_ground_truth_image and sampled_image_noise_std are
            returned. Otherwise, when sirt_images is enabled, the sample also
            contains sirt_reconstructions and iteration_normalized.
        """

        sampled_image_noise_std = 0.0
        iteration_normalized = None


        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed + int(idx))

        #get image and label
        img, label = self.data[idx]
        img = img.to(self.device)

        #padding and translation
        center, im_prim = self.padding_and_translation(img, g)

        #sinogram
        sinogram = self.A(im_prim)

        # adding noise
        noisy_sino = self.noise(sinogram, g) 

        # for training models, noisy images
        ground_truth_small = img.clone()
        noisy_ground_truth_small = img.clone()

        
        # true noisy image
        if self.noisy_images:
            #if image_noise_std is a list, we randomdly select a noise level 
            if isinstance(self.image_noise_std, (tuple, list)):
                sampled_image_noise_std = torch.empty(1).uniform_(self.image_noise_std[0], self.image_noise_std[1]).item()
            else:
                # if sampled_image_noise_std is a number all images have the same gaussian noise
                sampled_image_noise_std = float(self.image_noise_std)

            # adding gaussian noise
            noisy_ground_truth_small = (noisy_ground_truth_small + torch.randn_like(ground_truth_small) * sampled_image_noise_std).clamp(0, 1)


            return {
                'mnist_image': img,
                'noisy_ground_truth_image': noisy_ground_truth_small,
                "sampled_image_noise_std": sampled_image_noise_std,
                'ground_truth_small': ground_truth_small,
                'noisy_sinogram': noisy_sino,
                'ground_truth_image': im_prim,
                'label': label,
                'centre': torch.tensor(center, dtype=torch.float32)
            }
        

        # sirt image
        if self.sirt_images:
            #if sirt_iterations is a tuple/list we should return the iteration and  the image
            x = torch.zeros(1, self.H, self.W, device=self.device)
            sirt_recon = []

            if isinstance(self.sirt_iterations, int):
                iters = self.sirt_iterations
                iteration_normalized = 1.0
                save_iterations = []

            elif isinstance(self.sirt_iterations, list):
                iters = max(self.sirt_iterations)
                iteration_normalized = [i / iters for i in self.sirt_iterations]
                save_iterations = list(self.sirt_iterations)

            elif isinstance(self.sirt_iterations, tuple):
                min_iter, max_iter = self.sirt_iterations

                iters = max_iter

                # Always include the first and last iteration
                save_iterations = [min_iter, max_iter]

                # Randomly select 3 additional iterations
                available_iterations = list(range(min_iter + 1, max_iter))

                random_iterations = random.sample(available_iterations, min(3, len(available_iterations)))

                save_iterations.extend(random_iterations)
                save_iterations = sorted(set(save_iterations))

                iteration_normalized = [i / iters for i in save_iterations]

            for i in range(1, iters+1):
                x, _ = sirt_method(self.A, self.AT, x, noisy_sino, self.D, self.M, self.sirt_alpha)
                if i in save_iterations or i == iters:
                    x_crop = extract_crops(x, center)
                    sirt_recon.append(x_crop[0, 0].clone())

            return {
                'mnist_image': img,
                "sirt_reconstructions": sirt_recon,
                "iteration_normalized": iteration_normalized,
                'ground_truth_small': ground_truth_small,
                'noisy_sinogram': noisy_sino,
                'ground_truth_image': im_prim,
                'label': label,
                'centre': torch.tensor(center, dtype=torch.float32)
            }
        




        return {
            'mnist_image': img,
            'ground_truth_small': ground_truth_small,
            'noisy_sinogram': noisy_sino,
            'ground_truth_image': im_prim,
            'label': label,
            'centre': torch.tensor(center, dtype=torch.float32)
        }






class MnistDataset(CTDataset):
    """Compatibility wrapper that always selects the MNIST source dataset."""

    def __init__(self, *args, **kwargs):
        """Initialize CTDataset with dataset_name fixed to "mnist"."""
        kwargs["dataset_name"] = "mnist"
        super().__init__(*args, **kwargs)


class FashionMnistDataset(CTDataset):
    """Compatibility wrapper that always selects FashionMNIST."""

    def __init__(self, *args, **kwargs):
        """Initialize CTDataset with dataset_name fixed to "fashion_mnist"."""
        kwargs["dataset_name"] = "fashion_mnist"
        super().__init__(*args, **kwargs)


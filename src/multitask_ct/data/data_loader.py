"""MNIST-family datasets with simulated CT measurements.

CTDataset embeds an MNIST or FashionMNIST image in a larger canvas, applies
a reproducible translation, projects it with a TomoSipo operator, and adds
Poisson and Gaussian sinogram noise. Optional settings also produce a noisy
source image or SIRT reconstructions.
"""

from torchvision.datasets import FashionMNIST, MNIST
from torch.utils.data import Dataset
from torchvision import transforms
from tomosipo.torch_support import to_autograd
from multitask_ct.ct.SIRT import normalization_matrices, sirt_method
from multitask_ct.utils.image_cropping import extract_crops, insert_crop
import numpy as np
import tomosipo as ts
import random
import torch



class CTDataset(Dataset):
    """Create simulated CT samples from MNIST or FashionMNIST images.

    The class owns the source image dataset, phantom placement, projection
    simulation, and per-sample noise. It can optionally return a noisy source
    image or SIRT reconstructions in addition to the standard sample fields.
    """

    def __init__(self, training, testing, A, dimension=(50, 50), num_angles=60, sigma = 0.1, i_0 = 10**5, constant = 10**2, noisy_images=False,
                sigma_image=0.1, sirt_images = False, sirt_iterations = 30, sirt_alpha = 1/(53.595951080322266)**2,cut = False,  seed = 29072000, max_len = None,  device="cuda", dataset_name="mnist"):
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
        sigma : float
            Standard deviation of additive Gaussian sinogram noise.
        i_0 : float
            Incident photon count for the Poisson noise model.
        constant : float
            Retained legacy parameter; currently stored but not used in sample
            generation.
        noisy_images : bool
            Add a Gaussian-corrupted version of the source image to each sample.
        sigma_image : float or tuple[float, float]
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
            Base seed; sample index is added to a per-item torch.Generator for image
            placement and Gaussian detector noise. Poisson noise and optional
            source-image noise use PyTorch's global random generator; random
            SIRT iteration selection uses Python's global random generator.
        max_len : int or None
            Optional cap on the number of source examples exposed by the dataset.
        device : str or torch.device
            Device used for source images and CT calculations.
        dataset_name : {"mnist", "fashion_mnist"}
            Select the source image dataset. Defaults to MNIST.
        
        Notes
        -----
        If both noisy_images and sirt_images are enabled, the noisy-image branch
        currently returns before SIRT reconstruction is computed."""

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
        self.sigma = sigma
        self.i_0 = i_0
        self.constant = constant

       

        # checking sigma_image is valid 
        if noisy_images:
            if isinstance(sigma_image, (int, float)):
                if sigma_image < 0:
                    raise ValueError("sigma_image must be non-negative")

            elif isinstance(sigma_image, (tuple, list)):
                if len(sigma_image) != 2:
                    raise ValueError("sigma_image must contain exactly 2 values")

                if not all(isinstance(s, (int, float)) for s in sigma_image):
                    raise TypeError("sigma_image values must be numbers")

                if any(s < 0 for s in sigma_image):
                    raise ValueError("sigma_image values must be non-negative")

                sigma_image = sorted(sigma_image)

            else:
                raise TypeError(
                    "sigma_image must be a number or a tuple/list of 2 numbers"
                )


        #checking sirt_iterations is a valid value
        if sirt_images:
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

        # for models training (noisy or sirt images)
        self.noisy_images = noisy_images
        self.sigma_image = sigma_image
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
        """Return a short string describing the current dataset settings.
        
        The representation includes the configured sample cap, split, sinogram
        noise level, and photon count."""

        return (f"MnistDataset(num_samples={self.max_len}, "
                f"Training={self.training}, "
                f"noise=Poisson+Gaussian(σ={self.sigma}), "
                f"i_0={self.i_0})")


    def max_normalize(self, tensor):
        """Scale a tensor by its maximum value.
        
        Parameters
        ----------
        tensor : torch.Tensor
            Input tensor to normalize.
        
        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The normalized tensor and the maximum value used for scaling."""
        # calculatin max from tensor
        max_val = tensor.max()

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
        
        The input sinogram is max-normalized, converted to photon counts with a
        Poisson draw, transformed back to the log domain, perturbed with Gaussian
        noise, rescaled, and clamped to non-negative values.
        
        Parameters
        ----------
        sinogram : torch.Tensor
            Clean sinogram produced by the forward operator.
        g : torch.Generator
            Per-sample generator used for the Gaussian detector noise.
        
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
        gaussian_noise = torch.randn(sinogram.shape, device=sinogram.device, dtype=sinogram.dtype, generator=g) * self.sigma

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
        cut is True, the image may extend beyond its edges and be clipped by tensor
        slicing.
        
        Parameters
        ----------
        img : torch.Tensor
            Source image with shape (1, h, w).
        g : torch.Generator
            Per-sample generator used to choose the placement.
        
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
            # poistion of the top-left corner of mnist
            x = torch.randint(0, self.H, (1,), generator=g, device=self.device).item()
            y = torch.randint(0, self.W, (1,), generator=g, device=self.device).item()


            #place the mnist number on the new image
            im_prim[:, x:x+h, y:y+w] = img

            #calculate the coordinates of the mnist image on the new canvas
            center = (x+round(h/2),y+round(w/2))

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
        
        The source image is embedded at a seed-controlled location, projected, and
        corrupted with the configured sinogram noise. The returned dictionary always
        contains the source image, padded ground truth, sinogram, label, and centre.
        Optional keys depend on noisy_images and sirt_images.
        
        Parameters
        ----------
        idx : int
            Index of the source image. It is added to the dataset seed for
            reproducible placement and noise.
        
        Returns
        -------
        dict[str, object]
            Sample fields include mnist_image, ground_truth_small, noisy_sinogram,
            ground_truth_image, label, and centre. When noisy_images is enabled,
            noisy_ground_truth_image and sigma are also returned. When sirt_images
            is enabled and the noisy_images branch is not active,
            sirt_reconstructions and iteration_normalized are returned."""
        sigma = 0.0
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
            #if sigma_images is a list, we randomdly select a noise level 
            if isinstance(self.sigma_image, (tuple, list)):
                sigma = torch.empty(1).uniform_(self.sigma_image[0],self.sigma_image[1]).item()
            else:
                # if sigma is a number all images have the same gaussian noise
                sigma = float(self.sigma_image)

            # adding gaussian noise
            noisy_ground_truth_small = (noisy_ground_truth_small + torch.randn_like(ground_truth_small) * sigma).clamp(0, 1)


            return {
                'mnist_image': img,
                'noisy_ground_truth_image': noisy_ground_truth_small,
                "sigma": sigma,
                'ground_truth_small': ground_truth_small,
                'noisy_sinogram': noisy_sino,
                'ground_truth_image': im_prim,
                'label': label,
                'centre': torch.tensor(center, dtype=torch.float32)
            }
        

        # sirt image
        if self.sirt_images:
            #if sirt_iterations is a tuple/list we should return the iteration and  
            x = torch.zeros(1, self.H, self.W, device=self.device)
            sirt_recon = []
            if isinstance(self.sirt_iterations, int):
                iters = self.sirt_iterations
                iteration_normalized = 1.0
                save_iterations = []

            elif isinstance(self.sirt_iterations, list):
                iters = max(self.sirt_iterations)
                iteration_normalized = [ i / iters for i in self.sirt_iterations]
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
                    sirt_recon.append(x_crop.squeeze(0).clone())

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
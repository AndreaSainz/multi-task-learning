import torch
import torch.nn as nn


class DiffusionClassifier(nn.Module):
    """Diffusion Classifier based on Li et al. (2023).

    All diffusion timesteps contribute equally to the average
    squared noise-prediction error.
    
    Estimate class probabilities with a conditional diffusion model.

    For each input image, the classifier adds noise at several diffusion
    timesteps and asks the conditional score model to predict that noise
    under each candidate class. It averages the squared prediction errors
    and converts their negatives into a probability distribution with softmax.

    This class does not train the score model. Its probabilities are
    approximate and are not calibrated automatically.
    """

    def __init__( self, score_model, alphabar_t, *, num_classes=10, num_trials=32, temperature=1):
        """Initialize the diffusion-based classifier.

        Args:
            score_model: Trained conditional diffusion model. It must accept
                ``(x_t, labels, normalized_timesteps, context_mask)`` and
                return a noise prediction with the same shape as ``x_t``.
            alphabar_t: One-dimensional diffusion schedule with ``T + 1``
                entries. The classifier uses it to construct noisy inputs.
            num_classes: Number of candidate classes. Labels are the integer
                indices from ``0`` to ``num_classes - 1``.
            num_trials: Number of diffusion timesteps used to estimate the
                noise-prediction error. The timesteps are evenly spaced.
            temperature: Positive softmax temperature. Larger values produce
                a flatter probability distribution; smaller values produce
                a sharper one. It is not fitted automatically. The temperature 
                parameter can be adjusted to calibrate the probabilities produced 
                by the diffusion-based classifier.

        Raises:
            ValueError: If ``temperature`` is not positive, ``num_classes``
                is less than two, or ``num_trials`` is not positive.
        """

        super().__init__()

        if temperature <= 0:
            raise ValueError("temperature should be positive")
        
        if num_classes <= 1:
            raise ValueError("num_classes must be bigger than 1.")
        if num_trials <= 0:
            raise ValueError("num_trials must be positive.")

        self.score_model = score_model
        self.num_classes = num_classes
        self.num_trials = num_trials
        self.temperature = float(temperature)

        # Parameter with T+1 entries. The result depend on it but we do not need the gradient of it
        self.register_buffer( "alphabar_t", torch.as_tensor(alphabar_t, dtype=torch.float32).detach().clone())

    def forward(self, images, tau_step):
        """Estimate class probabilities for a batch of images.

        The same noisy image and Gaussian noise are used to evaluate every
        candidate class within each trial. The classifier averages the squared
        noise-prediction errors across trials, negates and scales them by the
        temperature, then applies softmax.

        Args:
            images: Image batch with shape ``(batch_size, channels, height, width)``.

        Returns:
            Tensor of shape ``(batch_size, num_classes)``. Each row contains
            non-negative class probabilities that sum to one.

        Raises:
            ValueError: If ``images`` is not a non-empty 4D tensor, the diffusion
                schedule is too short, or the score model returns an invalid shape.

        Note:
            The score model is put in evaluation mode and inference mode is used.
        """

        if images.ndim != 4:
            raise ValueError(f"Images shape should be (B, C, H, W); received {tuple(images.shape)}.")
        if images.shape[0] == 0:
            raise ValueError("Images cannot be empty.")

        num_diffusion_steps = self.alphabar_t.numel() - 1
        if num_diffusion_steps < 1:
            raise ValueError("alphabar_t should contain at least two values.")

        
        batch_size = images.shape[0]
        device = images.device
        dtype = images.dtype

        
        # we do not want to track gradients
        self.score_model.eval()

        with torch.inference_mode():

            if tau_step > 0:
                # this makes the diffussion model conditional
                labels_tau = torch.zeros(batch_size, device=device, dtype=torch.long)

                # denoising to x_0
                t_tau = torch.full((batch_size,), (tau_step + 1) / num_diffusion_steps, device=device, dtype=dtype)
                context_mask_tau = torch.ones(batch_size, device=device, dtype=dtype)
                
                # predict noise en images using unconditional model
                eps_tau_hat = self.score_model(images,labels_tau, t_tau, context_mask_tau)
                alpha_bar_tau = self.alphabar_t[tau_step].to(device=device, dtype=dtype)
                
                # denoising estimated \hat{x}_0 = (images - \sqrt{1 - \bar{\alpha}_\tau} * \epsilon) / \sqrt{\bar{\alpha}_\tau}
                x_0_hat = (images - (1.0 - alpha_bar_tau).sqrt() * eps_tau_hat) / alpha_bar_tau.sqrt()
                x_0_hat = x_0_hat.clamp(0, 1)
            else: 
                x_0_hat = images.clone()
        
            context_mask = torch.zeros( self.num_classes * batch_size, device=device, dtype=dtype)
            # Select evenly spaced times on the Timestamp of the diffusion model (num_trials) 
            # To be able to compare between classes, each time and epsilon (noise) should be shared
            available_steps = num_diffusion_steps - tau_step - 1
            num_trials = min( self.num_trials, available_steps)
            timesteps = torch.linspace( tau_step + 1, num_diffusion_steps - 1, steps=num_trials, device=images.device ).round().long()
            error_sum = torch.zeros(batch_size, self.num_classes, device=device, dtype=dtype)
            
            for timestep in timesteps:
                #random gaussian noise, different for each time but not for each class
                eps = torch.randn(x_0_hat.shape, device=device, dtype=dtype,)

                #from trained model
                alpha_bar = self.alphabar_t[timestep].to(device=device, dtype=dtype)

                # add noise to "clean" image
                x_t = (alpha_bar.sqrt() * x_0_hat+ (1.0 - alpha_bar).sqrt() * eps)

                # We need a copy of the image and the noise for each class 
                x_by_class = x_t.unsqueeze(0).expand(self.num_classes, -1, -1, -1, -1).reshape(self.num_classes * batch_size, *x_0_hat.shape[1:])
                eps_by_class = eps.unsqueeze(0).expand(self.num_classes, -1, -1, -1, -1).reshape(self.num_classes * batch_size, *x_0_hat.shape[1:])

                #initialize labels
                labels = torch.arange(self.num_classes, device=device).repeat_interleave(batch_size)

                
                # timestap starts in 0 and should be normalised (between 0 and 1)
                t_model = torch.full((self.num_classes * batch_size,), (timestep.item() + 1) / num_diffusion_steps, device=device, dtype=dtype)
               

                #predicted noise
                eps_hat = self.score_model(x_by_class, labels, t_model, context_mask)

                # validation to check shapes
                if eps_hat.shape != eps_by_class.shape:
                    raise ValueError( "score_model should give the output as x_t; " f"returned {tuple(eps_hat.shape)}.")

                # Mean Square Error for all classes
                errors = (eps_hat - eps_by_class).square()
                errors = errors.flatten(start_dim=1).sum(dim=1)
                errors = errors.reshape(self.num_classes, batch_size).T

                error_sum += errors

        mean_error = error_sum / self.num_trials

        #temperature help with the entropy (we are not interested in very narrow distributions)
        logits = -mean_error / self.temperature
        probabilities = torch.softmax(logits, dim=1)
        return probabilities

    @torch.inference_mode()
    def predict(self, images, tau_step):
        """Return the most likely class index for each image.

        Args:
            images: Image batch with shape ``(batch_size, channels, height, width)``.

        Returns:
            Tensor of shape ``(batch_size,)`` containing the index of the
            highest-probability class for each image.
        """
        return self(images, tau_step).argmax(dim=1)



class ApproximatedPosteriorNoisedDiffusionClassifier(DiffusionClassifier):
    """APNDC-style classifier based on Chen et al.

    The input is a Gaussian-corrupted image in VE coordinates.
    The score model must support unconditional prediction.
    """

    @torch.inference_mode()
    def forward(self, images, *, tau_step):
        """Classify images with a specified initial noise level.

        images has shape (B, C, H, W) and uses VE coordinates.
        tau_step is the corresponding diffusion schedule index.
        """

        if images.ndim != 4 or images.shape[0] == 0:
            raise ValueError("images must have shape (B, C, H, W).")

        num_diffusion_steps = self.alphabar_t.numel() - 1

        if isinstance(tau_step, bool) or not isinstance(tau_step, int):
            raise TypeError("tau_step must be an integer.")

        if not 0 <= tau_step < num_diffusion_steps - 1:
            raise ValueError("tau_step must leave at least one later timestep.")

        self.score_model.eval()

        batch_size = images.shape[0]
        device = images.device
        dtype = images.dtype

       
        # Estimate the clean image without class conditioning.
        
        alpha_bar_tau = self.alphabar_t[tau_step].to( device=device, dtype=dtype)

        # Convert the input from Variance exploding to variance preserving
        x_tau_vp = alpha_bar_tau.sqrt() * images

        # no labels
        labels_tau = torch.zeros(batch_size, device=device, dtype=torch.long)


        t_tau = torch.full( (batch_size,), (tau_step + 1) / num_diffusion_steps, device=device, dtype=dtype)

        # unconditional
        context_mask_tau = torch.ones( batch_size, device=device, dtype=dtype)

        eps_tau_hat = self.score_model( x_tau_vp, labels_tau, t_tau, context_mask_tau)

        x_0_hat = ( x_tau_vp - (1 - alpha_bar_tau).sqrt() * eps_tau_hat) / alpha_bar_tau.sqrt()

       
        # Select timesteps above the initial noise level.
        available_steps = num_diffusion_steps - tau_step - 1
        num_trials = min( self.num_trials, available_steps)
        timesteps = torch.linspace( tau_step + 1, num_diffusion_steps - 1, steps=num_trials).round().long().tolist()
        error_sum = torch.zeros( batch_size, self.num_classes, device=device, dtype=dtype)

        
        # Calculate weighted errors for each class.
        
        for timestep in timesteps:

            alpha_bar = self.alphabar_t[timestep].to(device=device,dtype=dtype)
            alpha_bar_prev = self.alphabar_t[timestep - 1].to(device=device,dtype=dtype)

            # Noise levels in VE coordinates.
            sigma = ((1 - alpha_bar) / alpha_bar).sqrt()
            sigma_prev = ((1 - alpha_bar_prev) / alpha_bar_prev).sqrt()

            # APNDC weight expressed in noise-error coordinates.
            weight = (sigma - sigma_prev) / sigma

            # Generate noise from the estimated clean image.
            noise = torch.randn_like(x_0_hat)

            x_t = ( alpha_bar.sqrt() * x_0_hat + (1 - alpha_bar).sqrt() * noise)


            # weighted mean Square Error for all classes
            errors = (eps_hat - eps_by_class).square()
            errors = errors.flatten(start_dim=1).sum(dim=1)
            errors = errors.reshape(self.num_classes, batch_size).T

            # APNDC — timestep-dependent weight.
            error_sum += weight * errors

        # Approximate the sum over all available timesteps.
        weighted_error = error_sum * (available_steps / num_trials)
        logits = -weighted_error / self.temperature

        return torch.softmax(logits, dim=1)
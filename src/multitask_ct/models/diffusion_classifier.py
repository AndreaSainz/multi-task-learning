import torch
import torch.nn as nn


class DiffusionClassifier(nn.Module):
    """Estimate class probabilities with a conditional diffusion model.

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

    def forward(self, images):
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

        # Select evenly spaced times on the Timestamp of the diffusion model (num_trials) 
        # To be able to compare between classes, each time and epsilon (noise) should be shared
        timesteps = torch.linspace( 0, num_diffusion_steps - 1, steps=self.num_trials, device=images.device ).round().long()

        batch_size = images.shape[0]
        device = images.device
        dtype = images.dtype
        error_sum = torch.zeros(batch_size, self.num_classes, device=device, dtype=dtype)

        # we do not want to track gradients
        self.score_model.eval()

        with torch.inference_mode():
            for timestep in timesteps:
                #random gaussian noise, different for each tiem but not for each class
                eps = torch.randn(images.shape, device=device, dtype=dtype,)

                #from trained model
                alpha_bar = self.alphabar_t[timestep].to(device=device, dtype=dtype)

                # Add noise to "clean" image
                x_t = (alpha_bar.sqrt() * images+ (1.0 - alpha_bar).sqrt() * eps)

                # We need a copy of the image and the noise for each class 
                x_by_class = (x_t.unsqueeze(0).expand(self.num_classes, -1, -1, -1, -1).reshape(self.num_classes * batch_size, *images.shape[1:]))
                eps_by_class = (eps.unsqueeze(0).expand(self.num_classes, -1, -1, -1, -1).reshape(self.num_classes * batch_size, *images.shape[1:]))

                #initialize labels
                labels = torch.arange(self.num_classes, device=device).repeat_interleave(batch_size)

                
                # timestap starts in 0 and should be normalised (between 0 and 1)
                t_model = torch.full((self.num_classes * batch_size,), (timestep.item() + 1) / num_diffusion_steps, device=device, dtype=dtype)
                # this makes the diffussion model conditional
                context_mask = torch.zeros( self.num_classes * batch_size, device=device, dtype=dtype,)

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
    def predict(self, images):
        """Return the most likely class index for each image.

        Args:
            images: Image batch with shape ``(batch_size, channels, height, width)``.

        Returns:
            Tensor of shape ``(batch_size,)`` containing the index of the
            highest-probability class for each image.
        """
        return self(images).argmax(dim=1)
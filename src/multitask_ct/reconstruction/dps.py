


def dps_reconstruct( y, digit_class, *, score_model, alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab, 
    context_mask, A_torch, AT_torch, D, M, image_shape, num_steps, zeta_scale, sigma_scale):

    # this line assure that if you want to iterate less tha the diffusion number of steps you take the correct iterations
    iters = np.unique(np.linspace(0, T-1, I).astype(int))
    

    #hyperparameters
    zeta_schedule = torch.linspace(0.0, zeta_scale, I)
    sigma_schedule = torch.linspace(0.0, sigma_scale, I)

    B = y.shape[0]
    device = y.device
    
    # initilize the image
    x = torch.randn((B, 1, 28, 28), device=device)

    #DPS 
    for i in reversed(iters):

        if i > 0:
            alpha_bar_prev = alphabar_t[i - 1]
        else:
            alpha_bar_prev = torch.ones_like(alphabar_t[i])

        t_input = torch.full((B,), (i+1)/T, device=device, dtype=torch.float32)

        # score value for x_i in time i
        x = x.detach().requires_grad_(True)
        eps_hat = score_model(x, digit_class, t_input, context_mask)
        score_value = - eps_hat / sqrtmab[i]

        # new image based on the diffusion process (clean image)
        x_0 = (x + (1-alphabar_t[i])*score_value)/sqrtab[i]

        # random noise (same size as images)
        z = torch.randn_like(x)

        # posterior mean (last value of sigma should be 0)
        x_1 = (((alpha_t[i])**(0.5))*(1-alpha_bar_prev)/(1-alphabar_t[i])) * x + (torch.sqrt(alpha_bar_prev)*beta_t[i]/(1-alphabar_t[i])) * x_0 + sigma_schedule[i]*z
        

        # Reconstruction step (make sure the image looks similar to the data)
        _ , grad = sirt_method(A_torch, AT_torch, x_0, y, D, M, zeta_schedule[i])
        x = x_1 + grad
        

        if batch_id <2 and i%50 == 0:
            # Save batch reconstructions as a grid
            B = len(x)

            ncols = int(np.ceil(np.sqrt(B)))
            nrows = int(np.ceil(B / ncols))

            fig = plt.figure(figsize=(ncols * 1.5 + 0.4, nrows * 1.5),constrained_layout=True)
            gs = fig.add_gridspec( nrows, ncols + 1, width_ratios=[1] * ncols + [0.04])

            # Create image axes
            axes = [ fig.add_subplot(gs[r, c]) for r in range(nrows) for c in range(ncols)]

            # Common colorbar axis
            cax = fig.add_subplot(gs[:, -1])

            # Plot images
            for j in range(B):
                img = x[j].detach().cpu().squeeze().numpy()
                im = axes[j].imshow(img,cmap="gray",vmin=0,vmax=1,interpolation="nearest")
                axes[j].axis("off")

            # Hide unused axes
            for j in range(B, len(axes)):
                axes[j].axis("off")

            # Shared colorbar
            fig.colorbar(im, cax=cax)
            fig.savefig(os.path.join( results_dir, f"unconditional_reconstruction_batch_{batch_id}_iter_{i}.png"),dpi=200,bbox_inches="tight",pad_inches=0.05)
            plt.close(fig)

    return x.detach() 


def dps_step( x_t, timestep, y, digit_class, *, score_model, context_mask, alpha_t, beta_t, alphabar_t, sqrtab, sqrtmab, A_torch, AT_torch, D, M, zeta, sigma):
    
    B = y.shape[0]
    device = y.device

    i = timestep
    x = x_t
    

    # one step DPS 
    
    if i > 0:
        alpha_bar_prev = alphabar_t[i - 1]
    else:
        alpha_bar_prev = torch.ones_like(alphabar_t[i])

    t_input = torch.full((B,), (i+1)/T, device=device, dtype=torch.float32)

    # score value for x_i in time i
    x = x.detach().requires_grad_(True)
    eps_hat = score_model(x, digit_class, t_input, context_mask)
    score_value = - eps_hat / sqrtmab[i]

    # new image based on the diffusion process (clean image)
    x_0 = (x + (1-alphabar_t[i])*score_value)/sqrtab[i]

    # random noise (same size as images)
    z = torch.randn_like(x)

    # posterior mean (last value of sigma should be 0)
    x_1 = (((alpha_t[i])**(0.5))*(1-alpha_bar_prev)/(1-alphabar_t[i])) * x + (torch.sqrt(alpha_bar_prev)*beta_t[i]/(1-alphabar_t[i])) * x_0 + sigma*z
    

    # Reconstruction step (make sure the image looks similar to the data)
    _ , grad = sirt_method(A_torch, AT_torch, x_0, y, D, M, zeta)
    x = x_1 + grad
    
    return x.detach() 

    
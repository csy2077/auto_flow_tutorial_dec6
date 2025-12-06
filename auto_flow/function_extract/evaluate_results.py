import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from ehtim.observing.obs_helpers import *
import torch
import numpy as np
from scipy.ndimage import zoom


# --- Extracted Dependencies ---

def get_rmse_numpy(ground_truth, computed_result):
    """Compute RMSE between ground truth and computed result."""
    diff = ground_truth - computed_result
    squared_diff = np.square(diff)
    mean_squared_error = np.mean(squared_diff)
    return np.sqrt(mean_squared_error)

def evaluate_results(data, results, args, device):
    """Evaluate the results with metrics and visualization."""
    npix = data['npix']
    gt_path = data['gt_path']
    save_path = args.save_path

    img_generator = results['img_generator']
    logscale_factor = results['logscale_factor']

    # Generate samples for evaluation
    n_sample = 1024
    z_sample = torch.randn(n_sample, npix * npix).to(device=device)

    img_samp, logdet = img_generator.reverse(z_sample)
    img_samp = img_samp.reshape((-1, npix, npix))

    logscale_factor_value = logscale_factor.forward()
    scale_factor = torch.exp(logscale_factor_value)
    img = torch.nn.Softplus()(img_samp) * scale_factor
    image = img.detach().cpu().numpy()

    # Load ground truth and compute RMSE
    gt_file_path = gt_path
    try:
        with astropy.io.fits.open(gt_file_path) as hdul:
            ground_truth_image = np.expand_dims(hdul[0].data[::-1], axis=0)
        result_upscaled = zoom(image, 4, order=3)
        rmse_val_numpy = get_rmse_numpy(ground_truth_image, result_upscaled)
        print(f"\nRMSE (computed with NumPy): {rmse_val_numpy}")
    except Exception as e:
        print(f"Could not load ground truth for RMSE computation: {e}")
        rmse_val_numpy = None

    # t-SNE visualization
    X = image.reshape((-1, npix * npix))
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42)
    X_embedded = tsne.fit_transform(X)

    x = X_embedded[:, 0]
    y = X_embedded[:, 1]

    kmeans = KMeans(n_clusters=2, random_state=0).fit(X_embedded)

    plt.figure(figsize=(10, 6))
    plt.scatter(x[kmeans.labels_ == 0], y[kmeans.labels_ == 0], c='blue', marker='.', s=50)
    plt.scatter(x[kmeans.labels_ == 1], y[kmeans.labels_ == 1], c='red', marker='.', s=50)
    plt.xlabel('t-SNE Dimension #1', fontsize=16)
    plt.ylabel('t-SNE Dimension #2', fontsize=16)
    plt.savefig(os.path.join(save_path, 'tsne_cluster_plot.png'))
    plt.close()

    # Plot mean and std of each mode
    img_mean1 = np.mean(image[kmeans.labels_ == 0], 0)
    img_std1 = np.std(image[kmeans.labels_ == 0], 0)
    img_mean2 = np.mean(image[kmeans.labels_ == 1], 0)
    img_std2 = np.std(image[kmeans.labels_ == 1], 0)

    fig, axs = plt.subplots(2, 2, figsize=(8, 8))

    # Plot mode#1
    im = axs[0, 0].imshow(img_mean1, vmin=0, vmax=2.2e-2)
    axs[0, 0].set(ylabel='mode#1', xlabel='')
    cbar = fig.colorbar(im, ax=axs[0, 0])
    cbar.ax.tick_params(labelsize=8)

    im = axs[0, 1].imshow(img_std1, vmin=0, vmax=2.2e-3)
    axs[0, 1].set(ylabel=' ', xlabel='')
    cbar = fig.colorbar(im, ax=axs[0, 1])
    cbar.ax.tick_params(labelsize=8)

    # Plot mode#2
    im = axs[1, 0].imshow(img_mean2, vmin=0, vmax=2.2e-2)
    axs[1, 0].set(ylabel='mode#2', xlabel='mean')
    cbar = fig.colorbar(im, ax=axs[1, 0])
    cbar.ax.tick_params(labelsize=8)

    im = axs[1, 1].imshow(img_std2, vmin=0, vmax=2.2e-3)
    axs[1, 1].set(ylabel='', xlabel='std')
    cbar = fig.colorbar(im, ax=axs[1, 1])
    cbar.ax.tick_params(labelsize=8)

    for ax in axs.flat:
        ax.label_outer()
    fig.savefig(os.path.join(save_path, 'modes_plot.png'))
    plt.close()

    evaluation = {
        'rmse': rmse_val_numpy,
        'tsne_embedding': X_embedded,
        'kmeans_labels': kmeans.labels_,
        'mode1_mean': img_mean1,
        'mode1_std': img_std1,
        'mode2_mean': img_mean2,
        'mode2_std': img_std2,
        'samples': image
    }

    print("\nEvaluation complete. Results saved to:", save_path)

    return evaluation

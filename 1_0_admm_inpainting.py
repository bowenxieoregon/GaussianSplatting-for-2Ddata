import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.optim.lr_scheduler import LinearLR
import torch.nn as nn
import torch
import gc
import os
import imageio
import yaml
from datetime import datetime
from PIL import Image
import requests
import bm3d
from scipy import ndimage
import math
from pathlib import Path
from typing import Literal, Optional
import tyro
from torch import Tensor, optim
from gsplat import rasterization, rasterization_2dgs
import bm3d
import wandb

rss_data = np.load("image_gain_new_test.npy")
#normalize to 0-1
rss_data = (rss_data + 147) / 100

mask = np.load("building_mask_test.npy").astype(bool)
mask = ~mask
mask_torch = torch.from_numpy(mask)
rss_data = mask * rss_data

mask = np.expand_dims(mask, axis=-1)  # Expand dimensions to make it 3D
rss_data = np.expand_dims(rss_data, axis=-1)  # Expand dimensions to make it 3D
print(f"free space has totally {np.sum(mask)} points")
print(f"obstacle space has totally {np.sum(~mask)} points")


original_array = rss_data
original_array = np.array(original_array) #(256, 256, 1)
width, height, _ = original_array.shape
image_array = original_array

#sample
num_samples = 2431#5% of the free space

valid_indices = np.argwhere(mask.squeeze())  # Get indices of non-zero elements
np.random.shuffle(valid_indices)
coords = valid_indices[:num_samples] #(N, 2) where N = num_samples

coords = np.load("sampling_5per_test.npy")
print(f"Number of samples is {len(coords)} and coords shape is {coords.shape}")


shape_ori = (256,256)
coords_mask_sample = np.zeros(shape_ori, dtype=np.uint8)
coords_mask_sample[coords[:, 0], coords[:, 1]] = 1
coords_mask_sample = np.expand_dims(coords_mask_sample, axis=-1)
print(f"sum0 = {np.count_nonzero(coords_mask_sample)}")
print(f"sum1 = {np.count_nonzero(~mask)}")

#loss func for pure test image
def create_window(window_size, channel):
    def gaussian(window_size, sigma):
        gauss = torch.exp(torch.tensor([-(x - window_size//2)**2/float(2*sigma**2) for x in range(window_size)]))
        return gauss/gauss.sum()

    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = torch.autograd.Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())

    return window

def ssim(img1, img2, window_size=11, size_average=True):

    (_, _, channel) = img1.size()

    img1 = img1.unsqueeze(0).permute(0, 3, 1, 2)
    img2 = img2.unsqueeze(0).permute(0, 3, 1, 2)


    # Parameters for SSIM
    C1 = 0.01**2
    C2 = 0.03**2

    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=channel)
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1*img1, window, padding=window_size//2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2*img2, window, padding=window_size//2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1*img2, window, padding=window_size//2, groups=channel) - mu1_mu2

    SSIM_numerator = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))
    SSIM_denominator = ((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))
    SSIM = SSIM_numerator / SSIM_denominator

    return torch.clamp(SSIM, 0, 1)

def d_ssim_loss(img1, img2, window_size=11, size_average=True):
    return ssim(img1, img2, window_size, size_average).mean()

def evaluate_interpolation(recovered_data, target_tensor, total_mask):
    """
    Evaluate interpolation quality using MSE and MAE.
    Only evaluates on non-sampled regions.
    """
    # Only evaluate on non-sampled regions
    eval_mask = torch.from_numpy(mask.squeeze()).bool()
    aa = total_mask.squeeze()
    
    if torch.sum(eval_mask) == 0:
        print("Warning: No points to evaluate (all points were sampled)")
        return float('inf'), float('inf')
    
    a = 10 ** ((100 * recovered_data[eval_mask] - 147) / 10)
    b = 10 ** ((100 * target_tensor[eval_mask] - 147) / 10)
    # real_loss = (torch.sum((recovered_data[eval_mask] - target_tensor[eval_mask])**2) / torch.sum(target_tensor[eval_mask]**2)).item()
    real_loss = (torch.sum((a - b)**2) / torch.sum(b**2))
    #real_loss = torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * recovered_data - torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2)
    ssim_loss = d_ssim_loss(mask_torch * recovered_data.unsqueeze(-1), mask_torch * target_tensor.unsqueeze(-1))
    
    return real_loss, ssim_loss

# ... existing code ...
#training loop
admm_loop = 1001
rho = 1
lambda_param = 20 * rho
coords_mask_sample_torch = torch.from_numpy(coords_mask_sample.squeeze())
# num_epochs_admm = 301
X = torch.randn(256, 256) #torch.from_numpy(coords_mask_sample.squeeze()).to(device) * torch.from_numpy(image_array.squeeze()).to(device)
# X = torch.load("0_tps_1percent_test.pt", weights_only=True)
# X = (X + 147) / 100
X = X.float()
X = mask_torch * X

U = 0.0000 * torch.randn_like(X)#torch.zeros_like(X)
image_array_torch = torch.from_numpy(image_array.squeeze())
Z = X
best_loss = 100

# wandb.init(project="gaussian_splatting", entity="xiao-fu-lab", name='pure_admm_pnp')

for admm_iter in range(admm_loop):
    #First use Gaussian splatting 
    # X = (coords_mask_sample_torch.squeeze() * image_array_torch.squeeze() + rho * (Z)).div(coords_mask_sample_torch.squeeze() + rho)
    X = (coords_mask_sample_torch.squeeze() * image_array_torch.squeeze() + rho * (Z)).div(coords_mask_sample_torch.squeeze() + rho)
    #Then use deep denoiser
    with torch.no_grad():
        Z = X
        Z_np = Z.cpu().numpy()
        sigma_est = math.sqrt(0.45) / (1.1 ** (admm_iter))
        Z_np = bm3d.bm3d(Z_np, sigma_psd=sigma_est)
        Z = torch.from_numpy(Z_np)
    #Finally update dual variable
    # with torch.no_grad():
    #     U = U + X - Z
    
    real_loss, ssim_loss = evaluate_interpolation(X.float(), image_array_torch.squeeze(), coords_mask_sample_torch.squeeze())
    real_loss_z, ssim_loss_z = evaluate_interpolation(Z.float(), image_array_torch.squeeze(), coords_mask_sample_torch.squeeze())
    print(f"admm_iter = {admm_iter},dual distance = {torch.norm(X - Z).item()}, real loss x= {real_loss.item()}, ssim loss x= {ssim_loss.item()}, real loss z = {real_loss_z.item()}, ssim loss z = {ssim_loss_z.item()}")
    # wandb.log({"RMSE": real_loss.item(), "ssim_loss": ssim_loss.item()})
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].contourf(mask.squeeze() * (100 * X.numpy() - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
    ax[0].set_title('X')
    ax[0].axis('off')
    ax[1].contourf(mask.squeeze() * (100 * Z.squeeze().numpy() - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
    ax[1].set_title('Z')
    ax[1].axis('off')
    plt.tight_layout()
    filename = f"admm_iter{admm_iter}.jpg"
    fig.savefig(filename, dpi = 300, bbox_inches='tight')
    plt.clf()  # Clear the current figure
    plt.close()  # Close the current figure
    # if admm_iter > 3:
    #     if real_loss.item() < best_loss:
    #         best_loss = real_loss.item()
    #         torch.save(X, f"0_admm_X_{admm_iter}_1percent_test.pt")
    #         print(f"best loss = {best_loss}")

# torch.save(X, "0_admm.pt")
# X = torch.load("admm_X.pt")









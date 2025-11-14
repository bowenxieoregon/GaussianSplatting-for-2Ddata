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
from torch.optim import Adam
from datetime import datetime
from PIL import Image
import requests
from scipy.interpolate import griddata
from scipy.ndimage import distance_transform_edt
import cv2
from torchmetrics.image import StructuralSimilarityIndexMeasure
# from noiser import add_noise_np, add_noise_torch

device = "cuda" if torch.cuda.is_available() else "cpu"

rss_data = np.load("image_gain_new_test.npy")
mask = np.load("building_mask_test.npy").astype(bool)
rss_data[mask] = -10000

print(f"max is rssdata {np.max(rss_data)}")
print(f"min is rssdata {np.min(rss_data)}")

mask = ~mask
rss_data = mask * rss_data
mask = np.expand_dims(mask, axis=-1)  # Expand dimensions to make it 3D
rss_data = np.expand_dims(rss_data, axis=-1)  # Expand dimensions to make it 3D
print(f"free space has totally {np.sum(mask)} points")
print(f"obstacle space has totally {np.sum(~mask)} points")



original_array = rss_data
original_array = np.array(original_array) #(256, 256, 1)
width, height, _ = original_array.shape

image_array = original_array
target_tensor = torch.tensor(image_array, dtype=torch.float32, device=device)


#sample
num_samples = 489#2445 #5% of the free space

valid_indices = np.argwhere(mask.squeeze())  # Get indices of non-zero elements
np.random.shuffle(valid_indices)
coords = valid_indices[:num_samples] #(N, 2) where N = num_samples
np.save("sampling_1percent_test.npy", coords)
# coords = np.load("new_building_data_sampling.npy")
print(f"Number of samples is {len(coords)} and coords shape is {coords.shape}, max is {np.max(rss_data.squeeze()[coords[:, 0], coords[:, 1]])}, min is {np.min(rss_data.squeeze()[coords[:, 0], coords[:, 1]])}")


shape_ori = (256,256)
coords_mask_sample = np.zeros(shape_ori, dtype=np.uint8)
coords_mask_sample[coords[:, 0], coords[:, 1]] = 1
coords_mask_sample = np.expand_dims(coords_mask_sample, axis=-1)
print(f"sum0 = {np.count_nonzero(coords_mask_sample)}")
print(f"sum1 = {np.count_nonzero(~mask)}")

# print(f"sum1 = {}")
mask_ori = torch.from_numpy((~mask).astype(np.uint8)).to(device)
total_mask = 0 * (~mask).astype(np.uint8) + coords_mask_sample #exclude the building mask
total_mask = torch.from_numpy(total_mask).to(device)

print(f"total mask is {torch.count_nonzero(total_mask)}")

total_mask = total_mask.squeeze()
target_tensor = target_tensor.squeeze()
# target_ori = target_tensor.clone()

# target_tensor = add_noise_torch(target_tensor, 20)


print(f"total mask shape is {total_mask.shape}")
print(f"target tensor shape is {target_tensor.shape}")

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

# ... existing code ...

def linear_interpolation(total_mask, target_tensor):
    """
    Simple linear interpolation using scipy's griddata with linear method.
    
    Args:
        total_mask: torch.Tensor of shape [256, 256], binary mask indicating sampled locations
        target_tensor: torch.Tensor of shape [256, 256], ground truth data
    
    Returns:
        recovered_data: torch.Tensor of shape [256, 256], linearly interpolated data
    """
    print("Starting linear interpolation...")
    
    # Convert to numpy for scipy operations
    mask_np = total_mask.cpu().numpy().astype(bool)
    data_np = target_tensor.cpu().numpy()
    sampled_data = mask_np * data_np

    
    H, W = mask_np.shape
    
    # Create coordinate grids
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # Get known points (where mask is True)
    known_points = np.column_stack([y_coords[mask_np], x_coords[mask_np]])
    known_values = sampled_data[mask_np] 
    print(f"Number of known points: {len(known_values)}")
    
    if len(known_values) == 0:
        print("No known points found!")
        return torch.zeros_like(target_tensor)
    
    # Get all points for interpolation
    all_points = np.column_stack([y_coords.ravel(), x_coords.ravel()])
    
    # Perform linear interpolation using griddata
    print("Performing griddata interpolation...")
    interpolated = griddata(known_points, known_values, all_points, method='linear', fill_value=-138)
    
    # Handle NaN values by using nearest neighbor interpolation
    nan_mask = np.isnan(interpolated)
    if np.any(nan_mask):
        print(f"Filling {np.sum(nan_mask)} NaN values with nearest neighbor...")
        interpolated[nan_mask] = griddata(known_points, known_values, 
                                        all_points[nan_mask], method='nearest')
    
    # Reshape back to original shape
    recovered = interpolated.reshape(H, W)
    
    # Convert back to torch tensor
    recovered_tensor = torch.tensor(recovered, dtype=target_tensor.dtype, device=target_tensor.device)
    
    print("Linear interpolation completed!")
    return recovered_tensor

def evaluate_interpolation(recovered_data, target_tensor, total_mask):
    """
    Evaluate interpolation quality using MSE and MAE.
    Only evaluates on non-sampled regions.
    """
    # Only evaluate on non-sampled regions
    eval_mask = torch.from_numpy(mask.squeeze()).bool()
    
    if torch.sum(eval_mask) == 0:
        print("Warning: No points to evaluate (all points were sampled)")
        return float('inf'), float('inf')
    
    a = 10 ** (recovered_data[eval_mask] / 10)
    b = 10 ** (target_tensor[eval_mask] / 10)
    # mse = (torch.sum((recovered_data[eval_mask] - target_tensor[eval_mask])**2) / torch.sum(target_tensor[eval_mask]**2)).item()
    mse = (torch.sum((a - b)**2) / torch.sum(b**2)).item()
    print(f"mse is {mse}")
    # mae = torch.mean(torch.abs(recovered_data[eval_mask] - target_tensor[eval_mask])).item()
    
    return mse

# Apply linear interpolation to your data
print("\n" + "="*50)
print("APPLYING LINEAR INTERPOLATION")
print("="*50)

# Get sampled data
sampled_data = total_mask * target_tensor
print(f"Sampled data has {torch.count_nonzero(sampled_data)} non-zero points")

# Perform linear interpolation
recovered_data = linear_interpolation(total_mask, target_tensor)
print(f"shape of recovered data is {recovered_data.shape}")


torch.save(recovered_data, "0_linearINT_1percent_test.pt")

# Evaluate results
mse= evaluate_interpolation(recovered_data, target_tensor, total_mask)
ssim = d_ssim_loss(torch.tensor(mask, device = device) * (recovered_data.unsqueeze(-1) + 147) / 100, torch.tensor(mask, device = device) * (target_tensor.unsqueeze(-1) + 147) / 100)
#ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)(torch.tensor(mask, device = device).permute(2, 0, 1).unsqueeze(0) * (recovered_data.unsqueeze(-1).permute(2, 0, 1).unsqueeze(0) + 147) / 100, torch.tensor(mask, device = device).permute(2, 0, 1).unsqueeze(0) * (target_tensor.unsqueeze(-1).permute(2, 0, 1).unsqueeze(0) + 147) / 100)
print(f"\nInterpolation Results:")
print(f"MSE: {mse:.6f}")
# print(f"MAE: {mae:.6f}")
print(f"Original data range: [{target_tensor.min():.4f}, {target_tensor.max():.4f}]")
print(f"Recovered data range: [{recovered_data.min():.4f}, {recovered_data.max():.4f}]")

# Save results as images
try:
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # Original data
    # im1 = axes[0, 0].imshow(target_tensor.cpu().numpy(), cmap='viridis')
    im1 = axes[0,0].contourf((mask).astype(np.uint8).squeeze() * target_tensor.cpu().numpy(), cmap='jet', levels=1000, vmin=-139, vmax=-46)
    axes[0, 0].set_title('Original Data')
    axes[0, 0].axis('off')
    
    # Sampled data
    sampled = (total_mask * target_tensor).cpu().numpy()
    # im2 = axes[0, 1].imshow(sampled, cmap='viridis')
    im2 = axes[0,1].contourf(sampled, cmap='jet', levels=1000, vmin=-139, vmax=-46)
    axes[0, 1].set_title('Sampled Data')
    axes[0, 1].axis('off')
    
    # Recovered data
    # im3 = axes[1, 0].imshow((mask).astype(np.uint8).squeeze() * recovered_data.cpu().numpy(), cmap='viridis')
    im3 = axes[1,0].contourf((mask).astype(np.uint8).squeeze() * recovered_data.cpu().numpy() + 1e-20, cmap='jet', levels=1000, vmin=-139, vmax=-46)
    axes[1, 0].set_title(f'Linear Interpolation\n(MSE: {mse:.4f}, SSIM: {ssim:.4f})')
    axes[1, 0].axis('off')

    # # Noisy data
    # im1 = axes[1,1].contourf((mask).astype(np.uint8).squeeze() * target_tensor.cpu().numpy(), cmap='jet', levels=1000)
    # axes[1, 1].set_title('Noisy Data')
    # axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig('1_2_linear_interpolation_ori_results_1per_test.png', bbox_inches='tight')
    print("Results saved as 'linear_interpolation_results.png'")
    plt.close()
    
except Exception as e:
    print(f"Could not create visualization: {str(e)}")
    print("Interpolation completed successfully anyway!")

print("Linear interpolation process finished!")
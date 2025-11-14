from operator import xor
import re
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

device = "cuda" if torch.cuda.is_available() else "cpu"
rss_data = np.load("image_gain_new_test.npy")
mask = np.load("building_mask_test.npy").astype(bool)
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
num_samples = 2431

valid_indices = np.argwhere(mask.squeeze())  # Get indices of non-zero elements
np.random.shuffle(valid_indices)
coords = valid_indices[:num_samples] #(N, 2) where N = num_samples
# coords = np.load("admm_coords.npy")
coords = np.load("sampling_1percent_test.npy")
print(f"Number of samples is {len(coords)} and coords shape is {coords.shape}")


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


print(f"total mask shape is {total_mask.shape}")
print(f"target tensor shape is {target_tensor.shape}")

# ... existing code ...
from scipy.interpolate import Rbf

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

def rbf_interpolation(total_mask, target_tensor, function='multiquadric', smooth=0, epsilon=None):
    """
    RBF (Radial Basis Function) interpolation using scipy.
    
    Args:
        total_mask: torch.Tensor of shape [256, 256], binary mask indicating sampled locations
        target_tensor: torch.Tensor of shape [256, 256], ground truth data
        function: str, RBF function type ('multiquadric', 'inverse', 'gaussian', 'linear', 'cubic', 'quintic', 'thin_plate')
        smooth: float, smoothing parameter (0 for exact interpolation)
        epsilon: float, shape parameter for some RBF functions (None for auto)
    
    Returns:
        recovered_data: torch.Tensor of shape [256, 256], RBF interpolated data
    """
    print(f"Starting RBF interpolation with function: {function}")
    
    # Convert to numpy for scipy operations
    mask_np = total_mask.cpu().numpy().astype(bool)
    data_np = target_tensor.cpu().numpy()
    sampled_data = mask_np * data_np
    
    H, W = mask_np.shape
    
    # Create coordinate grids
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # Get known points (where mask is True)
    known_y = y_coords[mask_np]
    known_x = x_coords[mask_np]
    known_values = sampled_data[mask_np]
    
    print(f"Number of known points: {len(known_values)}")
    
    if len(known_values) == 0:
        print("No known points found!")
        return torch.zeros_like(target_tensor)
    
    if len(known_values) < 3:
        print("Too few points for RBF interpolation, need at least 3 points")
        return torch.zeros_like(target_tensor)
    
    try:
        # Create RBF interpolator
        if epsilon is not None:
            rbf = Rbf(known_x, known_y, known_values, function=function, smooth=smooth, epsilon=epsilon)
        else:
            rbf = Rbf(known_x, known_y, known_values, function=function, smooth=smooth)
        
        print("RBF interpolator created, performing interpolation...")
        
        # Interpolate all points
        all_x = x_coords.ravel()
        all_y = y_coords.ravel()
        interpolated = rbf(all_x, all_y)
        
        # Reshape back to original shape
        recovered = interpolated.reshape(H, W)
        
        # Convert back to torch tensor
        recovered_tensor = torch.tensor(recovered, dtype=target_tensor.dtype, device=target_tensor.device)
        
        print("RBF interpolation completed!")
        return recovered_tensor
        
    except Exception as e:
        print(f"RBF interpolation failed: {str(e)}")
        return torch.zeros_like(target_tensor)

def custom_rbf_interpolation(total_mask, target_tensor, rbf_type='gaussian', sigma=1.0):
    """
    Custom RBF interpolation implementation with manual control.
    
    Args:
        total_mask: torch.Tensor of shape [256, 256], binary mask
        target_tensor: torch.Tensor of shape [256, 256], ground truth data
        rbf_type: str, type of RBF ('gaussian', 'multiquadric', 'inverse_multiquadric')
        sigma: float, shape parameter for RBF
    
    Returns:
        recovered_data: torch.Tensor, interpolated data
    """
    print(f"Starting custom RBF interpolation with {rbf_type}, sigma={sigma}")
    
    device = total_mask.device
    mask_np = total_mask.cpu().numpy().astype(bool)
    data_np = target_tensor.cpu().numpy()
    sampled_data = mask_np * data_np
    
    H, W = mask_np.shape
    y_coords, x_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
    
    # Get known points
    known_points = np.column_stack([y_coords[mask_np], x_coords[mask_np]])
    known_values = sampled_data[mask_np]
    
    if len(known_values) == 0:
        return torch.zeros_like(target_tensor)
    
    # Convert to torch for GPU acceleration if available
    known_points_torch = torch.tensor(known_points, dtype=torch.float32, device=device)
    known_values_torch = torch.tensor(known_values, dtype=torch.float32, device=device)
    
    # Create all grid points
    all_y, all_x = torch.meshgrid(torch.arange(H, device=device), 
                                  torch.arange(W, device=device), 
                                  indexing='ij')
    all_points = torch.stack([all_y.flatten(), all_x.flatten()], dim=1).float()
    
    # RBF interpolation using batched operations
    print("Computing RBF weights...")
    
    # Compute distances from all points to known points
    # all_points: [H*W, 2], known_points: [N, 2]
    distances = torch.cdist(all_points, known_points_torch)  # [H*W, N]
    
    # Apply RBF function
    if rbf_type == 'gaussian':
        weights = torch.exp(-(distances / sigma) ** 2)
    elif rbf_type == 'multiquadric':
        weights = torch.sqrt(1 + (distances / sigma) ** 2)
    elif rbf_type == 'inverse_multiquadric':
        weights = 1.0 / torch.sqrt(1 + (distances / sigma) ** 2)
    else:
        raise ValueError(f"Unknown RBF type: {rbf_type}")
    
    # Normalize weights
    weights = weights / torch.sum(weights, dim=1, keepdim=True)
    
    # Interpolate values
    interpolated = torch.sum(weights * known_values_torch.unsqueeze(0), dim=1)
    
    # Reshape back to image
    recovered = interpolated.reshape(H, W)
    
    print("Custom RBF interpolation completed!")
    return recovered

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
    
    a = 10 ** (recovered_data[eval_mask] / 10)
    b = 10 ** (target_tensor[eval_mask] / 10)
    # real_loss = (torch.sum((recovered_data[eval_mask] - target_tensor[eval_mask])**2) / torch.sum(target_tensor[eval_mask]**2)).item()
    real_loss = (torch.sum((a - b)**2) / torch.sum(b**2)).item()
    #real_loss = torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * recovered_data - torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2)
    print(f"real_loss is {real_loss}")
    ssim_loss = d_ssim_loss(torch.tensor(mask, device = device) * (recovered_data.unsqueeze(-1) + 147) / 100, torch.tensor(mask, device = device) * (target_tensor.unsqueeze(-1) + 147) / 100)


    mae = torch.mean(torch.abs(recovered_data[eval_mask] - target_tensor[eval_mask])).item()
    
    return real_loss, ssim_loss, mae

def compare_rbf_methods(total_mask, target_tensor):
    """
    Compare different RBF interpolation methods.
    """
    print("\n" + "="*60)
    print("COMPARING DIFFERENT RBF METHODS")
    print("="*60)
    
    # Define RBF methods to test
    rbf_methods = [
        ('multiquadric', None, None),
        ('inverse', None, None), 
        ('gaussian', None, None),
        ('linear', None, None),
        ('cubic', None, None),
        ('thin_plate', None, None)
    ]
    
    custom_methods = [
        ('gaussian', 2.0),
        ('gaussian', 5.0),
        ('multiquadric', 2.0),
        ('inverse_multiquadric', 2.0)
    ]
    
    results = {}
    
    # Test scipy RBF methods
    for function, smooth, epsilon in rbf_methods:
        try:
            print(f"\nTesting scipy RBF: {function}")
            recovered = rbf_interpolation(total_mask, target_tensor, function, 
                                        smooth or 0, epsilon)
            if function == 'thin_plate':
                torch.save(recovered, f"0_tps_1percent_test.pt")
            mse, ssim, mae = evaluate_interpolation(recovered, target_tensor, total_mask)
            print(f"mse is {mse}, ssim is {ssim}")
            results[f"scipy_{function}"] = {
                'recovered': recovered,
                'mse': mse,
                'ssim': ssim,
            }
            print(f"NMSE: {mse:.6f}, SSIM: {ssim:.6f}")
        except Exception as e:
            print(f"Failed: {str(e)}")
    
    # Test custom RBF methods
    for rbf_type, sigma in custom_methods:
        try:
            print(f"\nTesting custom RBF: {rbf_type} (sigma={sigma})")
            recovered = custom_rbf_interpolation(total_mask, target_tensor, rbf_type, sigma)
            mse, ssim, mae = evaluate_interpolation(recovered, target_tensor, total_mask)
            results[f"custom_{rbf_type}_s{sigma}"] = {
                'recovered': recovered,
                'mse': mse,
                'ssim': ssim,
            }
            print(f"NMSE: {mse:.6f}, SSIM: {ssim:.6f}")
        except Exception as e:
            print(f"Failed: {str(e)}")
    
    # Find best method
    if results:
        best_method = min(results.keys(), key=lambda k: results[k]['mse'])
        print(f"\nBest RBF method: {best_method}")
        print(f"Best NMSE: {results[best_method]['mse']:.6f}, Best SSIM: {results[best_method]['ssim']:.6f}") 
        return results[best_method]['recovered'], results
    else:
        print("No RBF methods succeeded")
        return None, {}

# Apply RBF interpolation to your data
print("\n" + "="*50)
print("APPLYING RBF INTERPOLATION")
print("="*50)

# Get sampled data
sampled_data = total_mask * target_tensor
print(f"Sampled data has {torch.count_nonzero(sampled_data)} non-zero points")

# Compare different RBF methods
best_recovered, all_results = compare_rbf_methods(total_mask, target_tensor)

if best_recovered is not None:
    print(f"\nFinal Results:")
    print(f"Original data range: [{target_tensor.min():.4f}, {target_tensor.max():.4f}]")
    print(f"Recovered data range: [{best_recovered.min():.4f}, {best_recovered.max():.4f}]")
    
    # Create comprehensive visualization
    try:
        n_methods = min(6, len(all_results))
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        
        # Original data
        im1 = axes[0, 0].contourf(target_tensor.cpu().numpy(), cmap='jet', levels=1000)
        axes[0, 0].set_title('Original Data')
        axes[0, 0].axis('off')
        
        # Sampled data
        sampled = (total_mask * target_tensor).cpu().numpy()
        im2 = axes[0, 1].contourf(sampled, cmap='jet', levels=1000)
        axes[0, 1].set_title('Sampled Data')
        axes[0, 1].axis('off')
        
        # Sampling mask
        axes[0, 2].contourf(total_mask.cpu().numpy(), cmap='jet', levels=1000)
        axes[0, 2].set_title('Sampling Mask')
        axes[0, 2].axis('off')
        
        # Show top RBF results
        method_names = sorted(all_results.keys(), key=lambda k: all_results[k]['mse'])[:6]
        for i, method in enumerate(method_names):
            row = 1 + i // 3
            col = i % 3
            if row < 3:
                recovered = all_results[method]['recovered'].cpu().numpy()
                axes[row, col].contourf((mask).astype(np.uint8).squeeze() * recovered, cmap='jet', levels=1000)
                axes[row, col].set_title(f'{method}\nNMSE: {all_results[method]["mse"]:.4f}, SSIM: {all_results[method]["ssim"]:.4f}')
                axes[row, col].axis('off')
        
        # Hide unused subplots
        for i in range(len(method_names), 6):
            row = 1 + i // 3
            col = i % 3
            if row < 3:
                axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig('1_3_rbf_interpolation_comparison_1per_test.png', dpi=150, bbox_inches='tight')
        print("RBF comparison saved as 'rbf_interpolation_comparison.png'")
        plt.close()
        
        # Save best result separately
        plt.figure(figsize=(12, 8))
        
        plt.subplot(2, 2, 1)
        plt.contourf((mask).astype(np.uint8).squeeze() * target_tensor.cpu().numpy(), cmap='jet', levels=1000)
        plt.title('Original Data')
        plt.axis('off')
        plt.colorbar(fraction=0.046)
        
        plt.subplot(2, 2, 2)
        plt.contourf(sampled, cmap='jet', levels=1000)
        plt.title('Sampled Data')
        plt.axis('off')
        plt.colorbar(fraction=0.046)
        
        plt.subplot(2, 2, 3)
        plt.contourf((mask).astype(np.uint8).squeeze() * best_recovered.cpu().numpy(), cmap='jet', levels = 1000)
        best_method_name = min(all_results.keys(), key=lambda k: all_results[k]['mse'])
        plt.title(f'Best RBF Result: {best_method_name}')
        plt.axis('off')
        plt.colorbar(fraction=0.046)
        
        # plt.subplot(2, 2, 4)
        # diff = np.abs(best_recovered.cpu().numpy() - target_tensor.cpu().numpy())
        # plt.imshow(diff, cmap='hot')
        # plt.title('Absolute Difference')
        # plt.axis('off')
        # plt.colorbar(fraction=0.046)
        
        plt.tight_layout()
        plt.savefig('1_3_best_rbf_result_1per_test.png', dpi=150, bbox_inches='tight')
        print("Best RBF result saved as 'best_rbf_result.png'")
        plt.close()
        
    except Exception as e:
        print(f"Could not create visualization: {str(e)}")
        print("RBF interpolation completed successfully anyway!")

else:
    print("RBF interpolation failed!")

print("RBF interpolation process finished!")
import numpy as np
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
import wandb
from wandb import Image as WandbImage
import bm3d
import math

#data loading
rss_data = np.load("image_gain_new.npy")
mask = np.load("building_mask.npy").astype(bool)
mask = ~mask
rss_data = mask * rss_data


mask = np.expand_dims(mask, axis=-1)  # Expand dimensions to make it 3D
rss_data = np.expand_dims(rss_data, axis=-1)  # Expand dimensions to make it 3D


def generate_2D_gaussian_splatting(kernel_size, scale, rotation, coords, colours, image_size=(256, 256, 3), device="cpu"):
    batch_size = colours.shape[0]

    # Ensure scale and rotation have the correct shape
    scale = scale.view(batch_size, 2)
    rotation = rotation.view(batch_size)

    # Compute the components of the covariance matrix
    cos_rot = torch.cos(rotation)
    sin_rot = torch.sin(rotation)

    R = torch.stack([
        torch.stack([cos_rot, -sin_rot], dim=-1),
        torch.stack([sin_rot, cos_rot], dim=-1)
    ], dim=-2)
    S = torch.diag_embed(scale)

    # Compute covariance matrix: RSS^TR^T
    # covariance = R @ S @ S.transpose(-1, -2) @ R.transpose(-1, -2)
    # since in 2D , SS^T = SS and since transpose potentially could cause memory access issue
    covariance = R @ S @ S @ R.transpose(-1, -2)

    # Compute inverse covariance
    inv_covariance = torch.inverse(covariance)

    # Create the kernel
    x = torch.linspace(-5, 5, kernel_size, device=device) #5
    y = torch.linspace(-5, 5, kernel_size, device=device) #5
    xx, yy = torch.meshgrid(x, y, indexing='ij')
    xy = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(batch_size, -1, -1, -1)
    z = torch.einsum('bxyi,bij,bxyj->bxy', xy, -0.5 * inv_covariance, xy)
    kernel = torch.exp(z) / (2 * torch.tensor(np.pi, device=device) * torch.sqrt(torch.det(covariance))).view(batch_size, 1, 1)

    # Normalize the kernel
    kernel_max = kernel.amax(dim=(-2, -1), keepdim=True)

    kernel_normalized = kernel / (kernel_max + 1e-20)

    # Reshape the kernel for RGB channels
    channel = 1

    kernel_rgb = kernel_normalized.unsqueeze(1).expand(-1, channel, -1, -1)

    # Add padding to match image size
    pad_h = image_size[0] - kernel_size
    pad_w = image_size[1] - kernel_size

    if pad_h < 0 or pad_w < 0:
        raise ValueError("Kernel size should be smaller or equal to the image size.")

    padding = (pad_w // 2, pad_w // 2 + pad_w % 2, pad_h // 2, pad_h // 2 + pad_h % 2)
    kernel_rgb_padded = F.pad(kernel_rgb, padding, "constant", 0)

    # Translate the kernel
    b, c, h, w = kernel_rgb_padded.shape
    theta = torch.zeros(b, 2, 3, dtype=torch.float32, device=device)
    theta[:, 0, 0] = 1.0
    theta[:, 1, 1] = 1.0
    theta[:, :, 2] = coords

    grid = F.affine_grid(theta, size=(b, c, h, w), align_corners=True)
    kernel_rgb_padded_translated = F.grid_sample(kernel_rgb_padded, grid, align_corners=True)

    rgb_values_reshaped = colours.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    final_image_layers = rgb_values_reshaped * kernel_rgb_padded_translated
    final_image = final_image_layers.sum(dim=0)
    # final_image = torch.clamp(final_image, 0, 1)
    final_image = final_image.permute(1, 2, 0)

    return final_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    return torch.clamp((1 - SSIM) / 2, 0, 1), SSIM

def d_ssim_loss(img1, img2, window_size=11, size_average=True):
    return ssim(img1, img2, window_size, size_average)[0].mean()

def SSIM_metric(img1, img2, window_size=11, size_average=True):
    return ssim(img1, img2, window_size, size_average)[1].mean()

def combined_loss(pred, target, lambda_param=0.5):
    l2loss = nn.L1Loss() #nn.MSELoss()
    return (1 - lambda_param) * l2loss(pred, target) + lambda_param * d_ssim_loss(pred, target)

# Read the config.yml file
with open('config.yml', 'r') as config_file:
    config = yaml.safe_load(config_file)


# Extract values from the loaded config
KERNEL_SIZE = config["KERNEL_SIZE"]
image_size = tuple(config["image_size"])
primary_samples = config["primary_samples"]
backup_samples = config["backup_samples"]
num_epochs = config["num_epochs"]
densification_interval = config["densification_interval"]
learning_rate = config["learning_rate"]
display_interval = config["display_interval"]
grad_threshold = config["gradient_threshold"]
gauss_threshold = config["gaussian_threshold"]
display_loss = config["display_loss"]

num_gs = 2595

PADDING = KERNEL_SIZE // 2


starting_size = 2000 #primary_samples
left_over_size = 595 #backup_samples
persistent_mask = torch.cat([torch.ones(starting_size, dtype=bool),torch.zeros(left_over_size, dtype=bool)], dim=0)
current_marker = starting_size


W = torch.load("test_W.pt", weights_only=True)

#get a good initialization for Gaussian splatting
output = W[persistent_mask]
batch_size = output.shape[0]
scale = torch.sigmoid(output[:, 0:2])
rotation = np.pi / 2 * torch.tanh(output[:, 2])
#alpha = torch.sigmoid(output[:, 3])
colours = output[:, 4] #torch.sigmoid(output[:, 4])
pixel_coords = torch.tanh(output[:, 5:7])
colours_with_alpha  = colours.view(batch_size, 1) #* alpha.view(batch_size, 1) #shape is (N,1)
dropout_rate = 0.0
dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
g_tensor_batch = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
g_tensor_batch = g_tensor_batch.squeeze()
g_tensor_batch = g_tensor_batch.cpu().numpy()

print(f"g_tensor_batch shape is {g_tensor_batch.shape}")
# plt.contourf(mask.squeeze() * g_tensor_batch.squeeze(), cmap='jet', levels=1000)
# plt.savefig("test_1.png")
# plt.close()

fig, ax = plt.subplots(1, 3, figsize=(15, 5))  # Adjust subplot to 1x3
# generated_array = g_tensor_batch.cpu().numpy()
ax[0].contourf(mask.squeeze()[::2, ::2] * g_tensor_batch.squeeze()[::2, ::2], cmap='jet', levels=1000) #add mask back later
ax[0].set_title('low resolution')
ax[0].axis('off')

ax[1].contourf(mask.squeeze() * g_tensor_batch.squeeze(), cmap='jet', levels=1000)
ax[1].set_title('high resolution')
ax[1].axis('off')

ax[2].contourf(mask.squeeze() * rss_data.squeeze(), cmap='jet', levels=1000)
ax[2].set_title('Ground Truth')
ax[2].axis('off')

plt.tight_layout()
plt.savefig("test_1.png")
plt.close()
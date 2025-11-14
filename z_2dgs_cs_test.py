import numpy as np
import matplotlib
matplotlib.use("Agg") 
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
from torchmetrics.image import TotalVariation



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

delta = 30
half_delta = delta / 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_distance_matrices_vectorized(shape, location_pairs):
    """
    Fully vectorized version for maximum efficiency
    shape: (N, N) [Tuple]
    location_pairs shape: (K, 2, 2) [Ndarray]

    Return: distance_matrices shape: (K, N, N, 2) [Tensor]
    """
    height, width = shape 
    K = location_pairs.shape[0] #(K, 2, 2)
    
    # Create coordinate grids
    i_indices = torch.arange(height).unsqueeze(1).expand(height, width)
    j_indices = torch.arange(width).unsqueeze(0).expand(height, width)
    
    # Reshape for broadcasting: (height, width, 1, 1)
    i_coords = i_indices.unsqueeze(-1).unsqueeze(-1)
    j_coords = j_indices.unsqueeze(-1).unsqueeze(-1)
    
    # Convert location pairs to tensor and reshape: (1, 1, K, 2, 2)
    locs = torch.tensor(location_pairs, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

    
    # Calculate distances for all pairs at once
    # locs[:, :, :, 0, :] is (1, 1, K, 2) - first location of each pair
    # locs[:, :, :, 1, :] is (1, 1, K, 2) - second location of each pair
    
    dist_to_loc1 = torch.sqrt((i_coords - locs[:, :, :, 0, 0].unsqueeze(-1))**2 + (j_coords - locs[:, :, :, 0, 1].unsqueeze(-1))**2)
    dist_to_loc2 = torch.sqrt((i_coords - locs[:, :, :, 1, 0].unsqueeze(-1))**2 + (j_coords - locs[:, :, :, 1, 1].unsqueeze(-1))**2)

    # Stack distances: (height, width, K, 2)
    distance_matrices = torch.stack([dist_to_loc1, dist_to_loc2], dim=-1).squeeze()

    # Transpose to (K, height, width, 2)
    distance_matrices = distance_matrices.permute(2, 0, 1, 3)
    
    return distance_matrices

def generate_w_matrix_vectorized(location_pairs, distance_matrices, half_delta):
    """
    Generate w matrix vectorized
    location_pairs shape: (K, 2, 2) [Ndarray]
    distance_matrices shape: (K, N, N, 2) [Tensor]
    half_delta: float
    Return: w_matrix shape: (K, N, N) [Tensor]
    """
    K = location_pairs.shape[0]
    N = distance_matrices.shape[1]
    w_matrix = torch.ones(K, N, N)
    location_pairs_torch = torch.tensor(location_pairs, dtype=torch.float32)

    base = torch.linalg.norm(location_pairs_torch[:, 0] - location_pairs_torch[:, 1], dim=-1, keepdim=True).unsqueeze(-1)
    distance_sum = distance_matrices[:, :, :, 0] + distance_matrices[:, :, :, 1]
    w_matrix_mask = distance_sum < (base + half_delta)

    w_matrix = (1 / base) * w_matrix
    w_matrix[~w_matrix_mask] = 0

    return w_matrix

# def random_unique_pairs(rate, size=256, seed=None):
#     rng = np.random.default_rng(seed)
#     seen = set()
#     out = []
#     while len(out) < rate:
#         p = tuple(rng.integers(0, size, size=2).tolist())
#         q = tuple(rng.integers(0, size, size=2).tolist())
#         # treat pair as unordered; use sorted to avoid (p,q) vs (q,p) duplicates
#         pair_key = tuple(sorted((p, q)))
#         if pair_key not in seen:
#             seen.add(pair_key)
#             out.append([list(p), list(q)])
#     return np.array(out, dtype=np.int64) 
def random_unique_pairs(rate, size=256, seed=None):
    rng = np.random.default_rng(seed)

    free_coords = np.argwhere(mask.squeeze() == 1)
    seen = set()
    out = []
    while len(out) < rate:
        idx_p, idx_q = rng.choice(len(free_coords), size=2, replace=False)
        p = tuple(free_coords[idx_p].tolist())
        q = tuple(free_coords[idx_q].tolist())
        # treat pair as unordered; use sorted to avoid (p,q) vs (q,p) duplicates
        pair_key = tuple(sorted((p, q)))
        if pair_key not in seen:
            seen.add(pair_key)
            out.append([list(p), list(q)])
    return np.array(out, dtype=np.int64) 

#data loading
rss_data = np.load("image_gain_new_test.npy")
#normalize to 0-1
rss_data = (rss_data + 147) / 100
mask = np.load("building_mask_test.npy").astype(bool)
mask = ~mask
rss_data = mask * rss_data

mask = np.expand_dims(mask, axis=-1)  # Expand dimensions to make it 3D
rss_data = np.expand_dims(rss_data, axis=-1)  # Expand dimensions to make it 3D
print(f"free space has totally {np.sum(mask)} points")
print(f"obstacle space has totally {np.sum(~mask)} points")
# y = torch.tensor(mask, device = device) * torch.tensor(rss_data, device = device) #(256,256)
# y = torch.tensor(mask, device = device) * 10 **(torch.tensor(rss_data, device = device)/10) #(256,256)

#generate 15% compressed sensing matrix
len_vec = rss_data.shape[0]
shape = (len_vec, len_vec)
rate4 = 9830
pairs4 = random_unique_pairs(rate=rate4, size=len_vec, seed=42)
W4 = generate_distance_matrices_vectorized(shape, pairs4)
W4 = generate_w_matrix_vectorized(pairs4, W4, half_delta)

A_torch = W4.reshape(rate4, -1).to(device)

# s = torch.matmul(A_torch, y.reshape(-1, 1)) #(9830, 1)

# approx_image = torch.load("0_admm_5percent.pt", weights_only=True) #in (0,1)
# approx_image = approx_image.unsqueeze(-1)
# approx_image = approx_image.float() #(256,256,1)
# app_2d = approx_image
# app_2d_np = app_2d.detach().cpu().numpy()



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
    final_image = torch.clamp(final_image, 0, 1)
    final_image = final_image.permute(1, 2, 0)

    return final_image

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
    l2loss = nn.MSELoss() #nn.L1Loss()
    return (1 - lambda_param) * l2loss(pred, target) #+ lambda_param * d_ssim_loss(pred, target)

# Read the config.yml file
with open('config.yml', 'r') as config_file:
    config = yaml.safe_load(config_file)


# Initialize Weights & Biases
wandb.init(project="gaussian_splatting", entity="xiao-fu-lab", name='2dgs_init_with_admm', config=config)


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

def give_required_data(input_coords, image_size):
    # normalising pixel coordinates [-1,1]
    coords = torch.tensor(input_coords / [image_size[0],image_size[1]], device=device).float()
    center_coords_normalized = torch.tensor([0.5, 0.5], device=device).float()
    coords = (center_coords_normalized - coords) * 2.0

    # Fetching the colour of the pixels in each coordinates
    colour_values = np.random.rand(input_coords.shape[0], 1)/10 + 1e-10#[app_2d_np[coord[0], coord[1]] for coord in input_coords]
    #colour_values = [rss_data[coord[0], coord[1]] for coord in input_coords]
    colour_values_np = colour_values
    colour_values_tensor =  torch.tensor(colour_values_np, device=device).float() #of shape (N, c), where c is channel = 1

    return colour_values_tensor, coords

num_gs = 2500 + 431
num_samples = 2431

PADDING = KERNEL_SIZE // 2
original_array = rss_data
original_array = np.array(original_array) #(64, 64, 1)
nonzero_ori = original_array[mask]
width, height, _ = original_array.shape

image_array = original_array
target_tensor = torch.tensor(image_array, dtype=torch.float32, device=device)


#sample
valid_indices = np.argwhere(mask.squeeze())  # Get indices of non-zero elements
np.random.shuffle(valid_indices)
coords_gs = valid_indices[:num_gs]

colour_values, pixel_coords = give_required_data(coords_gs, image_size)
colour_values = torch.logit(colour_values)
pixel_coords = torch.atanh(pixel_coords)

scale_values = torch.logit(torch.rand(num_gs, 2, device=device))
rotation_values = torch.atanh(2 * torch.rand(num_gs, 1, device=device) - 1)
alpha_values = torch.logit(torch.rand(num_gs, 1, device=device))
W_values = torch.cat([scale_values, rotation_values, alpha_values, colour_values, pixel_coords], dim=1)


starting_size = 2500 #primary_samples
left_over_size = 431 #backup_samples
persistent_mask = torch.cat([torch.ones(starting_size, dtype=bool),torch.zeros(left_over_size, dtype=bool)], dim=0)
current_marker = starting_size

W = nn.Parameter(W_values)
optimizer = Adam([W], lr=learning_rate)
scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=1e-8, total_iters=num_epochs) #1e-8
loss_history = []

tv = TotalVariation().to(device)
mse = nn.MSELoss().to(device)


#get a good initialization for Gaussian splatting
num_epochs = 4001
for epoch in range(num_epochs):
    gc.collect()
    torch.cuda.empty_cache()
    output = W[persistent_mask]
    batch_size = output.shape[0]
    scale = torch.sigmoid(output[:, 0:2])
    rotation = np.pi / 2 * torch.tanh(output[:, 2])
    alpha = torch.sigmoid(output[:, 3])
    colours = torch.sigmoid(output[:, 4])
    pixel_coords = torch.tanh(output[:, 5:7])
    colours_with_alpha  = colours.view(batch_size, 1) * alpha.view(batch_size, 1) #shape is (N,1)
    dropout_rate = 0.0 #* (0.9 ** (epoch /200)) #0.1 * (1.1 ** (epoch /200))
    dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
    g_tensor_batch = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
    g_tensor_batch_2 = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords,colours_with_alpha.squeeze(), image_size, device=device)

    y = torch.tensor(mask, device = device) * target_tensor
    x = torch.tensor(mask, device = device) * g_tensor_batch
    #0.00001 
    tv_loss = 1 * 0.000007 * tv((g_tensor_batch_2).permute(2, 0, 1).unsqueeze(0)) #0.00003 good for 5% #0.00005 good for 10% #0.00001 good for 7.5% #0.000007 for 15%
    erank = scale ** 2 / torch.sum(scale ** 2, dim = 1, keepdim = True)
    erank = -erank[:,0] * torch.log(erank[:,0] + 1e-20) - erank[:,1] * torch.log(erank[:,1] + 1e-20)
    erank = torch.exp(erank)
    a1 = -torch.log(erank - 1 + 1e-5)
    a2 = torch.relu(a1)
    min_vals = torch.amin(scale, dim = 1)
    erank_loss = 1 * 0.00001 * torch.sum(a2 + min_vals) #0.00001 for 5% #0.00001 for 10%
    # if epoch >  850:
    #     erank_loss = 0 * 0.00001 * torch.sum(a2 + min_vals)

    # mse_loss = mse(x, y)
    mse_loss = mse(torch.matmul(A_torch, y.reshape(-1, 1)), torch.matmul(A_torch, x.reshape(-1, 1)))
    
    loss = mse_loss + 0 * erank_loss + 0 * tv_loss 
    if epoch > 251:
        loss = mse_loss + 0 * erank_loss + tv_loss

    #l2 loss for two tensors of shape [6554, 1]
    #loss = torch.linalg.norm(torch.matmul(A_torch, y.view(-1, 1)) - torch.matmul(A_torch, x.view(-1, 1)), 'fro')**2 + tv_loss

    #loss = combined_loss(torch.matmul(A_torch, y.reshape(-1, 1)), torch.matmul(A_torch, x.reshape(-1, 1)), lambda_param = 0.0)
    
    
    #loss = combined_loss(torch.tensor(mask, device = device) * target_tensor, torch.tensor(mask, device = device) * g_tensor_batch, lambda_param = 0.0)
    optimizer.zero_grad()
    loss.backward()
    # Apply zeroing out of gradients at every epoch
    if persistent_mask is not None:
        W.grad.data[~persistent_mask] = 0.0
    optimizer.step()
    scheduler.step()
    with torch.no_grad():
        loss_history.append(loss.item())
        output = W[persistent_mask].detach()
        batch_size = output.shape[0]
        scale = torch.sigmoid(output[:, 0:2])
        rotation = np.pi / 2 * torch.tanh(output[:, 2])
        alpha = torch.sigmoid(output[:, 3])
        colours = torch.sigmoid(output[:, 4])
        pixel_coords = torch.tanh(output[:, 5:7])
        colours_with_alpha  = colours.view(batch_size, 1) * alpha.view(batch_size, 1) #shape is (N,1)
        dropout_rate = 0
        dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
        g_tensor_batch_real = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
        # real_loss, ssim_loss = evaluate_interpolation(g_tensor_batch, target_tensor, total_mask)
        real_loss = torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * g_tensor_batch_real.detach() - 147) / 10) - torch.tensor(mask, device = device) * 10**((100 * target_tensor - 147) / 10)).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * target_tensor - 147) / 10)).squeeze(), 'fro')**2)
        ssim_loss = SSIM_metric(torch.tensor(mask, device = device) * g_tensor_batch_real.detach() , torch.tensor(mask, device = device) * target_tensor)
        wandb.log({"loss": loss.item(),
                "RMSE": real_loss.item(),
                "ssim_loss": ssim_loss.item(),
                "erank_loss": erank_loss.item(),
                "mse_loss": mse_loss.item(),
                "tv_loss": tv_loss.item(),
                })
        if epoch % display_interval == 0:
            num_subplots = 3
            fig_size_width = 15
            fig, ax = plt.subplots(1, num_subplots, figsize=(fig_size_width, 5))  # Adjust subplot to 1x3
            # generated_array = g_tensor_batch.cpu().numpy()
            ax[0].contourf(mask.squeeze() * (100 * g_tensor_batch_real.detach().cpu().numpy()[:,:,0]- 147), cmap='jet', levels=1000, vmin = -147, vmax = -47) #add mask back later
            ax[0].set_title('2D Gaussian Splatting')
            ax[0].axis('off')

            ax[1].contourf(mask.squeeze() * (100 * target_tensor.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
            ax[1].set_title('Ground Truth')
            ax[1].axis('off')

            # ax[2].contourf(mask.squeeze() * (100 * app_2d.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
            # ax[2].set_title('Approx Image')
            # ax[2].axis('off')
            plt.tight_layout()
            # Create filename
            filename = f"z_init_epoch{epoch}.jpg"
            fig.savefig(filename, dpi = 300, bbox_inches='tight')
            torch.save(g_tensor_batch_real.detach(), f"z_2dgs_cs_init_{epoch}.pt")

            plt.clf()  # Clear the current figure
            plt.close()  # Close the current figure
            # torch.save(g_tensor_batch.detach(), f"0_2dgs_with_goodinit.pt")
            # print("point 2")
            # exit()

            print(f"Initialization: Epoch {epoch+1}/{num_epochs}, Loss: {loss.item()}, RMSE: {real_loss.item()} on {len(output)} points")

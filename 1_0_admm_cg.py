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

delta = 0.05
half_delta = delta / 2
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    # print(f"base max is {base.max()}, base min is {base.min()}")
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



rss_data = np.load("image_gain_new_test.npy")
#normalize to 0-1
rss_data = ((rss_data + 147) / 100)
rss_data = np.array(rss_data)

mask = np.load("building_mask_test.npy").astype(bool)
mask = ~mask
mask = np.array(mask)
mask_torch = torch.from_numpy(mask)
rss_data = mask * rss_data
y = torch.tensor(mask).float() * torch.tensor(rss_data).float() #(256,256)

#generate 10% compressed sensing matrix
len_vec = rss_data.shape[0]
shape = (len_vec, len_vec)
rate4 = 3276
pairs4 = random_unique_pairs(rate=rate4, size=len_vec, seed=42)
W4 = generate_distance_matrices_vectorized(shape, pairs4)
W4 = generate_w_matrix_vectorized(pairs4, W4, half_delta)
A_torch = W4.reshape(rate4, -1)

# ... existing code ...
#training loop
s = torch.matmul(A_torch, y.reshape(-1, 1)) #(9830, 1)

admm_loop = 1001
rho = 2e-3
lambda_param = 20 * rho
X = torch.randn_like(y)
X = X.float()


U = (0.0 * torch.randn_like(X)).float()
Z = X + U
best_loss = 100

def woodbury(A, rho):
    AAT = (1 / rho) * (A @ A.T)
    AAT.diagonal().add_(1.0)
    inv = torch.linalg.pinv(AAT)
    print(f"inv shape is {inv.shape}")
    B = A.T @ inv
    B = (1 / rho) * B
    T = - B @ A
    T.diagonal().add_(1.0)
    inv = (1 / rho) * T
    return inv

# wandb.init(project="gaussian_splatting", entity="xiao-fu-lab", name='pure_admm_pnp')
num_epochs = 1001
step_size = 2e-5


print(f"A_torch shape is {A_torch.shape}")
print(f"y shape is {y.shape}")
print(f"s shape is {s.shape}")
print(f"X shape is {X.shape}")
print(f"mask_torch shape is {mask_torch.shape}")

# exit()


for admm_iter in range(admm_loop):
    #Update X
    print(f" start update X")
    X = (woodbury(A_torch, rho) @ (A_torch.T @ s + rho * Z.view(-1, 1).float())).view(256,256)
    print(f" end update X")
    # #Then use deep denoiser
    with torch.no_grad():
        Z = mask_torch * X
        Z_np = Z.numpy()
        sigma_est = math.sqrt(0.45) / (1.1 ** (admm_iter/2))
        Z_np = bm3d.bm3d(Z_np, sigma_psd=sigma_est)
        Z = torch.from_numpy(Z_np).float()
    #Finally update dual variable
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].contourf(mask.squeeze() * (100 * X.numpy()[:,:] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
    ax[0].set_title('X')
    ax[0].axis('off')
    ax[1].contourf(mask.squeeze() * (100 * Z.numpy()[:,:] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
    ax[1].set_title('Z')
    ax[1].axis('off')
    plt.savefig(f"CS_admm_X_{admm_iter}.jpg")
    plt.close()
    with torch.no_grad():
        U = (U + X - Z).float()
    mse_X = torch.linalg.norm(torch.tensor(mask).float() * X - torch.tensor(mask).float() * y, 'fro')**2 / torch.linalg.norm(torch.tensor(mask).float() * y, 'fro')**2
    mse_Z = torch.linalg.norm(torch.tensor(mask).float() * Z - torch.tensor(mask).float() * y, 'fro')**2 / torch.linalg.norm(torch.tensor(mask).float() * y, 'fro')**2
    print(f"admm_iter = {admm_iter},dual distance = {torch.norm(X - Z).item()}, mse_X = {mse_X.item()}, mse_Z = {mse_Z.item()}")
    torch.save(X, f"CG_2d5per_admm_X_{admm_iter}.pt")
    torch.save(Z, f"CG_2d5per_admm_Z_{admm_iter}.pt")









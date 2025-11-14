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

def random_unique_pairs(rate, size=256, seed=None):
    rng = np.random.default_rng(seed)
    seen = set()
    out = []
    while len(out) < rate:
        p = tuple(rng.integers(0, size, size=2).tolist())
        q = tuple(rng.integers(0, size, size=2).tolist())
        # treat pair as unordered; use sorted to avoid (p,q) vs (q,p) duplicates
        pair_key = tuple(sorted((p, q)))
        if pair_key not in seen:
            seen.add(pair_key)
            out.append([list(p), list(q)])
    return np.array(out, dtype=np.int64) 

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
    print(f"img1 shape is {img1.shape}")
    print(f"img2 shape is {img2.shape}")
    print(img1)
    print(img2)
    print(ssim(img1, img2, window_size, size_average))
    return ssim(img1, img2, window_size, size_average).mean()

def evaluate_interpolation(recovered_data, target_tensor, mask):
    """
    Evaluate interpolation quality using MSE and MAE.
    Only evaluates on non-sampled regions.
    """
    # Only evaluate on non-sampled regions
    eval_mask = torch.from_numpy(mask.squeeze()).to(device).bool()
    
    if torch.sum(eval_mask) == 0:
        print("Warning: No points to evaluate (all points were sampled)")
        return float('inf'), float('inf')
    
    a = 10 ** ((100 * recovered_data[eval_mask] - 147) / 10)
    b = 10 ** ((100 * target_tensor[eval_mask] - 147) / 10)
    # real_loss = (torch.sum((recovered_data[eval_mask] - target_tensor[eval_mask])**2) / torch.sum(target_tensor[eval_mask]**2)).item()
    real_loss = (torch.sum((a - b)**2) / torch.sum(b**2))

    #real_loss = torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * recovered_data - torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2)
    #ssim_loss = d_ssim_loss(torch.tensor(mask, device = device).unsqueeze(-1) * recovered_data.unsqueeze(-1), torch.tensor(mask, device = device).unsqueeze(-1) * target_tensor.unsqueeze(-1))
    
    return real_loss#, ssim_loss

def soft_th(x, threshold):
    return torch.sign(x) * torch.max(torch.abs(x) - threshold, torch.zeros_like(x))

#data loading
rss_data = np.load("image_gain_new_test.npy")
#normalize to 0-1
rss_data = (rss_data + 147) / 100
mask = np.load("building_mask_test.npy").astype(bool)
mask = ~mask
rss_data = mask * rss_data
y = torch.tensor(mask, device = device) * torch.tensor(rss_data, device = device) #(256,256)
# y = torch.tensor(mask, device = device) * 10 **(torch.tensor(rss_data, device = device)/10) #(256,256)

#generate 15% compressed sensing matrix
# len_vec = rss_data.shape[0]
# shape = (len_vec, len_vec)
# rate4 = 9830
# pairs4 = random_unique_pairs(rate=rate4, size=len_vec, seed=42)
# W4 = generate_distance_matrices_vectorized(shape, pairs4)
# W4 = generate_w_matrix_vectorized(pairs4, W4, half_delta)

# A_torch = W4.reshape(rate4, -1).to(device)
len_vec = rss_data.shape[0] * rss_data.shape[1]
rate4 = 9830 #10% #5% is 3276
# A = (1/math.sqrt(rate)) * np.abs(np.random.randn(rate, len_vec)) 
A = (1/math.sqrt(rate4)) * np.random.randn(rate4, len_vec)

A_torch = torch.from_numpy(A).to(device).float()

s = torch.matmul(A_torch, y.reshape(-1, 1)) #(9830, 1)

#Initialize E, P, Q
rho = 20 #rank
mu = 50
lam = 0.1
E = torch.zeros(rss_data.shape[0], rss_data.shape[1]).to(device)
P = torch.randn(rss_data.shape[0], rho).to(device)
Q = torch.randn(rss_data.shape[1], rho).to(device)

#training loop
total_iter = 1000
# wandb.init(project="gaussian_splatting", entity="xiao-fu-lab", name='lowrank_sparse')
for iter in range(total_iter):
    #Step1: update E
    # s_hat = s - torch.matmul(A_torch, (P @ Q.T).reshape(-1, 1))
    k = s - torch.matmul(A_torch, (P @ Q.T).reshape(-1, 1)) - A_torch @ E.view(-1,1) + A_torch * E.view(-1,1).T
    z = torch.einsum('ij,ij->j', A_torch, k).unsqueeze(-1)
    norm_w = torch.linalg.norm(A_torch, dim = 0, keepdim = True).T
    e = soft_th(z, mu) / norm_w
    E = e.reshape(rss_data.shape[0], rss_data.shape[1])
    print(f"E max is {E.max()}, E min is {E.min()}")
    #Step2: update P
    KK = torch.einsum('tim,ma->tia', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]), Q) 
    KKK = torch.einsum('tia, tib -> iab', KK, KK)
    KKK.diagonal(dim1 = -2, dim2 = -1).add_(rho)
    KKK_inv = torch.linalg.inv(KKK)

    V = Q @ P.T
    trW_E = torch.einsum('jab, ab -> j', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]), E)
    S = A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]).sum(dim = 1)
    T1 = S @ V
    T2 = torch.einsum('jia,ai->ji', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]), V)
    ZZ = ((s.view(-1) - trW_E).unsqueeze(-1) - (T1 - T2)).T

    TT = torch.einsum('jik, ij -> ki', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]), ZZ)
    JJ = TT.T @ Q

    P = torch.einsum('bij,bi->bj', KKK_inv, JJ)
    #Step3: update Q
    KK = torch.einsum('tim,ma->tia', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]).transpose(1, 2), P) 
    KKK = torch.einsum('tia, tib -> iab', KK, KK)
    KKK.diagonal(dim1 = -2, dim2 = -1).add_(rho)
    KKK_inv = torch.linalg.inv(KKK)

    V = P @ Q.T
    # trW_E = torch.einsum('jab, ab -> j', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]), E)
    trW_E = torch.einsum('jab, ab -> j', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]).transpose(1, 2), E)
    S = A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]).transpose(1, 2).sum(dim = 1)
    T1 = S @ V
    T2 = torch.einsum('jia,ai->ji', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]).transpose(1, 2), V)
    ZZ = ((s.view(-1) - trW_E).unsqueeze(-1) - (T1 - T2)).T

    TT = torch.einsum('jik, ij -> ki', A_torch.reshape(rate4, rss_data.shape[0], rss_data.shape[1]).transpose(1, 2), ZZ)
    JJ = TT.T @ P

    Q = torch.einsum('bij,bi->bj', KKK_inv, JJ)

    #test the reconstruction
    X = P @ Q.T + E
    print(f"X max is {X.max()}, X min is {X.min()}")
    mse = evaluate_interpolation(X, y, mask)
    print(f"iter is {iter}, mse is {mse}")
    plt.contourf(mask.squeeze() * (100 * X.cpu().numpy()[:,:] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
    plt.savefig(f"z_lowranksparse_X_{iter}.jpg")
    plt.close()
   # wandb.log({"ssim": ssim})
    



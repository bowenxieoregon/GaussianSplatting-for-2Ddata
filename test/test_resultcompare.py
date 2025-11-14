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
    real_loss = (torch.sum((a - b)**2) / torch.sum(b**2))
    #real_loss = torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * recovered_data - torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device).squeeze() * target_tensor).squeeze(), 'fro')**2)
    print(f"real_loss is {real_loss}")
    ssim_loss = d_ssim_loss(torch.tensor(mask, device = device) * (recovered_data + 147) / 100, torch.tensor(mask, device = device) * (target_tensor + 147) / 100)
    
    return real_loss, ssim_loss


rss_data_torch = torch.from_numpy(rss_data).to(device).float()
mask_torch = torch.from_numpy(mask).to(device).float()


#linear interpolation
Linear_interpolation = torch.load("0_linearINT_5percent.pt", weights_only=True).unsqueeze(-1).to(device).float()
# Linear_interpolation_NMSE = torch.linalg.norm((mask_torch * Linear_interpolation - mask_torch * rss_data_torch).squeeze(), 'fro')**2/(torch.linalg.norm((mask_torch * rss_data_torch).squeeze(), 'fro')**2)
# Linear_interpolation_ssim = SSIM_metric(mask_torch * Linear_interpolation , mask_torch * rss_data_torch)
Linear_interpolation_NMSE, Linear_interpolation_ssim = evaluate_interpolation(Linear_interpolation, rss_data_torch, mask_torch)

#rbf-tps
RBF = torch.load("0_tps_5percent.pt", weights_only=True).unsqueeze(-1).to(device).float()
# RBF_NMSE = torch.linalg.norm((mask_torch * RBF - mask_torch * rss_data_torch).squeeze(), 'fro')**2/(torch.linalg.norm((mask_torch * rss_data_torch).squeeze(), 'fro')**2)
# RBF_ssim = SSIM_metric(mask_torch * RBF , mask_torch * rss_data_torch)
RBF_NMSE, RBF_ssim = evaluate_interpolation(RBF, rss_data_torch, mask_torch)

#Vanilla ADMM-PnP
ADMM_PnP = torch.load("0_admm_5percent.pt", weights_only=True).unsqueeze(-1).to(device).float()
#ADMM_PnP_NMSE = torch.linalg.norm((mask_torch * ADMM_PnP - mask_torch * rss_data_torch).squeeze(), 'fro')**2/(torch.linalg.norm((mask_torch * rss_data_torch).squeeze(), 'fro')**2)
ADMM_PnP_NMSE = torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * ADMM_PnP.detach() - 147) / 10) - torch.tensor(mask, device = device) * 10**((100 * rss_data_torch - 147) / 10)).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * rss_data_torch - 147) / 10)).squeeze(), 'fro')**2)
ADMM_PnP_ssim = SSIM_metric(mask_torch * ADMM_PnP , mask_torch * rss_data_torch)

#plot in contourf(in clude ground truth, 4 subplots)
fig, ax = plt.subplots(2, 2, figsize=(10, 10))
ax[0,0].contourf(mask.squeeze() * rss_data_torch.detach().cpu().numpy()[:,:,0], cmap='jet', levels=1000)
ax[0,0].set_title('Ground Truth')
ax[0,0].axis('off')
ax[0,1].contourf(mask.squeeze() * Linear_interpolation.detach().cpu().numpy()[:,:,0], cmap='jet', levels=1000)
ax[0,1].set_title(f'Linear Interpolation, NMSE: {Linear_interpolation_NMSE.item():.4f}, SSIM: {Linear_interpolation_ssim.item():.4f}') 
ax[0,1].axis('off')
ax[1,0].contourf(mask.squeeze() * RBF.detach().cpu().numpy()[:,:,0], cmap='jet', levels=1000)
ax[1,0].set_title(f'RBF-TPS, NMSE: {RBF_NMSE.item():.4f}, SSIM: {RBF_ssim.item():.4f}')
ax[1,0].axis('off')
ax[1,1].contourf(mask.squeeze() * (100 * ADMM_PnP.detach().cpu().numpy()[:,:,0] - 147), cmap='jet', levels=1000)
ax[1,1].set_title(f'Vanilla ADMM-PnP, NMSE: {ADMM_PnP_NMSE.item():.4f}, SSIM: {ADMM_PnP_ssim.item():.4f}')
ax[1,1].axis('off')

plt.savefig("test_resultcompare.png")
plt.close()









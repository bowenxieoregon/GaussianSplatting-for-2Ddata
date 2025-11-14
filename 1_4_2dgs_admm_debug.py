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
#normalize to 0-1
rss_data = (rss_data + 147) / 100
mask = np.load("building_mask.npy").astype(bool)
mask = ~mask
rss_data = mask * rss_data
mask = np.expand_dims(mask, axis=-1)  # Expand dimensions to make it 3D
rss_data = np.expand_dims(rss_data, axis=-1)  # Expand dimensions to make it 3D
print(f"free space has totally {np.sum(mask)} points")
print(f"obstacle space has totally {np.sum(~mask)} points")

approx_image = torch.load("0_admm_5percent.pt", weights_only=True)
approx_image = approx_image.unsqueeze(-1)
approx_image = approx_image.float() #(256,256,1)
app_2d = approx_image
app_2d_np = app_2d.detach().cpu().numpy()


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
  colour_values = [rss_data[coord[0], coord[1]] for coord in input_coords]
  colour_values_np = colour_values
  colour_values_tensor =  torch.tensor(colour_values_np, device=device).float() #of shape (N, c), where c is channel = 1

  return colour_values_tensor, coords

num_gs = 2000 + 431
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
coords = np.load("sampling_5percent.npy")
coords_gs = valid_indices[:num_gs]
print(f"Number of samples is {len(coords)} and coords shape is {coords.shape}")


shape_ori = (256,256)
coords_mask_sample = np.zeros(shape_ori, dtype=np.uint8)
coords_mask_sample[coords[:, 0], coords[:, 1]] = 1
coords_mask_sample = np.expand_dims(coords_mask_sample, axis=-1)
print(f"sum0 = {np.count_nonzero(coords_mask_sample)}")
print(f"sum1 = {np.count_nonzero(~mask)}")

total_mask = 0 * (~mask).astype(np.uint8) + coords_mask_sample #exclude the building mask
total_mask = torch.from_numpy(total_mask).to(device)

print(f"total mask is {torch.count_nonzero(total_mask)}")
colour_values, pixel_coords = give_required_data(coords_gs, image_size)
colour_values = torch.logit(colour_values)
pixel_coords = torch.atanh(pixel_coords)

scale_values = torch.logit(torch.rand(num_gs, 2, device=device))
rotation_values = torch.atanh(2 * torch.rand(num_gs, 1, device=device) - 1)
alpha_values = torch.logit(torch.rand(num_gs, 1, device=device))
W_values = torch.cat([scale_values, rotation_values, alpha_values, colour_values, pixel_coords], dim=1)


starting_size = 2000 #primary_samples
left_over_size = 431 #backup_samples

persistent_mask = torch.cat([torch.ones(starting_size, dtype=bool),torch.zeros(left_over_size, dtype=bool)], dim=0)
current_marker = starting_size

W = nn.Parameter(W_values)
optimizer = Adam([W], lr=learning_rate)
scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=1e-8, total_iters=4001) #1e-8
loss_history = []

X_pred = approx_image.clone()
shape_X_pred = X_pred.shape
U1 = 0.00000 * torch.randn(shape_X_pred, device=device)
U2 = 0.00000 * torch.randn(shape_X_pred, device=device)
Z = approx_image.clone()

#get a good initialization for Gaussian splatting
num_epochs = 351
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
    # dropout_rate = 0.0
    # dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
    # g_tensor_batch = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
    # term1 = 0.0 * combined_loss(total_mask * target_tensor, total_mask * g_tensor_batch, lambda_param = 0.0)
    # term2 = 1 * combined_loss(torch.tensor(mask, device = device) * app_2d, torch.tensor(mask, device = device) * g_tensor_batch, lambda_param = 0.2)
    # loss = term1 + term2
    dropout_rate = 0.1 * (0.9 ** (epoch / 200))
    dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
    g_tensor_batch = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
    term1 = 0.8 * combined_loss(total_mask * target_tensor, total_mask * g_tensor_batch, lambda_param = 0.0)

    dropout_rate_2 = 0.0
    dropout_mask_2 = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate_2)
    g_tensor_batch_2 = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate_2)) * dropout_mask_2 * colours_with_alpha).squeeze(), image_size, device=device)
    term2 = 0 * combined_loss(torch.tensor(mask, device = device) * app_2d, torch.tensor(mask, device = device) * g_tensor_batch_2, lambda_param = 0.2)

    loss = term1 + term2

    optimizer.zero_grad()
    loss.backward()
    # Apply zeroing out of gradients at every epoch
    if persistent_mask is not None:
        W.grad.data[~persistent_mask] = 0.0
    optimizer.step()
    scheduler.step()
    with torch.no_grad():
        loss_history.append(loss.item())
        # real_loss, ssim_loss = evaluate_interpolation(g_tensor_batch, target_tensor, total_mask)
        #real_loss = torch.linalg.norm((torch.tensor(mask, device = device) * g_tensor_batch.detach() - torch.tensor(mask, device = device) * target_tensor).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device) * target_tensor).squeeze(), 'fro')**2)
        real_loss = torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * g_tensor_batch.detach() - 147) / 10) - torch.tensor(mask, device = device) * 10**((100 * target_tensor - 147) / 10)).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * target_tensor - 147) / 10)).squeeze(), 'fro')**2)
        ssim_loss = SSIM_metric(torch.tensor(mask, device = device) * g_tensor_batch.detach() , torch.tensor(mask, device = device) * target_tensor)
        wandb.log({"loss": loss.item(),
                "RMSE": real_loss.item(),
                "ssim_loss": ssim_loss.item(),
                })
        if epoch % display_interval == 0:
            # num_subplots = 3
            # fig_size_width = 15
            # fig, ax = plt.subplots(1, num_subplots, figsize=(fig_size_width, 5))  # Adjust subplot to 1x3
            # ax[0].contourf(mask.squeeze() * (100 * g_tensor_batch.detach().cpu().numpy()[:,:,0]- 147), cmap='jet', levels=1000) #add mask back later
            # ax[0].set_title('2D Gaussian Splatting')
            # ax[0].axis('off')

            # ax[1].contourf(mask.squeeze() * (100 * target_tensor.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000)
            # ax[1].set_title('Ground Truth')
            # ax[1].axis('off')

            # ax[2].contourf(mask.squeeze() * (100 * app_2d.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000)
            # ax[2].set_title('Approx Image')
            # ax[2].axis('off')
            # plt.tight_layout()
            # # Create filename
            # filename = f"2dgs_init_epoch{epoch}.jpg"
            # fig.savefig(filename, dpi = 300, bbox_inches='tight')

            # plt.clf()  # Clear the current figure
            # plt.close()  # Close the current figure

            print(f"Initialization: Epoch {epoch+1}/{num_epochs}, Loss: {loss.item()}, RMSE: {real_loss.item()} on {len(output)} points")

#start to do admm
admm_loop = 101
rho1 = 1e-3 # 0.1, 1, 5, 10
rho2 = 2e-3 # 0.1, 1, 5, 10
num_epochs = 41
display_interval = 10
for admm_iter in range(admm_loop):
    print(f"ADMM-GS: Epoch {admm_iter+1}/{admm_loop}")
    #step 1: update X
    with torch.no_grad():
        output = W[persistent_mask]
        batch_size = output.shape[0]
        scale = torch.sigmoid(output[:, 0:2])
        rotation = np.pi / 2 * torch.tanh(output[:, 2])
        alpha = torch.sigmoid(output[:, 3])
        colours = torch.sigmoid(output[:, 4])
        pixel_coords = torch.tanh(output[:, 5:7])
        colours_with_alpha  = colours.view(batch_size, 1) * alpha.view(batch_size, 1) #shape is (N,1)
        dropout_rate = 0.0 
        dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
        X_gs = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
        X_pred = (total_mask * target_tensor + rho1 * X_gs + rho2 *Z).div(total_mask + rho1 + rho2)
    #step 2: update GS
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
        dropout_rate = 0.0 #0.1 * (0.9 ** (epoch / 10))
        dropout_mask = ~(torch.rand(colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
        X_gs = generate_2D_gaussian_splatting(KERNEL_SIZE, scale, rotation, pixel_coords, ((1 / (1 - dropout_rate)) * dropout_mask * colours_with_alpha).squeeze(), image_size, device=device)
        loss = combined_loss(torch.tensor(mask, device = device) * X_pred.float(), torch.tensor(mask, device = device) * X_gs, lambda_param = 0.2) #first try w/o ssim loss
        #loss = combined_loss(total_mask * X_pred.float(), total_mask * X_gs, lambda_param = 0.0)
        optimizer.zero_grad()
        loss.backward()
        if persistent_mask is not None:
            W.grad.data[~persistent_mask] = 0.0
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            eval_output = W[persistent_mask].detach()
            eval_scale = torch.sigmoid(eval_output[:, 0:2])
            eval_rotation = np.pi / 2 * torch.tanh(eval_output[:, 2])
            eval_alpha = torch.sigmoid(eval_output[:, 3])
            eval_colours = torch.sigmoid(eval_output[:, 4])
            eval_pixel_coords = torch.tanh(eval_output[:, 5:7])
            dropout_rate = 0.0
            eval_colours_with_alpha = eval_colours.view(batch_size, 1) * eval_alpha.view(batch_size, 1)
            eval_dropout_mask = ~(torch.rand(eval_colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
            X_gs_detached = generate_2D_gaussian_splatting(KERNEL_SIZE, eval_scale, eval_rotation, eval_pixel_coords, ((1 / (1 - dropout_rate)) * eval_dropout_mask * eval_colours_with_alpha).squeeze(), image_size, device=device)
            
            #real_loss = torch.linalg.norm((torch.tensor(mask, device = device) * X_gs - torch.tensor(mask, device = device) * target_tensor).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device) * target_tensor).squeeze(), 'fro')**2)
            real_loss = torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * X_gs_detached.detach() - 147) / 10) - torch.tensor(mask, device = device) * 10**((100 * target_tensor - 147) / 10)).squeeze(), 'fro')**2/(torch.linalg.norm((torch.tensor(mask, device = device) * 10**((100 * target_tensor - 147) / 10)).squeeze(), 'fro')**2)
            ssim_loss = SSIM_metric(torch.tensor(mask, device = device) * X_gs_detached.float(), torch.tensor(mask, device = device) * target_tensor.float())
            wandb.log({"loss": loss.item(),
                    "RMSE": real_loss.item(),
                    "epoch": epoch,
                    "ssim_loss": ssim_loss.item()
                    })
            if epoch % display_interval == 0:
                num_subplots = 2
                fig_size_width = 12
                fig, ax = plt.subplots(2, num_subplots, figsize=(fig_size_width, 12))  # Adjust subplot to 1x3
                ax[0,0].contourf(mask.squeeze() * (100 * X_gs_detached.cpu().numpy()[:,:,0]- 147), cmap='jet', levels=1000, vmin = -147, vmax = -47) #add mask back later
                ax[0,0].set_title('2D Gaussian Splatting - X_gs')
                ax[0,0].axis('off')

                ax[0,1].contourf(mask.squeeze() * (100 * target_tensor.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
                ax[0,1].set_title('Ground Truth')
                ax[0,1].axis('off')

                ax[1,0].contourf(mask.squeeze() * (100 * Z.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
                ax[1,0].set_title('Z')
                ax[1,0].axis('off')

                ax[1,1].contourf(mask.squeeze() * (100 * X_pred.cpu().detach().numpy()[:,:,0] - 147), cmap='jet', levels=1000, vmin = -147, vmax = -47)
                ax[1,1].set_title('X')
                ax[1,1].axis('off')

                plt.tight_layout()
                # Create filename
                filename = f"admm_{admm_iter}_epoch{epoch}.jpg"
                fig.savefig(filename, dpi = 300, bbox_inches='tight')

                plt.clf()  # Clear the current figure
                plt.close()  # Close the current figure

                print(f"ADMM-GS: Epoch {admm_iter+1}/{epoch+1}, Loss: {loss.item()}, RMSE: {real_loss.item()} on {len(output)} points")

    #step3: update Z
    with torch.no_grad():
        Z = X_pred
        Z_np = Z.cpu().numpy()
        sigma_psd = 0.35 / (1.2**(admm_iter / 1))
        Z_np = bm3d.bm3d(Z_np, sigma_psd=sigma_psd)
        Z = torch.from_numpy(Z_np).to(device).unsqueeze(-1).float()
    #step4: update U
    with torch.no_grad():
        # Use detached parameters for U update to avoid gradient issues
        eval_output = W[persistent_mask]
        eval_scale = torch.sigmoid(eval_output[:, 0:2])
        eval_rotation = np.pi / 2 * torch.tanh(eval_output[:, 2])
        eval_alpha = torch.sigmoid(eval_output[:, 3])
        eval_colours = torch.sigmoid(eval_output[:, 4])
        eval_pixel_coords = torch.tanh(eval_output[:, 5:7])
        eval_colours_with_alpha = eval_colours.view(batch_size, 1) * eval_alpha.view(batch_size, 1)
        dropout_rate = 0.0
        eval_dropout_mask = ~(torch.rand(eval_colours_with_alpha.shape[0], 1, device=device) < dropout_rate)
        X_gs_detached = generate_2D_gaussian_splatting(KERNEL_SIZE, eval_scale, eval_rotation, eval_pixel_coords, ((1 / (1 - dropout_rate)) * eval_dropout_mask * eval_colours_with_alpha).squeeze(), image_size, device=device)
    print(f"admm_iter = {admm_iter},dual distance = {torch.norm(X_pred - Z).item()}, real loss = {real_loss.item()}")

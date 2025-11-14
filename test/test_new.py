import torch
import numpy as np
import matplotlib.pyplot as plt
import bm3d

Z = torch.load("admm_Z_U2_1.pt", weights_only=True)
Z_np_ori = Z.cpu().numpy()
# sigma_psd = 0.03 / (1.1**(0 / 5))
# Z_np = bm3d.bm3d(Z_np_ori, sigma_psd=sigma_psd)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.contourf(Z_np_ori[:,:,0], cmap='jet', levels=1000)
plt.title("Original")
# plt.subplot(1, 2, 2)
# plt.contourf(Z_np[:,:], cmap='jet', levels=1000)
# plt.title("BM3D")
plt.show()






import torch
import math
import numpy as np
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

len_vec = 256 * 256
rate = 3277 #10%
# A = (1/math.sqrt(rate)) * np.abs(np.random.randn(rate, len_vec)) 
A = (1/math.sqrt(rate)) * np.random.randn(rate, len_vec)
A_torch = torch.from_numpy(A).to(device).float()

ATA = A_torch.T @ A_torch
print(f"ATA shape is {ATA.shape}")

print(f"A_torch shape is {A_torch.shape}")
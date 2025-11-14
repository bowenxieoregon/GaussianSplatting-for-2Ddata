import numpy as np
import torch



# A = torch.randn(3277, 256 * 256)  
A = torch.load("A_CS_5percent.pt", weights_only=True)  
print(f"A shape is {A.shape}")
rho = 0.01


ATA = A.T @ A
AAT = A @ A.T

M = (1 / rho) * AAT
M.diagonal().add_(1.0)
print(f"M shape is {M.shape}")


M_inv = torch.linalg.inv(M)
print(f"M_inv shape is {M_inv.shape}")


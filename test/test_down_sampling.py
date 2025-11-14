#do down sampling for data, i.e. 256 x 256 to 128 x 128
import numpy as np
import matplotlib.pyplot as plt

#load the data
data = np.load("image_gain_new.npy")
mask = np.load("building_mask.npy")

#down sample the data
data_downsampled = data[::2, ::2]
mask_downsampled = mask[::2, ::2]

#save the down sampled data
# np.save("test_image_gain_new_downsampled.npy", data_downsampled)
# np.save("test_building_mask_downsampled.npy", mask_downsampled)

print(f"data_downsampled shape: {data_downsampled.shape}")
print(f"mask_downsampled shape: {mask_downsampled.shape}")

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(data_downsampled, cmap='jet')
ax[0].set_title("Downsampled Data")
ax[0].axis('off')
ax[1].imshow(mask_downsampled, cmap='jet')
ax[1].set_title("Downsampled Mask")
ax[1].axis('off')
plt.show()
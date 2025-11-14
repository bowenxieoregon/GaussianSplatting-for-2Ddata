import numpy as np
import matplotlib.pyplot as plt

rssdata = np.load("image_gain_new_log.npy")
mask = np.load("building_mask.npy").astype(bool)
#make true to NaN
rssdata[mask] = np.nan







mask = ~mask
print(f"max is rssdata {np.max(rssdata)}")
print(f"min is rssdata {np.min(rssdata)}")


plt.contourf(rssdata[:,:], cmap='jet', levels=1000)
plt.show()








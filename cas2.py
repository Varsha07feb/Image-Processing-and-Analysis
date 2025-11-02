import cv2
import numpy as np
from skimage.util import random_noise
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib.pyplot as plt

# Load original image
original = cv2.imread(r"D:\IP\planes.jpg")
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)  # convert for display

# Add salt-and-pepper noise directly
noisy = random_noise(original, mode='s&p', amount=0.05)  
noisy = (255 * noisy).astype(np.uint8)


mse = np.mean((original - noisy) ** 2)
psnr = peak_signal_noise_ratio(original, noisy, data_range=255)
ssim = structural_similarity(original, noisy, channel_axis=2)

print(f"MSE: {mse}")
print(f"PSNR: {psnr}")
print(f"SSIM: {ssim}")

# Show noisy image
plt.imshow(noisy)
plt.title("Salt-and-Pepper Noise")
plt.axis("off")
plt.show()


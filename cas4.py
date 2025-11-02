import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

# ---- Step 1: Load image ----
image_path = "D:\IP\spt.jpg"   # change this to your image path
original = cv2.imread(image_path)
original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

# ---- Step 2: Add Gaussian noise (simulate noisy image) ----
noise = np.random.normal(0, 25, original.shape).astype(np.float32)
noisy_image = np.clip(original + noise, 0, 255).astype(np.uint8)

# ---- Step 3: Apply Gaussian filter ----
gaussian_filtered = cv2.GaussianBlur(noisy_image, (5, 5), 1.0)

# ---- Step 4: Apply Median filter ----
median_filtered = cv2.medianBlur(noisy_image, 5)

# ---- Step 5: Compute PSNR and SSIM ----
metrics = {
    "Gaussian": {
        "PSNR": psnr(original, gaussian_filtered),
        "SSIM": ssim(original, gaussian_filtered, channel_axis=2)
    },
    "Median": {
        "PSNR": psnr(original, median_filtered),
        "SSIM": ssim(original, median_filtered, channel_axis=2)
    }
}

# ---- Step 6: Show results ----
plt.figure(figsize=(14, 6))

plt.subplot(1,4,1)
plt.imshow(original)
plt.title("Original")
plt.axis("off")

plt.subplot(1,4,2)
plt.imshow(noisy_image)
plt.title("Noisy")
plt.axis("off")

plt.subplot(1,4,3)
plt.imshow(gaussian_filtered)
plt.title(f"Gaussian\nPSNR: {metrics['Gaussian']['PSNR']:.2f}, SSIM: {metrics['Gaussian']['SSIM']:.3f}")
plt.axis("off")

plt.subplot(1,4,4)
plt.imshow(median_filtered)
plt.title(f"Median\nPSNR: {metrics['Median']['PSNR']:.2f}, SSIM: {metrics['Median']['SSIM']:.3f}")
plt.axis("off")

plt.tight_layout()
plt.show()

# ---- Step 7: Print results ----
print("Evaluation Metrics:")
for f, vals in metrics.items():
    print(f"{f} Filter -> PSNR: {vals['PSNR']:.2f}, SSIM: {vals['SSIM']:.3f}")

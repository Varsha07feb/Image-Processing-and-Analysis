import cv2
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread(r"D:\IP\planes.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # Convert BGR → RGB for matplotlib

# 1. Convert to Grayscale
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# 2. Resize (reduce to 512x512 for uniform processing)
resized = cv2.resize(gray, (512, 512))

# 3a. Histogram Equalization
hist_eq = cv2.equalizeHist(resized)

# 3b. Contrast Stretching (normalize intensity range)
min_val, max_val = resized.min(), resized.max()
contrast_stretch = ((resized - min_val) / (max_val - min_val) * 255).astype('uint8')

# --- Visualization ---
titles = ["Original (RGB)", "Grayscale", "Histogram Equalization", "Contrast Stretching"]
images = [img, resized, hist_eq, contrast_stretch]

plt.figure(figsize=(12,6))
for i in range(4):
    plt.subplot(1,4,i+1)
    cmap = "gray" if i>0 else None
    plt.imshow(images[i], cmap=cmap)
    plt.title(titles[i])
    plt.axis("off")
plt.show()

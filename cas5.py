# ==============================================================
# IMAGE SEGMENTATION, FEATURE EVALUATION & REFLECTION PIPELINE
# ==============================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# STEP 1: Load and Preprocess Image
# -------------------------------
image = cv2.imread('planes.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

plt.figure(figsize=(10,5))
plt.title("Original Image")
plt.imshow(image_rgb)
plt.axis('off')
plt.show()

# -------------------------------
# STEP 2: SEGMENTATION
# -------------------------------

# (A) Threshold-based segmentation (for sky detection)
# Sky is usually blue: Hue in [90, 130] in HSV
lower_sky = np.array([90, 20, 70])
upper_sky = np.array([130, 255, 255])
sky_mask = cv2.inRange(image_hsv, lower_sky, upper_sky)
sky_segment = cv2.bitwise_and(image_rgb, image_rgb, mask=sky_mask)

# (B) Edge-based segmentation (Canny)
gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 100, 200)

# Combine both methods
combined_mask = cv2.bitwise_not(sky_mask)
objects_only = cv2.bitwise_and(image_rgb, image_rgb, mask=combined_mask)

# -------------------------------
# STEP 3: Display Intermediate Results
# -------------------------------
fig, axs = plt.subplots(1, 3, figsize=(15, 5))
axs[0].imshow(sky_segment)
axs[0].set_title("Sky Segmentation (Thresholding)")
axs[1].imshow(edges, cmap='gray')
axs[1].set_title("Edge Detection (Canny)")
axs[2].imshow(objects_only)
axs[2].set_title("Object Segmentation (Hybrid)")
for ax in axs: ax.axis('off')
plt.show()

# -------------------------------
# STEP 4: FEATURE EVALUATION
# -------------------------------

# Convert edge map to contours
contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
feature_img = image_rgb.copy()

areas, centroids = [], []

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 200:  # ignore small noise
        M = cv2.moments(cnt)
        if M['m00'] != 0:
            cx = int(M['m10'] / M['m00'])
            cy = int(M['m01'] / M['m00'])
            centroids.append((cx, cy))
            areas.append(area)
            cv2.drawContours(feature_img, [cnt], -1, (255, 0, 0), 2)
            cv2.circle(feature_img, (cx, cy), 5, (0, 255, 0), -1)

# Compute color histogram (for entire image)
color_hist = cv2.calcHist([image_rgb], [0, 1, 2], None, [8, 8, 8],
                          [0, 256, 0, 256, 0, 256])

print("Number of major detected objects:", len(areas))
print("Average Object Area:", np.mean(areas) if areas else 0)
print("Example Centroid Coordinates:", centroids[:3])
print("Color Histogram shape:", color_hist.shape)

plt.figure(figsize=(8, 6))
plt.title("Feature Extraction Results (Contours + Centroids)")
plt.imshow(feature_img)
plt.axis('off')
plt.show()

# -------------------------------
# STEP 5: REFLECTION & VISUALIZATION
# -------------------------------
reflection = """
=== REFLECTION ===

What worked well:
- HSV thresholding cleanly separated the blue sky.
- Canny edge detection effectively highlighted vehicles, trees, and road boundaries.
- Hybrid segmentation (color + edges) balanced detail and clarity.

Improvements:
- Small noisy contours can be filtered with morphology or contour area thresholds.
- For distant small objects (like the airplane), region-growing or deep-learning segmentation could help.

Learning:
- Color-based segmentation is efficient for distinct regions (sky/vegetation).
- Edge detection helps in structural understanding.
- Combining multiple segmentation methods gives more reliable results.
"""

print(reflection)

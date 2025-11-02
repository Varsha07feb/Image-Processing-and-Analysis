import cv2
import numpy as np
from skimage.util import random_noise
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("D:\IP\planes.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


sp_noisy = random_noise(img, mode='s&p', amount=0.02)  # amount controls density of noise
sp_noisy = np.clip(sp_noisy, 0, 1)

plt.imshow(sp_noisy)
plt.title("Salt-and-Pepper Noise")
plt.show()




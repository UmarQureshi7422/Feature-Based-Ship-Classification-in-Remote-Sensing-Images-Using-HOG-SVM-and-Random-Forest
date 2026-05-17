import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.feature import hog
import os

# ============================
# PATHS (change only if needed)
# ============================
HOG_FEATURE_PATH = r"C:\Users\Umar Qureshi\Desktop\ShipHOGProject\hog_features.npy"
SAMPLE_IMAGE_PATH = r"C:\Users\Umar Qureshi\Downloads\ShipRSImageNet_V1\ShipRSImageNet_V1\VOC_Format\JPEGImages\000003.bmp"

# ============================
# 1️⃣ Load HOG features
# ============================
print("Loading HOG features...")
X = np.load(HOG_FEATURE_PATH)

print("Type:", type(X))
print("Shape:", X.shape)
print("Data type:", X.dtype)

# ============================
# 2️⃣ Feature consistency check
# ============================
lengths = [len(x) for x in X]
print("\nUnique feature lengths:", set(lengths))

# ============================
# 3️⃣ Value range check
# ============================
print("\nFeature statistics:")
print("Min value:", X.min())
print("Max value:", X.max())
print("Mean value:", X.mean())

# ============================
# 4️⃣ Visualize HOG on sample image
# ============================
print("\nVisualizing HOG on a sample image...")

if not os.path.exists(SAMPLE_IMAGE_PATH):
    print("Sample image not found!")
else:
    img = cv2.imread(SAMPLE_IMAGE_PATH, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128, 128))

    features, hog_image = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        visualize=True
    )

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.title("Original Image")
    plt.imshow(img, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("HOG Visualization")
    plt.imshow(hog_image, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

print("\nHOG verification completed successfully.")

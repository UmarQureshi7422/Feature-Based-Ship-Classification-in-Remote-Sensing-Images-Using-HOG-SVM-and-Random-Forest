import cv2
from skimage.feature import hog

def extract_hog(image_path):
    # Read image
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Convert to grayscale
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 🔑 Resize to fixed size (VERY IMPORTANT)
    img = cv2.resize(img, (128, 128))

    # Extract HOG features
    hog_features, hog_image = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        visualize=True
    )

    return hog_features, hog_image

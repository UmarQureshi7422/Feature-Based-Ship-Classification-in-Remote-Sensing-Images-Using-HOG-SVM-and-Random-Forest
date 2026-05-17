import os
import numpy as np
from hog_extractor import extract_hog

# 🔁 UPDATE THIS PATH IF NEEDED
DATASET_PATH = r"C:\Users\Umar Qureshi\Downloads\ShipRSImageNet_V1\ShipRSImageNet_V1\VOC_Format\JPEGImages"

def process_dataset(path):
    all_features = []
    image_count = 0

    for root, _, files in os.walk(path):
        for file in files:
            if file.lower().endswith((".bmp", ".jpg", ".jpeg", ".png")):
                img_path = os.path.join(root, file)

                try:
                    features, _ = extract_hog(img_path)
                    all_features.append(features)
                    image_count += 1

                    # Progress update every 50 images
                    if image_count % 50 == 0:
                        print(f"Processed {image_count} images")

                except Exception as e:
                    print(f"Skipping {file}: {e}")

    print(f"\nTotal images processed: {image_count}")

    # Convert list → 2D NumPy array safely
    all_features = np.vstack(all_features)

    print("Final HOG feature array shape:", all_features.shape)

    # Save features
    np.save("hog_features.npy", all_features)
    print("HOG features saved to 'hog_features.npy'")

if __name__ == "__main__":
    process_dataset(DATASET_PATH)

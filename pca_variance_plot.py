import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Load HOG features
X = np.load("hog_features.npy")

# Standardize
X_scaled = StandardScaler().fit_transform(X)

# PCA (full)
pca = PCA()
pca.fit(X_scaled)

# Explained variance
cum_var = np.cumsum(pca.explained_variance_ratio_) * 100

# Plot
plt.figure()
plt.plot(range(1, len(cum_var) + 1), cum_var)
plt.xlabel("Eigenvectors (Principal Components)")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("PCA Explained Variance Analysis for ShipRSImageNet")
plt.grid(True)
plt.show()

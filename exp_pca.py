import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# ----------------------------
# Load HOG features
# ----------------------------
X = np.load("hog_features.npy")

# Artificial labels
n = X.shape[0]
y = np.zeros(n)
y[n // 2:] = 1

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Best SVM hyperparameters
BEST_C = 1
BEST_GAMMA = 'scale'

# PCA values
pca_components = [500, 1000]

accuracies = []

# ----------------------------
# Train & evaluate
# ----------------------------
for k in pca_components:
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=k)),
        ('svm', SVC(kernel='rbf', C=BEST_C, gamma=BEST_GAMMA))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)

    print(f"PCA = {k}, Accuracy = {acc*100:.2f}%")

# ----------------------------
# Plot for PCA = 500
# ----------------------------
plt.figure()
plt.bar(['PCA = 500'], [accuracies[0]])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Test Accuracy using Top 500 Eigenvectors")
plt.show()

# ----------------------------
# Plot for PCA = 1000
# ----------------------------
plt.figure()
plt.bar(['PCA = 1000'], [accuracies[1]])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Test Accuracy using Top 1000 Eigenvectors")
plt.show()

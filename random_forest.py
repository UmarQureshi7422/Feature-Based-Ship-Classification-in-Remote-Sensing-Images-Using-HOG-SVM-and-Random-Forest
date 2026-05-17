import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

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

# PCA components
pca_components = [20, 40, 60]

# Metric storage
accuracy = []
precision = []
recall = []
f1 = []

# ----------------------------
# Train & evaluate
# ----------------------------
for k in pca_components:
    pipeline = Pipeline([
        ('pca', PCA(n_components=k)),
        ('rf', RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    accuracy.append(accuracy_score(y_test, y_pred))
    precision.append(precision_score(y_test, y_pred, zero_division=0))
    recall.append(recall_score(y_test, y_pred, zero_division=0))
    f1.append(f1_score(y_test, y_pred, zero_division=0))

# ----------------------------
# Visualization (ALL metrics)
# ----------------------------
plt.figure()
plt.plot(pca_components, accuracy, marker='o', label='Accuracy')
plt.plot(pca_components, precision, marker='o', label='Precision')
plt.plot(pca_components, recall, marker='o', label='Recall')
plt.plot(pca_components, f1, marker='o', label='F1-score')
plt.xlabel("Number of PCA Components")
plt.ylabel("Score")
plt.title("Random Forest Performance vs PCA Components")
plt.ylim(0, 1)
plt.legend()
plt.show()

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

# ----------------------------
# Load HOG features
# ----------------------------
FEATURE_PATH = r"C:\Users\Umar Qureshi\Desktop\ShipHOGProject\hog_features.npy"
X = np.load(FEATURE_PATH)

# ----------------------------
# Dummy labels: 1 = ship, 0 = background
# Half 0, half 1
# ----------------------------
n_samples = X.shape[0]
y = np.zeros(n_samples)
y[n_samples // 2:] = 1

# ----------------------------
# Train-test split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ----------------------------
# Polynomial SVM grid search
# ----------------------------
C_values = [0.01, 0.1, 1, 10]
degree_values = [2, 3]  # polynomial degrees
results = []

for C in C_values:
    for d in degree_values:
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('svm', SVC(kernel='poly', C=C, degree=d))
        ])
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        p=precision_score(y_test,y_pred,zero_division=0)
        r=recall_score(y_test,y_pred,zero_division=0)
        f1=f1_score(y_test,y_pred,zero_division=0)
        results.append((C, d, acc,p,r,f1))

# ----------------------------
# Print grid table
# ----------------------------
print("\nC\tDegree\tTest Accuracy\tPrecision\tRecall\tF1-score")
for C, d, acc,p,r,f1 in results:
    print(f"{C}\t{d}\t{acc*100:.2f}%\t{p:.3f}\t\t{r:.3f}\t\t{f1:.3f}")

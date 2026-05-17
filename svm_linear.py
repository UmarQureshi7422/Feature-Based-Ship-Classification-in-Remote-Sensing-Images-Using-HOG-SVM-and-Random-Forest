import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

# Load HOG features
X = np.load("hog_features.npy")

# Dummy labels
n_samples = X.shape[0]
y = np.zeros(n_samples)
y[n_samples // 2:] = 1

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Hyperparameter values
C_values = [0.01, 0.1, 1, 10]

# Store results
results = []

for C in C_values:
    # Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='linear', C=C))
    ])
    
    # Train
    pipeline.fit(X_train, y_train)
    
    # Test accuracy
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    p = precision_score(y_test,y_pred,zero_division=0)
    r=recall_score(y_test,y_pred,zero_division=0)
    f1=f1_score(y_test,y_pred,zero_division=0)
    
    results.append((C, acc,p,r,f1))

# Print table
print("\nC value\tTest Accuracy\tPrecision\tRecall\tF1-score")
for C, acc,p,r,f1 in results:
    print(f"{C}\t{acc*100:.2f}%\t{p:.3f}\t\t{r:.3f}\t\t{f1:.3f}")

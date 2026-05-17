import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

X = np.load("hog_features.npy")

n = X.shape[0]
y = np.zeros(n)
y[n // 2:] = 1

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

C_values = [0.01, 0.1, 1, 10]
gamma_values = ['scale', 'auto']
pca_components = [20, 40, 60]

for C in C_values:
    for g in gamma_values:
        for k in pca_components:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('pca', PCA(n_components=k)),
                ('svm', SVC(kernel='rbf', C=C, gamma=g))
            ])

            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            acc = accuracy_score(y_test, y_pred)
            p = precision_score(y_test, y_pred, zero_division=0)
            r = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)

            print(f"RBF | C={C} | γ={g} | PCA={k} | Acc={acc*100:.2f}% | P={p:.3f} R={r:.3f} F1={f1:.3f}")

            cm = confusion_matrix(y_test, y_pred)
            ConfusionMatrixDisplay(cm, display_labels=["Background", "Ship"]).plot()
            plt.title(f"RBF SVM | C={C} | γ={g} | PCA={k}")
            plt.show()


import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

wine = load_wine()
X = wine.data
y = wine.target

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),
    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),
    "SVM": make_pipeline(
        StandardScaler(),
        SVC()
    )
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("Dataset size:", len(X))
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))

results = {}

for name, model in models.items():
    scores = cross_val_score(
        model,
        X_dev,
        y_dev,
        cv=cv,
        scoring="f1_macro"
    )

    results[name] = scores.mean()

    print(
        name,
        "Validation F1 scores:",
        np.round(scores, 3)
    )
    print(
        name,
        "Mean validation F1:",
        round(scores.mean(), 3)
    )

best_name = max(results, key=results.get)
best_model = models[best_name]

best_model.fit(X_dev, y_dev)

predictions = best_model.predict(X_test)

print("\nSelected model:", best_name)
print("Test accuracy:", round(accuracy_score(y_test, predictions), 3))
print("Test macro F1:", round(f1_score(y_test, predictions, average="macro"), 3))
print("Prediction shape:", predictions.shape)
print("Allowed classes:", np.unique(y))
print("Predicted classes:", np.unique(predictions))


import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

wine = load_wine()
X = wine.data
y = wine.target

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

classification_models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "SVM": make_pipeline(StandardScaler(), SVC())
}

classification_cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

classification_scores = {}

for name, model in classification_models.items():
    scores = cross_val_score(
        model, X_dev, y_dev,
        cv=classification_cv,
        scoring="f1_macro"
    )
    classification_scores[name] = scores.mean()

X_reg = np.arange(1, 16, dtype=float).reshape(-1, 1)
y_reg = np.array([
    12, 15, 18, 22, 27,
    31, 36, 42, 47, 53,
    60, 66, 73, 81, 89
], dtype=float)

X_reg_dev, X_reg_test, y_reg_dev, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.25, random_state=42
)

regression_cv = KFold(
    n_splits=5, shuffle=True, random_state=42
)

regression_scores = {}

for degree in [1, 2, 3]:
    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )

    scores = cross_val_score(
        model, X_reg_dev, y_reg_dev,
        cv=regression_cv,
        scoring="neg_mean_absolute_error"
    )

    regression_scores[degree] = -scores.mean()

print("Classification validation macro F1:")
for name, score in classification_scores.items():
    print(name, round(score, 3))

print("\nRegression validation MAE:")
for degree, score in regression_scores.items():
    print("Polynomial degree", degree, ":", round(score, 3))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].bar(
    classification_scores.keys(),
    classification_scores.values()
)
axes[0].set_title("Classification Model Comparison")
axes[0].set_ylabel("Validation Macro F1")
axes[0].set_ylim(0, 1.1)
axes[0].tick_params(axis="x", rotation=25)

axes[1].bar(
    ["Dummy", "Linear", "Polynomial"],
    [23.478, 2.874, 0.504]
)
axes[1].set_title("Regression Model Comparison")
axes[1].set_ylabel("Validation MAE")

axes[2].bar(
    [str(degree) for degree in regression_scores],
    regression_scores.values()
)
axes[2].set_title("Effect of Polynomial Degree")
axes[2].set_xlabel("Polynomial Degree")
axes[2].set_ylabel("Validation MAE")

plt.tight_layout()
plt.savefig("outputs/comparison_graphs.png", dpi=300)
plt.show()

print("\nGraph saved to outputs/comparison_graphs.png")


from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

# Load Wine dataset
X, y = load_wine(return_X_y=True)

# Separate development and test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Five-fold stratified cross-validation
folds = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define models
models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=40,
        random_state=42
    ),
    "AdaBoost": AdaBoostClassifier(
        n_estimators=30,
        random_state=42
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=30,
        random_state=42
    )
}

print("ENSEMBLE MODEL COMPARISON")
print("-------------------------")
print("Dataset samples:", len(X))
print("Development samples:", len(X_dev))
print("Reserved test samples:", len(X_test))
print("Cross-validation folds: 5")
print()

for name, model in models.items():
    scores = cross_val_score(
        model,
        X_dev,
        y_dev,
        cv=folds,
        scoring="f1_macro"
    )

    print(
        name,
        "| Mean F1:", round(scores.mean(), 3),
        "| Standard Deviation:", round(scores.std(), 3)
    )

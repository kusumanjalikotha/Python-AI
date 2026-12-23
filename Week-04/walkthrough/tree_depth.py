from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.tree import DecisionTreeClassifier

X, y = load_wine(return_X_y=True)

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Dataset size:", len(X))
print("Development samples:", len(X_dev))
print("Test samples:", len(X_test))

for depth in [1, 2, 4, None]:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_validate(
        model,
        X_dev,
        y_dev,
        cv=5,
        scoring='f1_macro',
        return_train_score=True
    )

    print(
        "Depth:", depth,
        "| Training F1:", round(scores['train_score'].mean(), 3),
        "| Validation F1:", round(scores['test_score'].mean(), 3)
    )


from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Load Iris dataset
X, y = load_iris(return_X_y=True)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Define models
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=40,
        random_state=42
    )
}

print("IRIS TREE AND FOREST COMPARISON")
print("--------------------------------")
print("Total samples:", len(X))
print("Training samples:", len(X_train))
print("Test samples:", len(X_test))

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nModel:", name)
    print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
    print("Macro F1:", round(f1_score(y_test, predictions, average="macro"), 3))
    print("Classification Report:")
    print(classification_report(y_test, predictions))

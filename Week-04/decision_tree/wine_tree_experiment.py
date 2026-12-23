import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Step 1: Load the Wine dataset
wine = load_wine()
X = wine.data
y = wine.target
class_names = wine.target_names

print("WINE DATASET EVALUATION")
print("-----------------------")
print("Dataset size:", len(X))
print("Number of features:", X.shape[1])
print("Number of classes:", len(class_names))

# Step 2: Split into development and test data
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nDevelopment samples:", len(X_dev))
print("Test samples:", len(X_test))

# Step 3: Compare different tree depths
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

print("\nDEPTH COMPARISON")
print("----------------")

for depth in [1, 3, 5]:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_validate(
        model,
        X_dev,
        y_dev,
        cv=cv,
        scoring="f1_macro",
        return_train_score=True
    )

    train_f1 = scores["train_score"].mean()
    validation_f1 = scores["test_score"].mean()

    print(
        f"Depth: {depth} | "
        f"Training F1: {train_f1:.3f} | "
        f"Validation F1: {validation_f1:.3f}"
    )

# Step 4: Hyperparameter tuning
print("\nHYPERPARAMETER TUNING")
print("---------------------")

parameter_grid = {
    "max_depth": [1, 3, 5, None],
    "min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    parameter_grid,
    cv=cv,
    scoring="f1_macro",
    n_jobs=-1
)

grid_search.fit(X_dev, y_dev)

print("Best parameters:", grid_search.best_params_)
print("Best validation F1:", round(grid_search.best_score_, 3))

# Step 5: Evaluate selected model on held-out test data
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)

print("\nFINAL TEST EVALUATION")
print("---------------------")

print("Test accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("Test macro F1:", round(f1_score(y_test, y_pred, average="macro"), 3))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])

print("\nConfusion Matrix:")
print("Class order:", list(class_names))
print(cm)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1, 2],
        target_names=class_names,
        zero_division=0
    )
)

# Step 6: Verify confusion matrix total
print("Confusion matrix total:", cm.sum())
print("Test sample count:", len(y_test))
print("Confusion matrix check:", cm.sum() == len(y_test))

# Step 7: Manually verify precision and recall for class 0
tp = cm[0, 0]
predicted_class_total = cm[:, 0].sum()
actual_class_total = cm[0, :].sum()

precision = tp / predicted_class_total if predicted_class_total else 0
recall = tp / actual_class_total if actual_class_total else 0

print("\nMANUAL CLASS 0 CHECK")
print("--------------------")
print("True positives:", tp)
print("Predicted class 0 total:", predicted_class_total)
print("Actual class 0 total:", actual_class_total)
print("Manual precision:", round(precision, 3))
print("Manual recall:", round(recall, 3))

# Step 8: Identify one classification error
print("\nCLASSIFICATION ERROR INSPECTION")
print("--------------------------------")

errors = np.where(y_test != y_pred)[0]

if len(errors) > 0:
    index = errors[0]
    print("Test sample index:", int(index))
    print("Actual class:", class_names[y_test[index]])
    print("Predicted class:", class_names[y_pred[index]])
    print("The model assigned this sample to the wrong wine category.")
else:
    print("No classification errors were found in the test set.")

# Step 9: Regression metrics using a small numerical example
print("\nREGRESSION METRICS")
print("------------------")

actual_values = np.array([12., 18., 24., 30.])
predicted_values = np.array([10., 20., 22., 34.])

mae = mean_absolute_error(actual_values, predicted_values)
rmse = np.sqrt(mean_squared_error(actual_values, predicted_values))
r2 = r2_score(actual_values, predicted_values)

print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 3))


import numpy as np
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error

X = np.array([
    [1], [2], [3], [4], [5],
    [6], [7], [8], [9], [10],
    [11], [12], [13], [14], [15]
], dtype=float)

y = np.array([
    12, 15, 18, 22, 27,
    31, 36, 42, 47, 53,
    60, 66, 73, 81, 89
], dtype=float)

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Polynomial Regression": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression()
    )
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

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
        scoring="neg_mean_absolute_error"
    )

    mean_mae = -scores.mean()
    results[name] = mean_mae

    print(name, "Validation MAE:", round(mean_mae, 3))

best_name = min(results, key=results.get)
best_model = models[best_name]

best_model.fit(X_dev, y_dev)

predictions = best_model.predict(X_test)

print("\nSelected model:", best_name)
print("Test MAE:", round(mean_absolute_error(y_test, predictions), 3))
print("Prediction shape:", predictions.shape)
print("Actual test values:", y_test)
print("Predicted test values:", np.round(predictions, 2))

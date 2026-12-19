
import csv
import numpy as np

from sklearn.datasets import load_wine
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression

wine = load_wine()
X_wine = wine.data
y_wine = wine.target

classification_model = make_pipeline(
    StandardScaler(),
    SVC()
)
classification_model.fit(X_wine, y_wine)

X_reg = np.arange(1, 16, dtype=float).reshape(-1, 1)
y_reg = np.array([
    12, 15, 18, 22, 27,
    31, 36, 42, 47, 53,
    60, 66, 73, 81, 89
], dtype=float)

regression_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    LinearRegression()
)
regression_model.fit(X_reg, y_reg)


def classify(values):
    values = np.asarray(values, dtype=float)

    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("Input must contain at least one sample.")

    if values.shape[1] != X_wine.shape[1]:
        raise ValueError("Incorrect number of features.")

    return classification_model.predict(values)


def predict_regression(values):
    values = np.asarray(values, dtype=float)

    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("Input must contain at least one sample.")

    if values.shape[1] != 1:
        raise ValueError("Exactly one feature is required.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Input must contain finite values.")

    if np.any(values < 0):
        raise ValueError("Negative distance is not allowed.")

    return regression_model.predict(values)


test_results = []


def record_test(case_id, input_value, expected, test_function):
    try:
        actual = test_function()
        result = "PASS"
    except Exception as error:
        actual = type(error).__name__ + ": " + str(error)
        result = "FAIL"

    test_results.append([
        case_id,
        input_value,
        expected,
        str(actual),
        result
    ])

    print(case_id, "-", result)
    print("Expected:", expected)
    print("Actual:", actual)
    print()


def check_classification_normal():
    predictions = classify(X_wine[:2])
    assert predictions.shape == (2,)
    assert np.all(np.isin(predictions, wine.target_names.astype(str))) is False or np.all(np.isin(predictions, y_wine))
    return predictions.tolist()


def check_classification_empty():
    try:
        classify(np.empty((0, 13)))
    except ValueError:
        return "ValueError raised correctly"
    raise AssertionError("Empty input was accepted")


def check_classification_single():
    predictions = classify(X_wine[:1])
    assert predictions.shape == (1,)
    return predictions.tolist()


def check_classification_wrong_features():
    try:
        classify(np.zeros((1, 12)))
    except ValueError:
        return "ValueError raised correctly"
    raise AssertionError("Incorrect feature count was accepted")


def check_regression_normal():
    predictions = predict_regression(np.array([[3.0], [8.0]]))
    assert predictions.shape == (2,)
    assert np.all(np.isfinite(predictions))
    return np.round(predictions, 2).tolist()


def check_regression_empty():
    try:
        predict_regression(np.empty((0, 1)))
    except ValueError:
        return "ValueError raised correctly"
    raise AssertionError("Empty input was accepted")


def check_regression_single():
    predictions = predict_regression(np.array([[5.0]]))
    assert predictions.shape == (1,)
    return np.round(predictions, 2).tolist()


def check_regression_zero():
    predictions = predict_regression(np.array([[0.0]]))
    assert predictions.shape == (1,)
    assert np.all(np.isfinite(predictions))
    return np.round(predictions, 2).tolist()


def check_regression_negative():
    try:
        predict_regression(np.array([[-2.0]]))
    except ValueError:
        return "ValueError raised correctly"
    raise AssertionError("Negative input was accepted")


def check_regression_duplicate():
    predictions = predict_regression(np.array([[4.0], [4.0]]))
    assert predictions.shape == (2,)
    assert predictions[0] == predictions[1]
    return np.round(predictions, 2).tolist()


record_test(
    "CLS-NORMAL", "Two Wine samples",
    "Two valid class predictions", check_classification_normal
)

record_test(
    "CLS-EMPTY", "Empty classification input",
    "ValueError", check_classification_empty
)

record_test(
    "CLS-SINGLE", "One Wine sample",
    "One valid class prediction", check_classification_single
)

record_test(
    "CLS-WRONG-FEATURES", "One sample with 12 features",
    "ValueError", check_classification_wrong_features
)

record_test(
    "REG-NORMAL", "Inputs 3 and 8",
    "Two finite predictions", check_regression_normal
)

record_test(
    "REG-EMPTY", "Empty regression input",
    "ValueError", check_regression_empty
)

record_test(
    "REG-SINGLE", "Input 5",
    "One finite prediction", check_regression_single
)

record_test(
    "REG-ZERO", "Input 0",
    "One finite prediction", check_regression_zero
)

record_test(
    "REG-NEGATIVE", "Input -2",
    "ValueError", check_regression_negative
)

record_test(
    "REG-DUPLICATE", "Two inputs with value 4",
    "Two equal predictions", check_regression_duplicate
)

with open("tests/test_report.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Case ID",
        "Input",
        "Expected Behavior",
        "Actual Behavior",
        "Result"
    ])
    writer.writerows(test_results)

print("Total tests:", len(test_results))
print("Passed:", sum(row[4] == "PASS" for row in test_results))
print("Failed:", sum(row[4] == "FAIL" for row in test_results))
print("Test report saved to tests/test_report.csv")

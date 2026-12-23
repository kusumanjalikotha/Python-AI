import csv
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

wine = load_wine()
X, y = wine.data, wine.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X_train, y_train)

results = []

def record_test(case_id, description, expected, actual, passed):
    results.append({
        "Case ID": case_id,
        "Input": description,
        "Expected Behavior": expected,
        "Actual Behavior": actual,
        "Result": "PASS" if passed else "FAIL"
    })

# Test 1: Normal prediction
try:
    prediction = model.predict(X_test[:1])
    passed = len(prediction) == 1 and prediction[0] in [0, 1, 2]
    record_test(
        "TC01",
        "One valid Wine dataset sample",
        "One valid class prediction",
        f"Prediction: {prediction[0]}",
        passed
    )
except Exception as error:
    record_test("TC01", "One valid sample", "Valid prediction", str(error), False)

# Test 2: Multiple predictions
try:
    predictions = model.predict(X_test[:5])
    passed = len(predictions) == 5
    record_test(
        "TC02",
        "Five valid Wine dataset samples",
        "Five predictions",
        f"Predictions returned: {len(predictions)}",
        passed
    )
except Exception as error:
    record_test("TC02", "Five valid samples", "Five predictions", str(error), False)

# Test 3: Invalid feature count
try:
    model.predict(np.zeros((1, 5)))
    record_test(
        "TC03",
        "Input with only 5 features",
        "Reject input with incorrect feature count",
        "Prediction unexpectedly accepted",
        False
    )
except ValueError as error:
    record_test(
        "TC03",
        "Input with only 5 features",
        "Reject input with incorrect feature count",
        "ValueError raised as expected",
        True
    )
except Exception as error:
    record_test(
        "TC03",
        "Input with only 5 features",
        "Reject input with incorrect feature count",
        type(error).__name__,
        False
    )

# Test 4: Empty input
try:
    model.predict(np.empty((0, 13)))
    record_test(
        "TC04",
        "Empty input with 13 features",
        "Reject empty input",
        "Prediction unexpectedly accepted",
        False
    )
except ValueError as error:
    record_test(
        "TC04",
        "Empty input with 13 features",
        "Reject empty input",
        "ValueError raised as expected",
        True
    )
except Exception as error:
    record_test(
        "TC04",
        "Empty input with 13 features",
        "Reject empty input",
        type(error).__name__,
        False
    )

# Save the actual test results
with open("tests/test_report.csv", "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("TEST REPORT")
print("-----------")

for result in results:
    print(result["Case ID"], "-", result["Result"], "-", result["Actual Behavior"])

print("\nTotal tests:", len(results))
print("Passed:", sum(r["Result"] == "PASS" for r in results))
print("Failed:", sum(r["Result"] == "FAIL" for r in results))
print("\nTest report saved to tests/test_report.csv")

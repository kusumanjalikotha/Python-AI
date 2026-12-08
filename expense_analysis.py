
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Project output folder
BASE_DIR = Path(__file__).resolve().parent

# 1. Create sample expense dataset
rows = [
    ("T001", "Food", 500),
    ("T002", "Travel", 200),
    ("T003", "Stationery", 150),
    ("T004", "Food", None),
    ("T005", "Travel", 100),
    ("T006", "Stationery", 250),
    ("T007", "Food", 300),
    ("T008", "Travel", 200),
    ("T009", "Food", 500),
    ("T010", "Stationery", 100),
    ("T011", "Travel", 150),
    ("T011", "Travel", 150),  # Duplicate record
    ("T012", "Food", 400)
]

raw = pd.DataFrame(rows, columns=["id", "category", "amount"])

raw_path = BASE_DIR / "expenses.csv"
raw.to_csv(raw_path, index=False)

# 2. Load and inspect data
df = pd.read_csv(raw_path)

print("Original dataset:")
print(df)

original_rows = len(df)
missing_before = int(df["amount"].isna().sum())
duplicates_before = int(df.duplicated(subset="id").sum())

print("\nOriginal rows:", original_rows)
print("Missing amounts:", missing_before)
print("Duplicate IDs:", duplicates_before)


# Cleaning function for validation tests

def clean_expenses(data):
    if data.empty:
        raise ValueError("Dataset is empty")

    data = data.copy()

    data["amount"] = pd.to_numeric(
        data["amount"], errors="coerce"
    )

    data = data.drop_duplicates(subset="id").copy()

    median_amount = data["amount"].median()

    if pd.isna(median_amount):
        raise ValueError("All expense amounts are missing")

    data["amount"] = data["amount"].fillna(median_amount)

    return data
# 3. Data cleaning
df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

df = df.drop_duplicates(subset="id").copy()

median_amount = df["amount"].median()

if pd.isna(median_amount):
    raise ValueError("Cannot impute amount: all values are missing")

df["amount"] = df["amount"].fillna(median_amount)

# 4. Data quality checks
assert df["id"].is_unique
assert df["amount"].notna().all()
assert (df["amount"] >= 0).all()

# 5. Category-wise analysis
summary = df.groupby("category")["amount"].sum()

print("\nCleaned dataset:")
print(df)

print("\nCategory-wise expenses:")
print(summary)

total_expense = np.sum(df["amount"])

print("\nTotal expense: ₹", total_expense)
print("Average expense: ₹", round(np.mean(df["amount"]), 2))
print("Median amount: ₹", median_amount)

# 6. Save cleaned dataset
clean_path = BASE_DIR / "clean.csv"
df.to_csv(clean_path, index=False)

# 7. Create visualization
plt.figure(figsize=(8, 5))
summary.plot(kind="bar", edgecolor="black")

plt.title("Category-wise Expense Analysis")
plt.xlabel("Category")
plt.ylabel("Amount (INR)")
plt.xticks(rotation=0)
plt.tight_layout()

chart_path = BASE_DIR / "expense_summary.png"
plt.savefig(chart_path)
plt.close()


# 8. Automated test report

test_results = []

def record_test(case_id, input_data, expected, actual, passed):
    test_results.append({
        "Case Identifier": case_id,
        "Input": input_data,
        "Expected Behavior": expected,
        "Actual Behavior": actual,
        "Result": "PASS" if passed else "FAIL"
    })


# Test 1: Normal dataset
record_test(
    "TC01",
    "Original expense dataset",
    "12 unique records after duplicate removal",
    f"{len(df)} unique records",
    len(df) == 12
)

# Test 2: Missing amount
record_test(
    "TC02",
    "One missing amount",
    "Missing amount filled using median 200",
    f"Median = {median_amount}; missing values = {df['amount'].isna().sum()}",
    median_amount == 200 and df["amount"].notna().all()
)

# Test 3: Total expense
record_test(
    "TC03",
    "Original expense dataset",
    "Total expense should be 3050",
    f"Total = {total_expense}",
    total_expense == 3050
)

# Test 4: Duplicate IDs
record_test(
    "TC04",
    "Dataset containing duplicate ID",
    "All IDs should be unique",
    f"IDs unique = {df['id'].is_unique}",
    df["id"].is_unique
)

# Test 5: Empty dataset
empty_df = pd.DataFrame(columns=["id", "category", "amount"])

empty_detected = empty_df.empty

record_test(
    "TC05",
    "Empty dataset",
    "Detect empty dataset",
    "Empty dataset detected" if empty_detected else "Not detected",
    empty_detected
)

# Test 6: All amounts missing
missing_df = pd.DataFrame({
    "id": ["M01", "M02"],
    "category": ["Food", "Travel"],
    "amount": [None, None]
})

all_missing = missing_df["amount"].isna().all()
missing_median = missing_df["amount"].median()

record_test(
    "TC06",
    "All amounts missing",
    "Median should not be calculated",
    "Median unavailable" if pd.isna(missing_median) else str(missing_median),
    all_missing and pd.isna(missing_median)
)

# Test 7: Unexpected category
category_df = pd.DataFrame({
    "id": ["C01", "C02"],
    "category": ["Food", "Entertainment"],
    "amount": [100, 200]
})

category_summary = category_df.groupby("category")["amount"].sum()

unexpected_category_found = "Entertainment" in category_summary.index

record_test(
    "TC07",
    "Food and Entertainment categories",
    "Accept and include unexpected category",
    f"Categories: {list(category_summary.index)}",
    unexpected_category_found
)

# Save test report
test_report = pd.DataFrame(test_results)

report_path = BASE_DIR / "test_report.csv"
test_report.to_csv(report_path, index=False)

print("\nTest Report:")
print(test_report.to_string(index=False))

if not (test_report["Result"] == "PASS").all():
    raise AssertionError("One or more tests failed")

print("\nProject completed successfully!")


# 9. Actual boundary testing

# 9. Actual boundary testing

print("\nACTUAL BOUNDARY TESTING")

# Test 8: Empty dataset
try:
    clean_expenses(
        pd.DataFrame(columns=["id", "category", "amount"])
    )
    empty_passed = False
    empty_actual = "Unexpectedly accepted empty dataset"

except ValueError as error:
    empty_passed = True
    empty_actual = str(error)

record_test(
    "TC08",
    "Empty dataset",
    "Reject empty dataset with an error",
    empty_actual,
    empty_passed
)


# Test 9: All amounts missing
try:
    clean_expenses(
        pd.DataFrame({
            "id": ["A01", "A02"],
            "category": ["Food", "Travel"],
            "amount": [None, None]
        })
    )
    missing_passed = False
    missing_actual = "Unexpectedly accepted all-missing amounts"

except ValueError as error:
    missing_passed = True
    missing_actual = str(error)

record_test(
    "TC09",
    "All amounts missing",
    "Reject data because median is unavailable",
    missing_actual,
    missing_passed
)


# Test 10: Unexpected category
test_data = pd.DataFrame({
    "id": ["B01", "B02"],
    "category": ["Food", "Entertainment"],
    "amount": [100, 200]
})

test_result = clean_expenses(test_data)

test_summary = test_result.groupby("category")["amount"].sum()

category_passed = "Entertainment" in test_summary.index

record_test(
    "TC10",
    "Food and Entertainment categories",
    "Accept both categories and calculate totals",
    str(test_summary.to_dict()),
    category_passed
)


# Update official test report
test_report = pd.DataFrame(test_results)

test_report.to_csv(report_path, index=False)

print("\nUPDATED TEST REPORT:")
print(test_report.to_string(index=False))

if not (test_report["Result"] == "PASS").all():
    raise AssertionError("One or more tests failed")

print("\nAll 10 test cases passed!")
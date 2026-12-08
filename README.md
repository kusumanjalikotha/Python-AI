
# Independent Lab: Expense Analysis

## 1. Project Purpose

This project analyzes fictional expense records using Python, Pandas,
NumPy and Matplotlib.

It demonstrates data loading, data cleaning, missing-value handling,
duplicate removal, category-wise analysis, visualization and testing.

## 2. Technologies Used

- Python 3
- Pandas
- NumPy
- Matplotlib

## 3. Dataset Description

The dataset contains 13 original expense records with:

- Expense ID
- Expense category
- Expense amount

Data quality issues intentionally included:

- One missing amount
- One duplicate expense ID
- Two different IDs with the same amount

The data is fictional and created for learning purposes.

## 4. Data Cleaning Method

1. Load the original CSV file.
2. Convert expense amounts into numeric values.
3. Remove duplicate records using the expense ID.
4. Calculate the median of available expense amounts.
5. Replace missing amounts with the median.
6. Validate that IDs are unique and amounts are non-negative.

Median imputation is used as a demonstration policy.
Imputed expenses are estimates, not verified accounting values.

## 5. Analysis Results

Original records: 13
Duplicate records removed: 1
Missing amounts: 1
Cleaned records: 12
Median amount: ₹200
Total expense: ₹3050

Category-wise totals:

- Food: ₹1900
- Stationery: ₹500
- Travel: ₹650

## 6. Testing

Ten test cases were executed.

They cover:

- Duplicate removal
- Missing-value handling
- Total expense validation
- Unique ID validation
- Empty dataset rejection
- All-missing amount rejection
- Unexpected category acceptance
- Normal dataset processing

All 10 test cases passed in the recorded run.

The test results are saved in test_report.csv.

## 7. Boundary Testing

An empty dataset is rejected with a meaningful error.

A dataset with all amounts missing is rejected because
a median cannot be calculated.

An unexpected category such as Entertainment is accepted
and included in category-wise totals.

## 8. Controlled Variation

A new sale was added in Guided Practice 1.5.
The revenue for category B increased from 100 to 160,
and total revenue increased from 240 to 300.

In the expense lab, an additional Entertainment category
was tested. It was accepted without modifying the original
expense dataset.

## 9. How to Run

Create and activate a virtual environment:

    python -m venv .venv

Windows PowerShell:

    .venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install numpy pandas matplotlib seaborn

Run the independent lab:

    python 06_Independent_Lab/expense_analysis.py

Run guided practice:

    python 06_Guided_Practice/guided_practice.py

## 10. Output Files

- expenses.csv: Original expense records.
- clean.csv: Cleaned expense records.
- expense_summary.png: Category-wise expense chart.
- test_report.csv: Automated test results.

## 11. Limitations

The dataset is fictional and small.

Median imputation may not represent the actual missing
expense amount.

The results are intended for educational data-analysis
practice and not financial accounting.

# Week 03 – Supervised Machine Learning

## 1. Project Overview

This project explores supervised machine learning using classification and regression techniques.

The main objectives are:
- Understand the difference between classification and regression.
- Compare multiple machine learning algorithms.
- Evaluate models using validation data.
- Select the best-performing model.
- Evaluate the selected model using held-out test data.
- Perform boundary testing and record the results.

## 2. Datasets Used

### Classification Dataset
- Dataset: Wine dataset
- Source: Built-in Scikit-learn dataset (`sklearn.datasets.load_wine`)
- Features: 13 numerical features
- Target: Three wine classes
- Total samples: 178

### Regression Dataset
- Dataset: Synthetic numerical dataset created directly in Python.
- Input: Numerical values from 1 to 15.
- Target: Corresponding numerical values representing a sample relationship.
- Total samples: 15

No external dataset download is required.

## 3. Algorithms Implemented

### Classification
1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)

StandardScaler is included inside each machine learning pipeline.

### Regression
1. Dummy Regressor
2. Linear Regression
3. Polynomial Regression

Polynomial regression was evaluated with degrees 1, 2 and 3.

## 4. Model Evaluation Results

### Classification Results

| Algorithm | Validation Macro F1 |
|---|---:|
| Logistic Regression | 0.978 |
| KNN | 0.956 |
| SVM | 0.992 |

Selected model: SVM

- Test accuracy: 0.978
- Test macro F1: 0.976

### Regression Results

| Algorithm | Validation MAE |
|---|---:|
| Dummy Regressor | 23.478 |
| Linear Regression | 2.874 |
| Polynomial Regression | 0.504 |

Selected model: Polynomial Regression

- Test MAE: 0.301

### Polynomial Degree Comparison

| Polynomial Degree | Validation MAE |
|---|---:|
| 1 | 2.874 |
| 2 | 0.504 |
| 3 | 0.622 |

Degree 2 produced the lowest validation error.

## 5. Testing

A separate testing script was created to check normal inputs, boundary cases and invalid inputs.

Total test cases: 10

- Passed: 10
- Failed: 0

Test cases include:
- Normal classification input
- Empty classification input
- Single classification input
- Incorrect classification feature count
- Normal regression input
- Empty regression input
- Single regression input
- Zero regression input
- Negative regression input
- Duplicate regression input

Detailed results are available in `tests/test_report.csv`.

## 6. Project Structure

```text
Week-03/
│
├── walkthrough/
│   ├── lesson.py
│   ├── supervised_comparison.py
│   └── prediction_contract.py
│
├── classification/
│   └── classification_comparison.py
│
├── regression/
│   └── regression_comparison.py
│
├── tests/
│   ├── run_tests.py
│   └── test_report.csv
│
├── outputs/
│   ├── walkthrough_output.txt
│   ├── supervised_comparison_output.txt
│   ├── prediction_contract_output.txt
│   ├── classification_output.txt
│   ├── regression_output.txt
│   └── comparison_graphs.png
│
├── README.md
└── requirements.txt
```

## 7. Installation and Execution

### Requirements

- Python 3.11
- NumPy
- Scikit-learn
- Matplotlib

### Environment Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

### Execute the Programs

Run the walkthrough programs:

```powershell
python .\walkthrough\lesson.py
python .\walkthrough\supervised_comparison.py
python .\walkthrough\prediction_contract.py
```

Run classification:

```powershell
python .\classification\classification_comparison.py
```

Run regression:

```powershell
python .\regression\regression_comparison.py
```

Run testing:

```powershell
python .\tests\run_tests.py
```

Generate comparison graphs:

```powershell
python visualization/comparison_graphs.py
```

## 8. Observations and Limitations

- Classification predicts categories, whereas regression predicts numerical values.
- SVM achieved the highest validation macro F1 among the classification models.
- Polynomial Regression achieved lower validation MAE than the Dummy and Linear Regression models.
- Increasing polynomial degree does not always improve model performance.
- Validation data was used for model selection, and held-out test data was used for final evaluation.
- The datasets are small, especially the synthetic regression dataset.
- Results from synthetic data should not be treated as evidence of real-world prediction performance.
- The separate testing script checks input validation and prediction behaviour using independently fitted models.

## 9. Conclusion

This project demonstrates the implementation and comparison of supervised machine learning algorithms.

Classification and regression models were evaluated using validation metrics, selected models were evaluated on held-out examples, and boundary tests were performed.

The project also demonstrates the importance of data splitting, model pipelines, evaluation metrics and reproducible testing.
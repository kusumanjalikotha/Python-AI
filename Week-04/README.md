# Week-04: Evaluation and Decision Tree

## 1. Overview

This practical focuses on evaluating machine learning models using classification and regression metrics. It demonstrates decision-tree evaluation, model comparison, hyperparameter tuning and testing using Python and Scikit-learn.

## 2. Objectives

- Understand training and validation performance.
- Compare decision trees with different maximum depths.
- Perform hyperparameter tuning using GridSearchCV.
- Evaluate a selected model using unseen test data.
- Understand confusion matrices and classification reports.
- Calculate precision, recall, F1-score and accuracy.
- Calculate regression metrics such as MAE, RMSE and R-squared.
- Perform basic model testing.

## 3. Dataset Description

The experiment uses the built-in Wine dataset provided by Scikit-learn.

- Total samples: 178
- Number of features: 13
- Number of classes: 3
- Development samples: 142
- Test samples: 36
- Test size: 20%
- Random state: 42

The dataset contains numerical chemical measurements used to classify wine into three categories.

## 4. Project Structure

```text
Week-04/
│
├── walkthrough/
│   ├── lesson.py
│   ├── metrics_workshop.py
│   └── tree_depth.py
│
├── decision_tree/
│   └── wine_tree_experiment.py
│
├── outputs/
│   ├── lesson_output.txt
│   ├── metrics_workshop_output.txt
│   ├── tree_depth_output.txt
│   └── wine_tree_experiment_output.txt
│
├── tests/
│   ├── run_tests.py
│   └── test_report.csv
│
├── PLAN.md
├── requirements.txt
└── README.md
```

## 5. Experiments Performed

### Experiment 1: Decision Tree Depth Comparison

Compared decision-tree models with maximum depths of 1, 2, 4 and unlimited depth using five-fold cross-validation.

The training and validation F1-scores were calculated to understand model performance and identify possible overfitting.

### Experiment 2: Independent Decision Tree Evaluation

Compared decision-tree models with depths 1, 3 and 5 using five-fold stratified cross-validation.

### Experiment 3: Hyperparameter Tuning

GridSearchCV was used to identify a suitable decision-tree configuration.

Parameters considered:

- max_depth: 1, 3, 5 and None
- min_samples_leaf: 1, 2 and 4

The best configuration was selected using development data.

### Experiment 4: Final Model Evaluation

The selected decision-tree model was evaluated using the held-out test dataset.

Evaluation metrics include:

- Accuracy
- Macro F1-score
- Confusion matrix
- Precision
- Recall
- Classification report

### Experiment 5: Classification Error Analysis

One incorrectly classified test sample was inspected by comparing its actual class with the predicted class.

### Experiment 6: Regression Metrics

A small numerical example was used to calculate:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R2)

## 6. Testing

Four test cases were implemented:

- TC01: Prediction using one valid sample.
- TC02: Prediction using multiple valid samples.
- TC03: Input with an incorrect number of features.
- TC04: Empty input.

The actual test results are recorded in `tests/test_report.csv`.

## 7. Dependencies

- Python 3
- NumPy
- Scikit-learn

## 8. Execution Instructions

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Run Walkthrough Programs

```powershell
python .\walkthrough\lesson.py
python .\walkthrough\metrics_workshop.py
python .\walkthrough\tree_depth.py
```

### Run the Independent Experiment

```powershell
python .\decision_tree\wine_tree_experiment.py
```

### Run Test Cases

```powershell
python .\tests\run_tests.py
```

## 9. Data Provenance

The Wine dataset is obtained from the Scikit-learn library using `sklearn.datasets.load_wine()`.

## 10. Limitations

- The dataset contains a relatively small number of samples.
- Model performance depends on the selected parameters and data split.
- A good result on this dataset does not guarantee the same performance on real-world datasets.
- Decision trees may overfit when their depth is not properly controlled.

## 11. Conclusion

This practical demonstrates the evaluation of machine learning models using decision trees and different performance metrics. It provides hands-on experience with cross-validation, hyperparameter tuning, confusion matrices, classification reports, regression metrics and basic model testing.

The experiments help develop an understanding of model performance, generalization and the importance of evaluating machine learning models using unseen data.
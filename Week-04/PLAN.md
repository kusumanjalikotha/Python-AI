# Week-04 Independent Practical Plan

## 1. Input
- Dataset: Wine dataset from Scikit-learn.
- Total samples: 178.
- Features: 13 numerical features.
- Classes: 3 wine categories.
- Split: 80% development data and 20% test data.
- Random state: 42.
- Stratified splitting will preserve class proportions.

## 2. Expected Output
- Training and validation F1 scores for decision trees with depths 1, 3 and 5.
- Best hyperparameters from a depth and minimum-leaf-size grid search.
- Confusion matrix for the held-out test data.
- Precision, recall and F1-score for each class.
- Final test accuracy and macro F1-score.
- Explanation of at least one incorrectly classified sample.
- Regression metrics: MAE, RMSE and R2.

## 3. Operations
1. Load the Wine dataset.
2. Split the data into development and test sets.
3. Compare decision-tree depths 1, 3 and 5 using five-fold cross-validation.
4. Perform grid search using max_depth and min_samples_leaf.
5. Select the best model using development data only.
6. Evaluate the selected model on the held-out test data.
7. Display and inspect the confusion matrix and classification report.
8. Identify one classification error.
9. Calculate regression metrics using a small numerical example.

## 4. Dependencies
- Python 3
- NumPy
- Scikit-learn

## 5. Testing
- Verify that the confusion matrix total equals the test sample count.
- Manually check one class precision and recall.
- Check MAE using the supplied numerical example.
- Test normal and invalid model inputs.

## 6. Data Provenance and Limitations
- The Wine dataset is a built-in dataset provided by Scikit-learn.
- Results depend on the selected split and cross-validation configuration.
- The small dataset may not represent every real-world classification problem.

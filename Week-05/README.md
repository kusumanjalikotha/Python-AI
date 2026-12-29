

\# Week 05: Ensemble Learning and Customer Shopping Group Analysis



\## 1. Project Overview



This project explores ensemble learning and unsupervised clustering using Python and Scikit-learn.



It contains three practical experiments:



1\. Comparison of Decision Tree, Random Forest, AdaBoost and Gradient Boosting.

2\. Customer shopping group analysis using K-Means, Hierarchical Clustering and DBSCAN.

3\. Comparison of Decision Tree and Random Forest on the Iris dataset.



\## 2. Project Objectives



\- Understand ensemble learning techniques.

\- Compare classification models using cross-validation.

\- Generate and analyse synthetic shopping data.

\- Apply feature scaling before clustering.

\- Compare different clustering algorithms.

\- Visualise clusters using PCA.

\- Study the effect of changing the DBSCAN eps parameter.

\- Compare a single Decision Tree with a Random Forest.



\## 3. Project Structure



```text

Week-05/

|

|-- walkthrough/

|   |-- lesson.py

|

|-- ensemble/

|   |-- ensemble\_comparison.py

|   |-- iris\_tree\_forest.py

|

|-- clustering/

|   |-- shopping\_data.py

|   |-- shopping\_clustering.py

|

|-- reports/

|   |-- classification\_report.txt

|   |-- clustering\_observations.txt

|

|-- outputs/

|   |-- lesson\_output.txt

|   |-- ensemble\_comparison\_output.txt

|   |-- iris\_tree\_forest\_output.txt

|   |-- shopping\_data\_output.txt

|   |-- shopping\_clustering\_output.txt

|   |-- k-means\_pca.png

|   |-- hierarchical\_pca.png

|   |-- dbscan\_pca.png

|

|-- tests/

|

|-- requirements.txt

|

|-- README.md

```



\## 4. Technologies Used



\- Python

\- NumPy

\- Scikit-learn

\- Matplotlib

\- PCA

\- StandardScaler



\## 5. Dataset Information



\### Wine Dataset



The built-in Scikit-learn Wine dataset is used for classification model comparison.



\### Iris Dataset



The built-in Iris dataset is used to compare Decision Tree and Random Forest classifiers.



\### Synthetic Shopping Dataset



Thirty fictional shopping records are generated using NumPy with a fixed random seed of 42.



Features:

\- Number of visits

\- Spending amount



The synthetic records are used only for demonstrating clustering techniques.



\## 6. Algorithms Used



\### Classification



\- Decision Tree

\- Random Forest

\- AdaBoost

\- Gradient Boosting



\### Clustering



\- K-Means

\- Hierarchical Clustering

\- DBSCAN



\### Dimensionality Reduction



\- Principal Component Analysis (PCA)



\## 7. Installation



Create and activate a virtual environment:



```powershell

python -m venv .venv

.\\.venv\\Scripts\\activate

```



Install dependencies:



```powershell

pip install -r requirements.txt

```



\## 8. Execution



Run the walkthrough:



```powershell

python .\\walkthrough\\lesson.py

```



Run the ensemble comparison:



```powershell

python .\\ensemble\\ensemble\_comparison.py

```



Run the Iris comparison:



```powershell

python .\\ensemble\\iris\_tree\_forest.py

```



Generate shopping data:



```powershell

python .\\clustering\\shopping\_data.py

```



Run clustering comparison:



```powershell

python .\\clustering\\shopping\_clustering.py

```



\## 9. Evaluation



Classification models are evaluated using macro F1-score and cross-validation.



The Iris experiment uses accuracy and macro F1-score.



Clustering is evaluated by examining cluster assignments, cluster counts, noise points and PCA visualisations.



\## 10. Data Provenance



The Wine and Iris datasets are obtained from Scikit-learn's built-in datasets.



Shopping records are synthetically generated using NumPy. The fixed random seed ensures reproducibility.



\## 11. Limitations



\- Synthetic shopping records do not represent actual customer behaviour.

\- Cluster labels are arbitrary.

\- PCA is used for visualisation, not as proof of classification accuracy.

\- Results depend on model parameters and dataset characteristics.



\## 12. Conclusion



This project demonstrates classification using ensemble learning and unsupervised customer grouping using clustering algorithms. It also highlights the importance of preprocessing, evaluation metrics, parameter selection and visualisation.




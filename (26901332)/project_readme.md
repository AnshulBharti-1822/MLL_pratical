# Machine Learning Lab Pratical 2026 — Submission

**Roll Number:** `26201332`

## Repository Structure

```
26201332/
├── Easy.ipynb
├── Moderate.ipynb
├── Hard.ipynb
├── README.md
└── requirements.txt
```

## Environment Setup

Install the required Python packages using:

```
pip install -r requirements.txt
```

## Overview of Notebooks

### 1\. `Code 1.ipynb` — Multi-Class Classification (Glass Identification Dataset)

* **Objective:** Classify glass samples into 6 glass types (`Type`) based on refractive index (`RI`) and 8 oxide chemical weight percentages (`Na`, `Mg`, `Al`, `Si`, `K`, `Ca`, `Ba`, `Fe`).
* **Preprocessing \& EDA:** Duplicate removal, missing-value verification, class distribution analysis, univariate histograms, bivariate scatter plot (`Mg` vs `Al`), and feature correlation heatmap.
* **Model \& Evaluation:** Entropy-based Decision Tree Classifier (`criterion="entropy"`, `max\\\_depth=4`, 80/20 stratified split, `random\\\_state=42`), top-level tree visualization, feature importance ranking, confusion matrix, accuracy, and macro-averaged precision, recall, and F1-score.

### 2\. `Code 2.ipynb` — Regression \& Cross-Validation (Housing Prices Dataset)

* **Objective:** Predict residential house prices (`price`) from structural attributes, amenities, and furnishing status.
* **Preprocessing \& Feature Engineering:** Standardized column names, binary encoding (`yes`/`no` $\\rightarrow$ `1`/`0`) for 6 amenity features, engineered aggregate feature `amenity\\\_count`, and a leak-free `ColumnTransformer` pipeline with `OneHotEncoder(drop="first")` for `furnishingstatus`.
* **Model \& Evaluation:** 5-fold cross-validation (`KFold`, `random\\\_state=42`) tuning `DecisionTreeRegressor` (`max\\\_depth`) against Ordinary Least Squares (`LinearRegression`) and a `DummyRegressor` mean baseline, evaluated on a 20% holdout test set using MAE, RMSE, and $R^2$, along with validation and actual-vs-predicted plots.

### 3\. `Code 3.ipynb` — High-Dimensional Binary Classification \& PCA (Breast Cancer Wisconsin Diagnostic Dataset)

* **Objective:** Classify breast mass cell nuclei features as Malignant (`M = 1`) or Benign (`B = 0`).
* **Preprocessing \& EDA:** Removal of identifier (`id`) and empty columns, duplicate check, target encoding, univariate/bivariate distributions, and correlation heatmap of `\\\_mean` features.
* **Model \& Evaluation:** Leak-free `Pipeline` comparing Linear SVM (`SVC(kernel="linear")`) trained on standardized original features (30 dimensions) versus PCA-reduced features retaining 95% variance. Tuned regularization parameter `C` via 5-fold `StratifiedKFold` `GridSearchCV` optimizing ROC-AUC, and evaluated on the 20% stratified test set using Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and ROC curves.


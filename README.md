# Credit Score Approval Prediction

A machine learning classification project that predicts whether a loan
application is likely to be approved using applicant, financial, and
loan-related information.

## Project Overview

The goal of this project is to build and evaluate classification models
for predicting the `Loan_Approved` target. The notebook explores the
dataset, handles missing values, examines relationships between
features, prepares the data for machine learning, and compares three
classification algorithms.

## Dataset

-   **Dataset file:** `loan_approval_data.csv`
-   **Rows:** 1,000
-   **Columns:** 20
-   **Target column:** `Loan_Approved`
-   **Initial missing values:** 50 in each column (950 non-null values
    per column)

The dataset includes applicant details such as income, age, employment
status, marital status, dependents, credit score, existing loans,
debt-to-income ratio, savings, collateral value, loan amount, loan term,
loan purpose, property area, education level, gender, and employer
category.

> The notebook reads the CSV from
> `/content/sample_data/loan_approval_data.csv` in Google Colab. Update
> the path if you run it in another environment.

## Technologies and Libraries

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   Scikit-learn
-   Google Colab

## Workflow

### 1. Data Loading and Exploration

-   Loaded the CSV dataset using Pandas.
-   Inspected sample records and column data types.
-   Checked missing values using `isnull().sum()`.
-   Reviewed numerical statistics using `describe()`.

### 2. Data Cleaning

Missing values were handled using `SimpleImputer`:

-   Numerical columns: mean imputation.
-   Categorical columns: most-frequent-value imputation.

### 3. Exploratory Data Analysis

The notebook includes visual analysis of:

-   Loan approval class distribution.
-   Gender and education-level counts.
-   Applicant and co-applicant income distributions.
-   Applicant income against loan approval.
-   Credit score, DTI ratio, and savings against loan approval.
-   Credit score and applicant income distributions grouped by approval
    status.

The target distribution in the notebook is approximately:

-   **Not approved:** 70.2%
-   **Approved:** 29.8%

### 4. Feature Preparation and Encoding

-   Removed `Applicant_ID`.
-   Applied label encoding to `Education_Level` and `Loan_Approved`.
-   Set up one-hot encoding for categorical features.
-   Used a `ColumnTransformer` to scale numerical columns with
    `StandardScaler` and encode categorical columns with
    `OneHotEncoder(handle_unknown='ignore')`.

The notebook's final preprocessing step fits the transformer on the
training data and applies the fitted transformer to the test data.

### 5. Correlation Analysis

The notebook calculates and visualizes correlations between numerical
columns.

The strongest correlations with `Loan_Approved` shown in the notebook
include:

  Feature              Correlation
  ------------------ -------------
  Credit_Score              0.4512
  Applicant_Income          0.1198
  DTI_Ratio                -0.4448
  Loan_Amount              -0.1265
  Loan_Term                -0.0866

Correlation indicates association in this dataset; it does not establish
causation.

### 6. Train-Test Split

-   Training set: 80% (800 records)
-   Testing set: 20% (200 records)
-   `random_state=42`

### 7. Model Training and Evaluation

Three classification models were trained and evaluated:

-   Logistic Regression
-   K-Nearest Neighbors (KNN), with `n_neighbors=5`
-   Gaussian Naive Bayes

The notebook reports the following results:

  Model                    Accuracy   Precision   Recall   F1-score
  ---------------------- ---------- ----------- -------- ----------
  Logistic Regression        86.50%      78.33%   77.05%     77.69%
  K-Nearest Neighbors        83.50%      75.00%   68.85%     71.79%
  Gaussian Naive Bayes       85.00%      77.19%   72.13%     74.58%

**Best baseline model:** Logistic Regression, based on the reported
accuracy and F1-score.

Its reported confusion matrix is:

``` text
[[126  13]
 [ 14  47]]
```

## Feature Engineering

The notebook begins an additional feature-engineering section by
creating squared DTI ratio and credit score features and an
income-related feature. However, the exported notebook does not show a
completed evaluation of this feature-engineering experiment. Therefore,
no improvement from feature engineering is claimed here.

## Current Status

The notebook contains data exploration, preprocessing, baseline model
training, and evaluation. It is a machine learning experimentation
project; the supplied notebook does not demonstrate a deployed web
application or a production prediction API.

## How to Run

1.  Open the notebook in Google Colab or Jupyter.

2.  Upload `loan_approval_data.csv` or update the CSV path in the
    notebook.

3.  Install the required libraries if they are not already available:

    ``` bash
    pip install pandas numpy matplotlib seaborn scikit-learn
    ```

4.  Run the notebook cells in order.

## Future Improvements

-   Correct and verify the categorical encoding workflow before model
    training.
-   Use a reproducible scikit-learn pipeline for preprocessing and model
    training.
-   Evaluate models with stratified cross-validation.
-   Tune model hyperparameters.
-   Review class imbalance and consider suitable evaluation metrics.
-   Complete the feature-engineering experiment and compare it against
    the baseline.
-   Add a prediction interface or API if deployment is required.

## Disclaimer

This project is for learning and experimentation. Its predictions should
not be used as the sole basis for real-world lending or credit
decisions.

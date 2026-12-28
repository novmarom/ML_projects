# AntiFraud
# AntiFraud — Credit Card Fraud Detection

## Project Overview

An end-to-end machine learning project for detecting fraudulent credit card transactions. The objective is to estimate transaction-level fraud risk using transaction characteristics and historical customer behavior.

The project addresses several practical challenges in fraud detection: severe class imbalance, temporal data leakage, changing fraud patterns, model selection, and decision threshold optimization under false-positive constraints.

## Dataset

The project uses the [Sparkov Fraud Detection Dataset](https://www.kaggle.com/datasets/kartik2112/fraud-detection).

- Training dataset: 1,296,675 transactions.
- Independent test dataset: 555,719 transactions.
- Observation period: January 2019 – December 2020.
- Target variable: `is_fraud`.
- Fraud prevalence in the independent test set: 0.386%.

## Methodology

### 1. Exploratory Data Analysis

- Data quality and consistency checks.
- Class imbalance and temporal fraud distribution analysis.
- Analysis of transaction amounts, purchase categories, customer characteristics, and transaction frequency.
- Identification of behavioral patterns associated with fraudulent transactions.

### 2. Feature Engineering

Three incremental feature sets were constructed to evaluate the contribution of different sources of information.

| Feature set | Features | Description |
|---|---:|---|
| F0 | 4 | Basic transaction characteristics |
| F1 | 17 | Temporal, demographic, and geographical features |
| F2 | 29 | Extended features including historical customer behavior |

Engineered features include:

- Cyclical time encoding using sine and cosine transformations.
- Customer age at the time of transaction.
- Geographical distance using the Haversine formula.
- Rolling transaction counts and average amounts.
- Transaction amount relative to historical spending.
- Time since the previous transaction.
- First-time merchant and category indicators.

Historical features were calculated using binary search and cumulative sums. Only transactions occurring strictly before the current transaction were used to prevent look-ahead leakage.

### 3. Temporal Validation

An expanding-window cross-validation strategy was implemented to reproduce the chronological nature of real-world fraud detection.

- Three consecutive quarterly validation folds.
- Separate temporal holdout dataset.
- Independent test dataset covering a subsequent period.
- Fold-specific preprocessing to prevent information leakage.

Average Precision (AP) was selected as the primary evaluation metric due to severe class imbalance.

### 4. Model Selection and Optimization

The following models were evaluated:

- Dummy Classifier
- Logistic Regression
- Random Forest
- LightGBM
- Class-weighted LightGBM
- XGBoost
- CatBoost

Hyperparameter optimization included Random Search and Optuna with the Tree-structured Parzen Estimator (TPE).

The final model combines optimized XGBoost and CatBoost predictions through equally weighted logit averaging.

### 5. Threshold Optimization

Two decision strategies were evaluated:

- Maximization of the F1-score.
- Maximization of Recall under a False Positive Rate constraint of 0.1%.

Thresholds were selected using historical validation data and subsequently evaluated on later periods without adjustment.

### 6. Model Interpretability and Error Analysis

- SHAP-based feature importance analysis.
- False-positive and false-negative analysis across transaction segments.
- Evaluation of performance on previously observed and unseen cards.
- Assessment of threshold stability over time.
- Money Recall analysis to measure the proportion of fraudulent transaction value detected.

## Results

### Impact of Feature Engineering

| Feature set | Mean Average Precision |
|---|---:|
| F0 — Basic features | 0.659 |
| F1 — Extended transaction features | 0.841 |
| F2 — Behavioral features | 0.953 |

Historical transaction features substantially improved fraud detection performance across all three validation periods.

### Final Ensemble Performance

| Metric | Holdout | Independent Test |
|---|---:|---:|
| Average Precision | 0.9849 | 0.9711 |
| F1-score | 0.9555 | 0.9313 |
| Precision | 96.99% | 95.40% |
| Recall | 94.15% | 90.96% |
| False Positive Rate | 0.0172% | 0.0170% |

Mean cross-validation Average Precision: **0.9790**.

Independent test ROC-AUC: **0.9992**.

### Operational Trade-offs

The independent test dataset contains 2,145 fraudulent transactions.

| Metric | F1-optimized threshold | FPR-constrained threshold |
|---|---:|---:|
| Decision threshold | 0.3727 | 0.0791 |
| Detected fraudulent transactions | 1,951 | 2,045 |
| Missed fraudulent transactions | 194 | 100 |
| False positives | 94 | 363 |
| Money Recall | 94.86% | 97.99% |

Lowering the decision threshold increased fraud detection coverage at the cost of additional manual reviews.

## Key Findings

- Historical customer behavior provides substantial predictive value beyond individual transaction characteristics.
- Combining XGBoost and CatBoost improves ranking performance compared with either individual optimized model, although the improvement on the independent test set is marginal.
- Temporal validation provides a more realistic evaluation framework than random train-test splitting.
- Decision threshold selection directly affects fraud detection coverage and operational workload.
- Fixed thresholds require ongoing monitoring because false-positive rates can change over time.

## Limitations

- The dataset is synthetic; performance on real banking transactions may differ.
- Previously unseen cards exhibit an artificial fraud distribution in the dataset.
- Validation folds were reused for model and hyperparameter selection, making independent test evaluation particularly important.
- Probability calibration requires further investigation before predicted scores can be used to estimate expected financial losses.
- Actual fraud prevention costs and manual review costs are unavailable.

## Technology Stack

- **Language:** Python
- **Data processing:** NumPy, Pandas, PyArrow
- **Machine learning:** Scikit-learn, LightGBM, XGBoost, CatBoost
- **Hyperparameter optimization:** Optuna
- **Model interpretability:** SHAP
- **Visualization:** Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## Reproducibility

The notebook contains the complete experimental pipeline, including dataset loading through KaggleHub, exploratory analysis, feature engineering, model training, hyperparameter optimization, ensemble construction, and final evaluation.

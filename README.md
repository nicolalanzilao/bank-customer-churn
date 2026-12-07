# Bank Customer Churn Prediction

Predicting which customers will leave a bank, comparing a **Random Forest** baseline with **stochastic XGBoost**, and explaining the final model with **SHAP**.

The focus is on a sound evaluation protocol for an imbalanced problem (about 20% churners): a single untouched test set, a threshold-independent metric for model selection, and a decision threshold chosen without looking at the test data.

## Results

Both models share the same split, cross-validation, metric and threshold rule (recall ≥ 0.75 on out-of-fold predictions).

| Metric | Random Forest | XGBoost |
| --- | --- | --- |
| PR-AUC, 5-fold CV | 0.693 | 0.707 |
| PR-AUC, test | 0.706 | 0.720 |
| ROC-AUC, test | 0.872 | 0.877 |
| Churners caught / missed (test, 407 in total) | 304 / 103 | 312 / 95 |
| False alarms (test) | 287 | 288 |
| Recall / precision on churners (test) | 0.75 / 0.51 | 0.77 / 0.52 |

A random model would reach a PR-AUC of about 0.20 (the share of churners).

XGBoost improves on the baseline by about 0.014 PR-AUC, consistently in cross-validation and on the test set. The gain is small compared with the fold-to-fold variability (about 0.02), which suggests both models are close to the limit of what these features can predict. In practice, the final model catches about 3 churners out of 4, and about half of the customers it flags actually leave.

## What drives churn

![SHAP beeswarm](reports/figures/shap_beeswarm.png)

- **Age** is the strongest driver and is clearly non-monotonic: risk is low below about 40, peaks between about 50 and 60, and drops again for the oldest customers. Around the peak the effect is stronger for inactive customers.
- **Number of products** has a U-shaped effect: 2 products is the most loyal profile, 3-4 products the riskiest by far. Every one of the 60 customers with 4 products churned, an anomaly that may reflect how the dataset was built.
- **Inactive customers** and **customers in Germany** are more likely to leave.
- **Salary, tenure and owning a credit card** have practically no effect.

<p>
  <img src="reports/figures/shap_dependence_age.png" width="49%" alt="SHAP dependence plot for age">
  <img src="reports/figures/shap_dependence_products_number.png" width="49%" alt="SHAP dependence plot for number of products">
</p>

Individual predictions can be broken down feature by feature. For example, this churner was flagged mainly because of their age and country, despite being an active customer:

![SHAP waterfall of a caught churner](reports/figures/shap_waterfall_true_positive.png)

Missed churners tend to have profiles that look loyal given the available data (for example active customers with 2 products), so a more complex model would hardly recover them: a real improvement would need new information such as complaints, customer-service contacts or changes in activity over time.

SHAP values describe how the model reasons, not causal effects. The model also uses gender as a predictor, which would require a fairness review before any real use.

## Methodology

1. **Data preparation** (`src/data_preparation.py`): drop the customer identifier, encode gender as 0/1, one-hot encode country.
2. **Split**: stratified 80/20 train/test split. The test set is used only once, for the final evaluation.
3. **Model selection**: hyperparameters tuned with stratified 5-fold cross-validation, maximising **PR-AUC**, which does not depend on the threshold and suits imbalanced classes.
   - Random Forest: grid search with `class_weight="balanced"`.
   - XGBoost: randomized search over 60 combinations with `scale_pos_weight`, including row and column subsampling (stochastic gradient boosting); then a lower learning rate with early stopping on the same folds to choose the number of trees.
4. **Decision threshold**: the highest threshold reaching recall ≥ 0.75 on out-of-fold training probabilities.
5. **Interpretation**: permutation importance for the baseline; SHAP beeswarm, waterfall and dependence plots for XGBoost.

Class weighting shifts the predicted probabilities upwards (the average is about 0.5 against a real churn rate of 20%), so they are used to rank customers by risk rather than as calibrated probabilities.

## Project structure

```
bank-customer-churn/
├── data/
│   ├── raw/                  # original dataset
│   └── processed/            # cleaned dataset used by the models
├── notebooks/
│   ├── 01_random_forest_baseline.ipynb
│   └── 02_xgboost_shap.ipynb
├── reports/
│   ├── figures/              # plots saved by the notebooks
│   └── *_test_metrics.json   # test metrics of each model
├── src/
│   ├── config.py             # paths and shared constants
│   ├── data_preparation.py   # cleaning and train/test split
│   └── evaluation.py         # CV setup, threshold selection, metrics and plots
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/nicolalanzilao/bank-customer-churn.git
cd bank-customer-churn
pip install -r requirements.txt
```

Then run the notebooks in order: `01_random_forest_baseline.ipynb` creates the processed dataset and saves the baseline metrics that `02_xgboost_shap.ipynb` uses for the comparison. The processed dataset can also be built on its own with `python -m src.data_preparation`.

## Data

The dataset (10,000 customers, 12 columns) comes from Kaggle and is distributed under the Open Database License, with its contents under the Database Contents License. See [`data/README.md`](data/README.md) for the source, column descriptions and license details.

## Tech stack

Python, pandas, scikit-learn, XGBoost, SHAP, matplotlib, seaborn.

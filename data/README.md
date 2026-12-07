# Data

## Source

**Bank Customer Churn Prediction** dataset, published on Kaggle: https://www.kaggle.com/datasets/bhuviranga/customer-churn-data

## Files

| File | Description |
| --- | --- |
| `raw/Bank_Customer_Churn_Prediction.csv` | Original dataset, unchanged |
| `processed/bank_customer_churn_clean.csv` | Cleaned dataset used by the models, created by `src/data_preparation.py` |

The processed file differs from the raw one only in these steps: `customer_id` is removed, `gender` is encoded as 0 (Female) / 1 (Male), and `country` is one-hot encoded into `country_Germany` and `country_Spain` (France is the reference category).

## Columns

| Column | Description |
| --- | --- |
| `customer_id` | Customer identifier (raw file only) |
| `credit_score` | Credit score |
| `country` | Country of residence: France, Germany or Spain |
| `gender` | Female or Male |
| `age` | Age in years |
| `tenure` | Years as a customer of the bank |
| `balance` | Account balance |
| `products_number` | Number of bank products held (1-4) |
| `credit_card` | Whether the customer has a credit card (1 = yes) |
| `active_member` | Whether the customer is an active member (1 = yes) |
| `estimated_salary` | Estimated yearly salary |
| `churn` | Target: whether the customer left the bank (1 = yes) |

The original dataset does not document exactly how `active_member` and `products_number` are defined.

## License

The dataset is made available under the [Open Database License (ODbL) v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Its individual contents are licensed under the [Database Contents License (DbCL) v1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

Both the original and the processed files in this folder are redistributed under the same terms. The processed file is a derivative of the original database and is therefore also licensed under the ODbL v1.0.

The license of the code in this repository does not apply to the data.

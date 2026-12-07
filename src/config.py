"""Project paths and constants shared by all notebooks.

Paths are built relative to the repository root, so the project runs
on any machine without editing this file.
"""

from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "Bank_Customer_Churn_Prediction.csv"
PROCESSED_DATA_PATH = DATA_DIR / "processed" / "bank_customer_churn_clean.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Data
TARGET = "churn"

# Readable feature names, used only in plots (the models keep the original column names)
FEATURE_LABELS = {
    "credit_score": "Credit score",
    "gender": "Is male",
    "age": "Age",
    "tenure": "Tenure (years)",
    "balance": "Balance",
    "products_number": "Number of products",
    "credit_card": "Has credit card",
    "active_member": "Is active member",
    "estimated_salary": "Estimated salary",
    "country_Germany": "Lives in Germany",
    "country_Spain": "Lives in Spain",
}

# Experimental setup (identical for every model, so comparisons are fair)
RANDOM_STATE = 33
TEST_SIZE = 0.2
N_FOLDS = 5
RECALL_TARGET = 0.75  # minimum share of churners the model must catch

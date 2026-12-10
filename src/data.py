from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "assignment"
TRAIN_PATH = DATA_DIR / "appartments_train.csv"
SUBMISSION_PATH = DATA_DIR / "appartments_test.csv"

RANDOM_STATE = 42
HOLDOUT_FRAC = 0.15
N_FOLDS = 5


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Percentage Error in percentage points (e.g. 8.5 means 8.5%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)


def load_labeled_data() -> pd.DataFrame:
    """Load the labeled training dataset (appartments_train.csv)."""
    return pd.read_csv(TRAIN_PATH)


def load_submission_data() -> pd.DataFrame:
    """Load the unlabeled competition test dataset (appartments_test.csv).
    Only call this at final inference time!
    """
    return pd.read_csv(SUBMISSION_PATH)


def make_dev_holdout_split(
    labeled_df: pd.DataFrame,
    holdout_frac: float = HOLDOUT_FRAC,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split labeled_df into dev_df (85%) and locked local holdout_df (15%),
    stratified by price deciles.
    """
    price_bins = pd.qcut(labeled_df["price"], q=10, labels=False, duplicates="drop")
    dev_df, holdout_df = train_test_split(
        labeled_df,
        test_size=holdout_frac,
        random_state=random_state,
        stratify=price_bins,
    )
    return dev_df.reset_index(drop=True), holdout_df.reset_index(drop=True)


def make_cv_folds(
    df: pd.DataFrame,
    n_splits: int = N_FOLDS,
    random_state: int = RANDOM_STATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create stratified K-fold splits based on price deciles."""
    price_bins = pd.qcut(df["price"], q=10, labels=False, duplicates="drop")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(df, price_bins))

import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

def validate_target(df: pd.DataFrame, target: str):
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found")

    if df[target].isnull().all():
        raise ValueError("Target column is fully null")

    logger.info("Target validation passed")


def split_features_target(df: pd.DataFrame, target: str):
    X = df.drop(columns=[target])
    y = df[target]

    if X.shape[1] == 0:
        raise ValueError("No feature columns found")

    return X, y

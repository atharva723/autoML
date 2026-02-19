import pandas as pd
from src.utils.logger import get_logger
from src.utils.helpers import reduce_memory_usage

logger = get_logger(__name__)

def load_csv(path: str, config: dict):
    logger.info(f"Loading dataset: {path}")

    try:
        df = pd.read_csv(path, low_memory=False)
        # 🔥 DROP USELESS INDEX COLUMNS
        df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    except Exception as e:
        raise ValueError(f"CSV load failed: {e}")

    logger.info(f"Original shape: {df.shape}")

    df = reduce_memory_usage(df)

    logger.info("Memory optimization complete")
    logger.info(f"Final shape: {df.shape}")

    return df


def sample_for_tuning(df, config):
    sample_size = config["data"]["sample_for_tuning"]

    if len(df) > sample_size:
        return df.sample(sample_size, random_state=42)

    return df

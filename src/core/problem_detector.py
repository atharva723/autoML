import numpy as np
from src.utils.logger import get_logger

logger = get_logger(__name__)

def detect_problem_type(y):
    """
    Detect classification vs regression
    """

    if y.dtype == "object":
        logger.info("Detected classification (object dtype)")
        return "classification"

    unique_vals = len(np.unique(y))

    if unique_vals <= 15:
        logger.info("Detected classification (few unique values)")
        return "classification"

    logger.info("Detected regression")
    return "regression"

from sklearn.ensemble import IsolationForest
import pandas as pd

class OutlierHandler:
    def __init__(self, contamination=0.05):
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_jobs=-1
        )
        self.fitted = False

    def fit(self, X: pd.DataFrame):
        numeric_data = X.select_dtypes(include=["int", "float"])
        self.model.fit(numeric_data)
        self.fitted = True

    def transform(self, X: pd.DataFrame, y=None):
        if not self.fitted:
            raise RuntimeError("OutlierHandler must be fitted before transform")

        numeric_data = X.select_dtypes(include=["int", "float"])
        preds = self.model.predict(numeric_data)

        mask = preds != -1

        if y is not None:
            return X[mask], y[mask]

        return X[mask]

    def fit_transform(self, X, y=None):
        self.fit(X)
        return self.transform(X, y)

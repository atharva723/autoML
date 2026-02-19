from sklearn.preprocessing import StandardScaler, MinMaxScaler
import pandas as pd

class Scaler:
    def __init__(self, scaler_type="standard"):
        if scaler_type == "standard":
            self.scaler = StandardScaler()
        elif scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("Scaler must be 'standard' or 'minmax'")

        self.num_cols = None

    def fit(self, X: pd.DataFrame):
        self.num_cols = X.select_dtypes(include=["int", "float"]).columns
        if len(self.num_cols) > 0:
            self.scaler.fit(X[self.num_cols])

    def transform(self, X: pd.DataFrame):
        X_copy = X.copy()
        if len(self.num_cols) > 0:
            X_copy[self.num_cols] = self.scaler.transform(X_copy[self.num_cols])
        return X_copy

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

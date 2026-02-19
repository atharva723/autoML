import pandas as pd
from sklearn.impute import SimpleImputer

class MissingValueHandler:
    def __init__(self):
        self.num_imputer = SimpleImputer(strategy="median")
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.num_cols = None
        self.cat_cols = None

    def fit(self, X: pd.DataFrame):
        self.num_cols = X.select_dtypes(include=["int", "float"]).columns
        self.cat_cols = X.select_dtypes(exclude=["int", "float"]).columns

        if len(self.num_cols) > 0:
            self.num_imputer.fit(X[self.num_cols])

        if len(self.cat_cols) > 0:
            self.cat_imputer.fit(X[self.cat_cols])

    def transform(self, X: pd.DataFrame):
        X_copy = X.copy()

        if len(self.num_cols) > 0:
            X_copy[self.num_cols] = self.num_imputer.transform(X_copy[self.num_cols])

        if len(self.cat_cols) > 0:
            X_copy[self.cat_cols] = self.cat_imputer.transform(X_copy[self.cat_cols])

        return X_copy

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

from sklearn.preprocessing import OneHotEncoder
import pandas as pd

class Encoder:
    def __init__(self):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.cat_cols = None

    def fit(self, X: pd.DataFrame):
        self.cat_cols = X.select_dtypes(exclude=["int", "float"]).columns
        if len(self.cat_cols) > 0:
            self.encoder.fit(X[self.cat_cols])

    def transform(self, X: pd.DataFrame):
        X_copy = X.copy()

        if len(self.cat_cols) == 0:
            return X_copy

        encoded = self.encoder.transform(X_copy[self.cat_cols])
        encoded_df = pd.DataFrame(
            encoded,
            columns=self.encoder.get_feature_names_out(self.cat_cols),
            index=X_copy.index
        )

        X_copy = X_copy.drop(columns=self.cat_cols)
        X_copy = pd.concat([X_copy, encoded_df], axis=1)

        return X_copy

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

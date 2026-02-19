from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import pandas as pd
import numpy as np

class FeatureSelector:
    def __init__(self, problem_type="classification", threshold="median"):
        self.problem_type = problem_type
        self.threshold = threshold
        self.selected_features = None

    def fit(self, X: pd.DataFrame, y):

        if self.problem_type == "classification":
            model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        else:
            model = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)

        model.fit(X, y)

        importances = model.feature_importances_

        if self.threshold == "median":
            thresh = np.median(importances)
        else:
            thresh = float(self.threshold)

        self.selected_features = X.columns[importances >= thresh]

    def transform(self, X: pd.DataFrame):
        return X[self.selected_features]

    def fit_transform(self, X, y):
        self.fit(X, y)
        return self.transform(X)

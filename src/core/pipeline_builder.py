from src.preprocessing.missing_handler import MissingValueHandler
from src.preprocessing.encoder import Encoder
from src.preprocessing.scaler import Scaler
from src.preprocessing.outlier_handler import OutlierHandler
from src.preprocessing.feature_selector import FeatureSelector


class PreprocessingPipeline:
    def __init__(self, config, problem_type):
        self.config = config
        self.problem_type = problem_type

        self.missing_handler = MissingValueHandler()
        self.encoder = Encoder()
        self.scaler = Scaler(config["preprocessing"]["scaler"])
        self.outlier_handler = OutlierHandler()
        self.feature_selector = FeatureSelector(problem_type)

    def fit_transform(self, X, y):
        X = self.missing_handler.fit_transform(X)

        X = self.encoder.fit_transform(X)

        X, y = self.outlier_handler.fit_transform(X, y)

        X = self.scaler.fit_transform(X)

        X = self.feature_selector.fit_transform(X, y)

        return X, y

    def transform(self, X):
        X = self.missing_handler.transform(X)
        X = self.encoder.transform(X)
        X = self.scaler.transform(X)
        X = self.feature_selector.transform(X)
        return X

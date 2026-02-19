from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor


def get_models(problem_type: str):

    if problem_type == "classification":
        return {
            "logistic": LogisticRegression(max_iter=2000),
            "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=-1),
            "svm": SVC(probability=True),
            "xgboost": XGBClassifier(
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                verbosity=0
            ),
        }

    else:
        return {
            "linear": LinearRegression(),
            "random_forest": RandomForestRegressor(n_estimators=200, n_jobs=-1),
            "svr": SVR(),
            "xgboost": XGBRegressor(
                tree_method="hist",
                n_jobs=-1,
                verbosity=0
            ),
        }

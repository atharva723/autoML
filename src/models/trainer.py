from sklearn.model_selection import train_test_split
from src.models.optuna_tuner import OptunaTuner
from src.models.model_registry import get_models
from src.models.evaluator import evaluate_model
from src.utils.logger import get_logger
import json
import pandas as pd
import os

logger = get_logger(__name__)


class Trainer:
    def __init__(self, problem_type, config):
        self.problem_type = problem_type
        self.config = config
        self.model = None

    def train(self, X, y):

        # 🔧 ensure artifacts folder exists
        os.makedirs("artifacts", exist_ok=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config["data"]["test_size"],
            random_state=42,
        )

        leaderboard = []

        # run all models quickly for leaderboard
        models = get_models(self.problem_type)

        for name, m in models.items():
            try:
                m.fit(X_train, y_train)
                preds = m.predict(X_test)
                metrics = evaluate_model(self.problem_type, y_test, preds)
                metrics["model"] = name
                leaderboard.append(metrics)
            except Exception as e:
                print("Model failed:", name, e)

        # save leaderboard
        try:
            pd.DataFrame(leaderboard).to_csv("artifacts/leaderboard.csv", index=False)
        except Exception as e:
            print("Could not save leaderboard:", e)

        # ===== OPTUNA BEST MODEL =====
        if self.config["tuning"]["enable"]:
            tuner = OptunaTuner(self.problem_type, self.config)
            model = tuner.tune(X_train, y_train)
        else:
            model = list(models.values())[0]

        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        metrics = evaluate_model(self.problem_type, y_test, preds)

        logger.info(f"Metrics: {metrics}")

        self.model = model

        # save predictions for plots
        try:
            pd.DataFrame({
                "y_true": y_test,
                "y_pred": preds
            }).to_csv("artifacts/preds.csv", index=False)
        except Exception as e:
            print("Could not save preds:", e)

        return model, metrics

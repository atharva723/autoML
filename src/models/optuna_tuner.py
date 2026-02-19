import optuna
from sklearn.model_selection import cross_val_score
from src.models.model_registry import get_models
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OptunaTuner:
    def __init__(self, problem_type, config):
        self.problem_type = problem_type
        self.config = config
        self.best_model = None
        self.best_score = None
        self.best_name = None

    def _get_search_space(self, trial, model_name):

        if model_name == "random_forest":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 20),
            }

        if model_name == "xgboost":
            return {
                "n_estimators": trial.suggest_int("n_estimators", 100, 400),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "learning_rate": trial.suggest_float("lr", 0.01, 0.3),
            }

        if model_name == "svm" or model_name == "svr":
            return {
                "C": trial.suggest_float("C", 0.1, 10),
            }

        return {}

    def _objective(self, trial, X, y):

        models = get_models(self.problem_type)
        model_name = trial.suggest_categorical("model", list(models.keys()))

        model = models[model_name]

        params = self._get_search_space(trial, model_name)

        for k, v in params.items():
            setattr(model, k, v)

        if self.problem_type == "classification":
            scoring = "accuracy"
        else:
            scoring = "r2"

        score = cross_val_score(
            model, X, y,
            cv=3,
            scoring=scoring,
            n_jobs=-1
        ).mean()

        return score

    def tune(self, X, y):

        logger.info("Starting Optuna tuning...")

        study = optuna.create_study(direction="maximize")

        study.optimize(
            lambda trial: self._objective(trial, X, y),
            n_trials=self.config["tuning"]["n_trials"],
            timeout=self.config["tuning"]["timeout"]
        )

        best_trial = study.best_trial
        model_name = best_trial.params["model"]

        models = get_models(self.problem_type)
        best_model = models[model_name]

        for k, v in best_trial.params.items():
            if k != "model":
                setattr(best_model, k, v)

        self.best_model = best_model
        self.best_name = model_name
        self.best_score = best_trial.value

        logger.info(f"Best model: {model_name}")
        logger.info(f"Best score: {self.best_score}")

        return best_model

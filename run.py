import argparse
import json
import os

from src.utils.helpers import load_config, save_pickle
from src.data.loader import load_csv
from src.data.validator import validate_target, split_features_target
from src.core.problem_detector import detect_problem_type
from src.core.pipeline_builder import PreprocessingPipeline
from src.models.trainer import Trainer
from src.explain.feature_importance import plot_feature_importance
from src.explain.shap_explainer import generate_shap


def main(csv_path, target, scaler=None):

    config = load_config()

    if scaler:
        config["preprocessing"]["scaler"] = scaler

    # 🔧 ensure artifacts folders exist
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("artifacts/plots", exist_ok=True)
    os.makedirs("artifacts/shap", exist_ok=True)

    df = load_csv(csv_path, config)

    validate_target(df, target)
    X, y = split_features_target(df, target)

    problem_type = detect_problem_type(y)

    pipeline = PreprocessingPipeline(config, problem_type)
    X_processed, y_processed = pipeline.fit_transform(X, y)

    trainer = Trainer(problem_type, config)
    model, metrics = trainer.train(X_processed, y_processed)

    # save model
    if config["output"]["save_model"]:
        save_pickle(model, config["output"]["model_path"])

    # plots
    plot_feature_importance(model, X_processed.columns, "artifacts/plots")
    generate_shap(model, X_processed, config, "artifacts/shap")

    # save metrics for UI
    result = {
        "model": model.__class__.__name__,
        "metrics": metrics
    }

    with open("artifacts/results.json", "w") as f:
        json.dump(result, f, indent=4)

    print("\nFinal Metrics:", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--scaler", default=None)

    args = parser.parse_args()

    main(args.csv, args.target, args.scaler)

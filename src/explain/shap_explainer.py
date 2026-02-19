import shap
import os
import matplotlib.pyplot as plt


def generate_shap(model, X, config, save_dir):

    if not config["explain"]["generate_shap"]:
        return

    sample_size = config["explain"]["shap_sample_size"]

    if len(X) > sample_size:
        X_sample = X.sample(sample_size, random_state=42)
    else:
        X_sample = X

    try:
        # 🔥 use TreeExplainer for tree models
        if "XGB" in model.__class__.__name__ or "Forest" in model.__class__.__name__:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        else:
            explainer = shap.Explainer(model, X_sample)
            shap_values = explainer(X_sample)

        os.makedirs(save_dir, exist_ok=True)

        shap.summary_plot(shap_values, X_sample, show=False)
        plt.savefig(os.path.join(save_dir, "shap_summary.png"))
        plt.close()

    except Exception as e:
        print("SHAP failed:", e)

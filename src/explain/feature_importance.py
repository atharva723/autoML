import matplotlib.pyplot as plt
import os

def plot_feature_importance(model, feature_names, save_path):

    if not hasattr(model, "feature_importances_"):
        return

    importances = model.feature_importances_

    pairs = list(zip(feature_names, importances))
    pairs.sort(key=lambda x: x[1], reverse=True)

    names = [p[0] for p in pairs][:20]
    vals = [p[1] for p in pairs][:20]

    plt.figure(figsize=(8,6))
    plt.barh(names[::-1], vals[::-1])
    plt.title("Feature Importance")
    plt.tight_layout()

    os.makedirs(save_path, exist_ok=True)
    plt.savefig(os.path.join(save_path, "feature_importance.png"))
    plt.close()

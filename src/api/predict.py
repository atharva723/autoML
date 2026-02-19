import pickle
import pandas as pd

def load_model():
    with open("models/best_model.pkl", "rb") as f:
        return pickle.load(f)

def predict_csv(csv_path):
    model = load_model()
    df = pd.read_csv(csv_path)

    preds = model.predict(df)
    return preds

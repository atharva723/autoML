import yaml
import os
import pickle

def load_config(path="config/config.yaml"):
    if not os.path.exists(path):
        raise FileNotFoundError("config.yaml not found")

    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_pickle(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def reduce_memory_usage(df):
    """Reduce memory for large CSVs"""
    for col in df.columns:
        col_type = df[col].dtype

        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()

            if str(col_type).startswith("int"):
                if c_min > -128 and c_max < 127:
                    df[col] = df[col].astype("int8")
                elif c_min > -32768 and c_max < 32767:
                    df[col] = df[col].astype("int16")

            elif str(col_type).startswith("float"):
                df[col] = df[col].astype("float32")

        else:
            if df[col].nunique() < 50:
                df[col] = df[col].astype("category")

    return df

# 🚀 AutoML Training Platform

A fully automated **end-to-end machine learning web app** that takes a CSV dataset and builds the best model automatically with preprocessing, tuning, explainability, and prediction UI.

Built with **Python + Streamlit + Optuna + Scikit-learn + XGBoost + SHAP**.

---

# 📌 Project Overview

This project allows a user to:

* Upload any dataset (CSV)
* Select target column
* Choose scaler
* Automatically:

  * Detect problem type (classification/regression)
  * Clean data
  * Remove outliers
  * Select important features
  * Try multiple algorithms
  * Tune hyperparameters (Optuna)
  * Select best model
  * Show metrics
  * Generate feature importance
  * Generate SHAP explainability
  * Show leaderboard of models
  * Show diagnostics plots
  * Download trained model
  * Upload new data → get predictions

This acts like a **mini AutoML platform** similar to AutoSklearn or H2O but built from scratch.

---

# 🏗 Project Architecture

```
Frontend (Streamlit UI)
        ↓
run.py (controller)
        ↓
AutoML Engine
   ├── data loading
   ├── preprocessing
   ├── model tuning
   ├── evaluation
   ├── explainability
   └── artifacts saved
```

---

# 📁 Folder Structure

```
auto_ml_system/
│
├── frontend/
│   └── app.py
│
├── src/
│   ├── data/
│   ├── core/
│   ├── models/
│   ├── explain/
│   ├── utils/
│   └── api/
│
├── artifacts/
│   ├── leaderboard.csv
│   ├── preds.csv
│   ├── results.json
│   ├── plots/
│   └── shap/
│
├── models/
│   └── best_model.pkl
│
└── run.py
```

---

# ⚙️ How the System Works

## 1️⃣ User uploads dataset

User uploads a CSV file through UI.

The system:

* Reads dataset
* Removes unwanted index columns
* Optimizes memory

---

## 2️⃣ Target column selection

User types the column to predict.

System validates:

* column exists
* correct format

---

## 3️⃣ Problem type detection

Automatically detects:

```
few unique values → classification
continuous values → regression
```

No manual selection required.

---

## 4️⃣ Preprocessing pipeline

### Missing values

* Numeric → median
* Categorical → most frequent

### Encoding

* One-hot encoding for categorical columns

### Scaling

User selects:

* StandardScaler
* MinMaxScaler

### Outlier removal

Isolation Forest removes anomalies.

### Feature selection

Model-based importance removes weak features.

---

## 5️⃣ Train/test split

```
80% train
20% test
```

---

## 6️⃣ Model candidates

### Classification

* Logistic Regression
* Random Forest
* SVM
* XGBoost

### Regression

* Linear Regression
* Random Forest
* SVR
* XGBoost

---

## 7️⃣ Hyperparameter tuning (Optuna)

Optuna automatically searches best parameters.

Example:

```
n_estimators
max_depth
learning_rate
C
```

Best model selected based on validation score.

---

## 8️⃣ Leaderboard generation

All models trained quickly and saved:

```
artifacts/leaderboard.csv
```

UI shows ranking of models.

---

## 9️⃣ Final model training

Best model retrained on full training set.

Metrics calculated:

### Regression

* R²
* RMSE
* MAE

### Classification

* Accuracy
* F1 score

Saved in:

```
artifacts/results.json
```

---

## 🔟 Explainability

### Feature Importance

Generated from best model.

Saved:

```
artifacts/plots/feature_importance.png
```

### SHAP values

Explains feature impact.

Saved:

```
artifacts/shap/shap_summary.png
```

---

## 11️⃣ Diagnostics

System saves predictions:

```
artifacts/preds.csv
```

UI automatically shows:

### Classification

Confusion matrix

### Regression

Residual plot

---

## 12️⃣ Model saving

Best model saved as:

```
models/best_model.pkl
```

User can download it.

---

# 🖥 UI Flow

## 🔹 Train Tab

1. Upload dataset
2. Enter target column
3. Choose scaler
4. Click train
5. Watch progress bar
6. See results

### After training UI shows:

* Best model
* Metrics
* Leaderboard
* Feature importance
* SHAP plot
* Diagnostics plot
* Download model

---

## 🔹 Predict Tab

User uploads new CSV.

System:

* Loads trained model
* Generates predictions
* Shows table
* Allows download

---

# 📊 Artifacts Generated

```
artifacts/
│
├── leaderboard.csv
├── preds.csv
├── results.json
├── plots/feature_importance.png
└── shap/shap_summary.png
```

---

# 🧠 Key Features

### Fully automated ML

No coding required.

### Works for any dataset

Handles mixed numeric + categorical data.

### Hyperparameter tuning

Optuna finds best model.

### Explainability

Feature importance + SHAP.

### Visual diagnostics

Confusion matrix / residual plot.

### Prediction interface

Upload new data → predict.

### Model export

Download trained model.

---

# 🧪 Example Usage

Dataset:

```
house_prices.csv
```

Target:

```
price
```

User uploads file → clicks train.

System outputs:

```
Best model: XGBoost
R²: 0.89
```

And displays plots.

---

# 🚀 How to Run

## 1. Install dependencies

```
pip install -r requirements.txt
```

## 2. Run app

```
streamlit run frontend/app.py
```

Open:

```
http://localhost:8501
```

---

# 💡 Future Improvements

* FastAPI backend
* React frontend
* Cloud deployment
* Model monitoring
* Auto feature engineering
* Experiment tracking

---

# 🧑‍💻 Tech Stack

* Python
* Streamlit
* Scikit-learn
* Optuna
* XGBoost
* SHAP
* Pandas
* Matplotlib

---

# 🏁 Conclusion

This project demonstrates a complete **end-to-end AutoML pipeline** with:

* data preprocessing
* model tuning
* explainability
* web UI
* prediction system

It can serve as:

* portfolio project
* learning tool
* prototype AutoML SaaS

---

**Author:**
AutoML System built step-by-step with custom pipeline architecture.

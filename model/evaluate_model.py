import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from data_utils import get_train_test_data

BASE_DIR = Path(__file__).resolve().parent

# Load model and expected feature columns
model = joblib.load(BASE_DIR / "best_model.pkl")
feature_columns = joblib.load(BASE_DIR / "feature_columns.pkl")

# Load split data
_, X_test, _, y_test = get_train_test_data()

# One-hot encode test data
X_test = pd.get_dummies(X_test.astype(str))

# Align to training-time feature columns
X_test = X_test.reindex(columns=feature_columns, fill_value=0)

# Predict
y_pred = model.predict(X_test)

# Evaluate
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
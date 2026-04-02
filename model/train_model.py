import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from pathlib import Path
from data_utils import get_train_test_data

X_train, X_test, y_train, y_test = get_train_test_data()

BASE_DIR = Path(__file__).resolve().parent

# ====== Prepare Data ======
'''Load dataset, separate features and labels, encode categorical data,
and split into training and testing sets.'''

# Drop matchid if still present
if "matchid" in X_train.columns:
    X_train = X_train.drop(columns=["matchid"])
    X_test = X_test.drop(columns=["matchid"])

# One-hot encode AFTER split
X_train = pd.get_dummies(X_train.astype(str))
X_test = pd.get_dummies(X_test.astype(str))

# Align test set to training columns
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# ====== Train Model ======
'''Initialize and train the Random Forest model.
Hyperparameters were adjusted to balance predictive performance with 
runtime for training and testing.'''

model = RandomForestClassifier(
    n_estimators=50,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    n_jobs=-1,
    random_state=42
)

model.fit(X_train, y_train)

# ====== Make Predictions ======
'''Generate predictions using the trained model.'''

y_pred = model.predict(X_test)

# ====== Evaluate Model ======
'''Evaluate model performance using accuracy, precision,
recall, and F1 score. (pre-optimization)'''

print('Pre-optimization metrics:')
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

# ====== Apply Cross-Validation ======
'''We are using stratified k-fold cross validation to better understand model 
performance.'''

# Define stratified k-fold cross-validation (preserves class distribution in each fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Apply cross-validation to the training data
# Evaluates model performance across multiple folds using several metrics
cv_results = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=["accuracy", "precision", "recall", "f1"],
    n_jobs=-1
)

# Calculate and print the average performance across all folds
print("\nCross-Validation Results (5-Fold):")
print(f"CV Accuracy:  {cv_results['test_accuracy'].mean():.4f}")
print(f"CV Precision: {cv_results['test_precision'].mean():.4f}")
print(f"CV Recall:    {cv_results['test_recall'].mean():.4f}")
print(f"CV F1 Score:  {cv_results['test_f1'].mean():.4f}")

# ====== Apply Hyperparameter Tuning ======
'''Use grid search to test multiple hyperparameter combinations
and identify the best-performing Random Forest configuration.'''

# Define a small hyperparameter grid to balance optimization and runtime
param_grid = {
    "n_estimators": [50, 100],
    "max_depth": [None, 20],
    "min_samples_split": [2],
    "min_samples_leaf": [1]
}

# Create a smaller sample of the training data for hyperparameter tuning
X_train_tune = X_train.sample(n=50000, random_state=42)
y_train_tune = y_train.loc[X_train_tune.index]

# Reuse the same stratified k-fold strategy for tuning
tuning_cv = cv

# Perform grid search using cross-validation on the training data
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(
        n_jobs=2,
        random_state=42
    ),
    param_grid=param_grid,
    cv=tuning_cv,
    scoring="f1",   # Optimize for balanced classification performance
    n_jobs=2
)

# Fit grid search to training data
grid_search.fit(X_train_tune, y_train_tune)

# Store the best model found during tuning
best_model = grid_search.best_estimator_

# Retrain optimized model on the full training data
best_model = RandomForestClassifier(
    **grid_search.best_params_,
    n_jobs=2,
    random_state=42
)

best_model.fit(X_train, y_train)

# Generate predictions using the optimized model
y_pred_optimized = best_model.predict(X_test)

# Print best hyperparameters selected by grid search
print("\nBest Hyperparameters:")
print(grid_search.best_params_)

# Evaluate optimized model on the test set
print("\nPost-optimization metrics:")
print("Accuracy:", accuracy_score(y_test, y_pred_optimized))
print("Precision:", precision_score(y_test, y_pred_optimized))
print("Recall:", recall_score(y_test, y_pred_optimized))
print("F1 Score:", f1_score(y_test, y_pred_optimized))

# ====== Save Model Artifacts ======
'''Save the trained optimized model and encoded feature columns
so they can be reused for future predictions.'''

feature_columns = X_encoded.columns.tolist()
joblib.dump(best_model, BASE_DIR / "best_model.pkl")
joblib.dump(feature_columns, BASE_DIR / "feature_columns.pkl")

print("\nSaved model to best_model.pkl")
print("Saved feature columns to feature_columns.pkl")
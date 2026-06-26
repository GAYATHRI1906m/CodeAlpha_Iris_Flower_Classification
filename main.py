import os
import joblib
import pandas as pd

from src.data_preprocessing import (
    load_and_preprocess_data
)

from src.train_model import (
    train_models
)

from src.evaluate_model import (
    evaluate_models
)

from src.feature_importance import (
    plot_feature_importance
)

os.makedirs("models", exist_ok=True)
os.makedirs("images", exist_ok=True)

X, y, encoder = load_and_preprocess_data(
    "dataset/Iris.csv"
)

models, X_train, X_test, y_train, y_test = (
    train_models(X, y)
)

results = evaluate_models(
    models,
    X_test,
    y_test
)

result_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]
)

print("\nModel Comparison\n")
print(result_df)

best_model = models["Random Forest"]

joblib.dump(
    best_model,
    "models/model.pkl"
)

plot_feature_importance(
    best_model,
    X.columns
)

print("\nModel saved successfully.")
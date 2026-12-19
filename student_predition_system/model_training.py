"""
model_training.py
-----------------
Loads `student_performance.csv`, preprocesses the data, trains four regression
models, evaluates them, and saves the best complete pipeline.

Outputs:
    best_model.pkl, model_metrics.json,
    actual_vs_predicted.png, model_comparison.png, feature_importance.png

Run:
    python model_training.py
"""

import json
import os
import sys

import joblib
import matplotlib

matplotlib.use("Agg")  # non-interactive backend: saves images without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# ----------------------------------------------------------------------------
# Configuration (feature names must match app.py exactly)
# ----------------------------------------------------------------------------
DATA_FILE = "student_performance.csv"
MODEL_FILE = "best_model.pkl"
METRICS_FILE = "model_metrics.json"
RANDOM_STATE = 42

TARGET = "final_score"
# student_id is just an identifier; performance_category is derived from the
# target, so using it as an input would be data leakage.
COLUMNS_TO_DROP = ["student_id", "performance_category", TARGET]

NUMERICAL_FEATURES = [
    "age",
    "study_hours",
    "attendance",
    "previous_score",
    "assignments_completed",
    "sleep_hours",
    "class_participation",
]
CATEGORICAL_FEATURES = [
    "gender",
    "extracurricular",
    "internet_access",
    "parental_support",
    "tutoring",
]
FEATURE_COLUMNS = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


def load_data() -> pd.DataFrame:
    """Load the dataset and verify it is usable."""
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: '{DATA_FILE}' not found. Run 'python data_generation.py' first.")
        sys.exit(1)

    try:
        df = pd.read_csv(DATA_FILE)
    except Exception as exc:  # corrupted or unreadable file
        print(f"ERROR: could not read '{DATA_FILE}': {exc}")
        sys.exit(1)

    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET] if c not in df.columns]
    if missing_cols:
        print(f"ERROR: dataset is missing columns: {missing_cols}")
        sys.exit(1)

    print(f"Dataset loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    missing_total = int(df.isnull().sum().sum())
    print(f"Total missing values: {missing_total}")
    if missing_total > 0:
        print("Dropping rows with missing values...")
        df = df.dropna().reset_index(drop=True)
    return df


def build_preprocessor() -> ColumnTransformer:
    """One-hot encode categorical columns and scale numerical columns."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def get_models() -> dict:
    """The four regression algorithms to compare."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def evaluate(y_true, y_pred) -> dict:
    """Compute MAE, MSE, RMSE and R2."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def plot_actual_vs_predicted(y_test, y_pred, model_name: str) -> None:
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, y_pred, alpha=0.5, color="#2563eb", edgecolor="white")
    lims = [0, 100]
    plt.plot(lims, lims, "r--", label="Perfect prediction")
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel("Actual Final Score")
    plt.ylabel("Predicted Final Score")
    plt.title(f"Actual vs Predicted Scores ({model_name})")
    plt.legend()
    plt.tight_layout()
    plt.savefig("actual_vs_predicted.png", dpi=150)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.barplot(data=results_df, x="Model", y="R2", ax=axes[0], palette="Blues_d", hue="Model", legend=False)
    axes[0].set_title("R² Score (higher is better)")
    axes[0].set_ylim(0, 1)
    axes[0].tick_params(axis="x", rotation=20)
    sns.barplot(data=results_df, x="Model", y="RMSE", ax=axes[1], palette="Reds_d", hue="Model", legend=False)
    axes[1].set_title("RMSE (lower is better)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.suptitle("Model Performance Comparison")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.close()


def plot_feature_importance(pipeline, X_test, y_test, model_name: str) -> None:
    """
    Permutation importance works for every model type and is computed on the
    ORIGINAL input columns (the pipeline handles encoding internally), so the
    results are easy to read.
    """
    result = permutation_importance(
        pipeline, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="r2"
    )
    importance = (
        pd.DataFrame({"Feature": X_test.columns, "Importance": result.importances_mean})
        .sort_values("Importance", ascending=True)
    )
    plt.figure(figsize=(8, 6))
    plt.barh(importance["Feature"], importance["Importance"], color="#2563eb")
    plt.xlabel("Decrease in R² when the feature is shuffled")
    plt.title(f"Feature Importance - Permutation ({model_name})")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()


def main() -> None:
    df = load_data()

    # Separate features and target (leakage columns removed)
    X = df.drop(columns=COLUMNS_TO_DROP)[FEATURE_COLUMNS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"Training samples: {len(X_train)} | Testing samples: {len(X_test)}")

    results = []
    fitted = {}
    for name, estimator in get_models().items():
        try:
            pipeline = Pipeline(
                steps=[("preprocessor", build_preprocessor()), ("model", estimator)]
            )
            pipeline.fit(X_train, y_train)
            # Scores are limited to the valid 0-100 range
            preds = np.clip(pipeline.predict(X_test), 0, 100)
            scores = evaluate(y_test, preds)
            results.append({"Model": name, **scores})
            fitted[name] = (pipeline, preds)
            print(f"Trained {name}")
        except Exception as exc:
            print(f"WARNING: training failed for {name}: {exc}")

    if not results:
        print("ERROR: no model could be trained.")
        sys.exit(1)

    results_df = pd.DataFrame(results)
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (test set)")
    print("=" * 70)
    print(results_df.round(4).to_string(index=False))

    # Pick the best model by highest R2 on the test data
    best_row = results_df.loc[results_df["R2"].idxmax()]
    best_name = best_row["Model"]
    best_pipeline, best_preds = fitted[best_name]
    print(f"\nBest model: {best_name} (R2 = {best_row['R2']:.4f})")

    # Save the full pipeline (preprocessing + model)
    joblib.dump(best_pipeline, MODEL_FILE)
    print(f"Model saved to: {os.path.abspath(MODEL_FILE)}")

    metrics = {
        "best_model": best_name,
        "best_model_metrics": {k: float(best_row[k]) for k in ["MAE", "MSE", "RMSE", "R2"]},
        "all_models": results_df.round(6).to_dict(orient="records"),
        "feature_columns": FEATURE_COLUMNS,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to: {os.path.abspath(METRICS_FILE)}")

    # Visualizations
    try:
        plot_actual_vs_predicted(y_test, best_preds, best_name)
        plot_model_comparison(results_df)
        plot_feature_importance(best_pipeline, X_test, y_test, best_name)
        print("Plots saved: actual_vs_predicted.png, model_comparison.png, feature_importance.png")
    except Exception as exc:
        print(f"WARNING: could not create plots: {exc}")


if __name__ == "__main__":
    main()

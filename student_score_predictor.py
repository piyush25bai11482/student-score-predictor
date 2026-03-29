# ============================================================
# Student Score Predictor - ML Model
# Course: Fundamentals of AI and ML
# ============================================================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. GENERATE SYNTHETIC DATASET
# ─────────────────────────────────────────────

def generate_dataset(n_samples=500, seed=42):
    """
    Generate a realistic synthetic dataset of student habits and scores.
    Features:
        study_hours      - Hours studied per day (1–10)
        sleep_hours      - Hours of sleep per night (4–9)
        attendance_pct   - Class attendance percentage (50–100)
        assignments_done - Percentage of assignments completed (40–100)
        stress_level     - Self-rated stress level (1=low, 10=high)
    Target:
        exam_score       - Final exam score (0–100)
    """
    np.random.seed(seed)
    n = n_samples

    study_hours      = np.random.uniform(1, 10, n)
    sleep_hours      = np.random.uniform(4, 9, n)
    attendance_pct   = np.random.uniform(50, 100, n)
    assignments_done = np.random.uniform(40, 100, n)
    stress_level     = np.random.uniform(1, 10, n)

    # Score formula with realistic weights + noise
    exam_score = (
        5.0  * study_hours
        + 2.5  * sleep_hours
        + 0.35 * attendance_pct
        + 0.25 * assignments_done
        - 1.5  * stress_level
        + np.random.normal(0, 4, n)   # random noise
    )

    # Clip to valid range [0, 100]
    exam_score = np.clip(exam_score, 0, 100)

    df = pd.DataFrame({
        "study_hours":      np.round(study_hours, 1),
        "sleep_hours":      np.round(sleep_hours, 1),
        "attendance_pct":   np.round(attendance_pct, 1),
        "assignments_done": np.round(assignments_done, 1),
        "stress_level":     np.round(stress_level, 1),
        "exam_score":       np.round(exam_score, 1)
    })

    return df


# ─────────────────────────────────────────────
# 2. EXPLORE DATA
# ─────────────────────────────────────────────

def explore_data(df):
    print("\n" + "="*55)
    print("  DATASET OVERVIEW")
    print("="*55)
    print(f"  Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")
    print("\n--- First 5 rows ---")
    print(df.head().to_string(index=False))
    print("\n--- Basic Statistics ---")
    print(df.describe().round(2).to_string())
    print("\n--- Missing Values ---")
    print(df.isnull().sum().to_string())


# ─────────────────────────────────────────────
# 3. TRAIN MODELS
# ─────────────────────────────────────────────

def train_models(df):
    features = ["study_hours", "sleep_hours", "attendance_pct",
                "assignments_done", "stress_level"]
    target   = "exam_score"

    X = df[features]
    y = df[target]

    # Train/test split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # --- Model 1: Linear Regression ---
    lr = LinearRegression()
    lr.fit(X_train_sc, y_train)
    lr_preds = lr.predict(X_test_sc)

    # --- Model 2: Random Forest ---
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)          # RF doesn't need scaling
    rf_preds = rf.predict(X_test)

    return {
        "linear_regression": lr,
        "random_forest":     rf,
        "scaler":            scaler,
        "X_test":            X_test,
        "y_test":            y_test,
        "X_test_sc":         X_test_sc,
        "lr_preds":          lr_preds,
        "rf_preds":          rf_preds,
        "features":          features
    }


# ─────────────────────────────────────────────
# 4. EVALUATE MODELS
# ─────────────────────────────────────────────

def evaluate_models(results):
    def metrics(name, y_true, y_pred):
        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2   = r2_score(y_true, y_pred)
        print(f"\n  [{name}]")
        print(f"    MAE  : {mae:.2f}  (avg error in score points)")
        print(f"    RMSE : {rmse:.2f}")
        print(f"    R²   : {r2:.4f}  (1.0 = perfect fit)")

    print("\n" + "="*55)
    print("  MODEL EVALUATION RESULTS")
    print("="*55)
    metrics("Linear Regression", results["y_test"], results["lr_preds"])
    metrics("Random Forest",     results["y_test"], results["rf_preds"])

    # Feature importance from Random Forest
    importances = results["random_forest"].feature_importances_
    feature_imp = sorted(
        zip(results["features"], importances),
        key=lambda x: x[1], reverse=True
    )
    print("\n--- Feature Importance (Random Forest) ---")
    for feat, imp in feature_imp:
        bar = "█" * int(imp * 40)
        print(f"  {feat:<20} {bar}  ({imp:.3f})")


# ─────────────────────────────────────────────
# 5. SAVE MODEL
# ─────────────────────────────────────────────

def save_model(results, path="model.pkl"):
    payload = {
        "model":    results["random_forest"],   # best model
        "scaler":   results["scaler"],
        "features": results["features"]
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n  ✔  Model saved to '{path}'")


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n🎓  Student Score Predictor — Training Pipeline")
    print("="*55)

    # Step 1: Generate data
    print("\n[1/4] Generating dataset...")
    df = generate_dataset(n_samples=500)
    df.to_csv("student_data.csv", index=False)
    print(f"  ✔  Dataset saved to 'student_data.csv'")

    # Step 2: Explore
    print("\n[2/4] Exploring data...")
    explore_data(df)

    # Step 3: Train
    print("\n[3/4] Training models...")
    results = train_models(df)
    print("  ✔  Linear Regression trained")
    print("  ✔  Random Forest trained")

    # Step 4: Evaluate + Save
    print("\n[4/4] Evaluating models...")
    evaluate_models(results)
    save_model(results)

    print("\n" + "="*55)
    print("  Training complete! Run 'python app.py' to predict.")
    print("="*55 + "\n")

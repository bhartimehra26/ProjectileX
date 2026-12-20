import os
import joblib
import pandas as pd

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def train_gradient_boosting():

    print("\nPROJECTILEX - GRADIENT BOOSTING REGRESSION")
    print("------------------------------------------")

    # Load datasets
    X_train = pd.read_csv("dataset/processed/X_train.csv")
    X_test = pd.read_csv("dataset/processed/X_test.csv")

    y_train = pd.read_csv("dataset/processed/y_train.csv")
    y_test = pd.read_csv("dataset/processed/y_test.csv")

    target_features = [
        "maximum_height",
        "horizontal_range",
        "flight_duration",
        "final_velocity",
        "maximum_drag_force"
    ]

    os.makedirs("ml/models", exist_ok=True)

    results = []

    for target in target_features:

        print(f"\nTraining model for: {target}")

        # Initialize Gradient Boosting
        model = GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            min_samples_split=2,
            min_samples_leaf=1,
            loss="squared_error",
            random_state=42
        )

        # Train model
        model.fit(X_train, y_train[target])

        # Generate predictions
        predictions = model.predict(X_test)

        # Calculate evaluation metrics
        mae = mean_absolute_error(
            y_test[target],
            predictions
        )

        mse = mean_squared_error(
            y_test[target],
            predictions
        )

        rmse = mse ** 0.5

        r2 = r2_score(
            y_test[target],
            predictions
        )

        results.append({
            "target": target,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

        # Save trained model
        model_path = f"ml/models/{target}_gradient_boosting.pkl"

        joblib.dump(model, model_path)

        print(f"MAE:  {mae:.4f}")
        print(f"MSE:  {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")

        print(f"Model saved: {model_path}")

    # Save results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "ml/gradient_boosting_results.csv",
        index=False
    )

    print("\nGRADIENT BOOSTING RESULTS")
    print("-------------------------")
    print(results_df.to_string(index=False))

    print("\nGradient Boosting training completed!")


if __name__ == "__main__":
    train_gradient_boosting()

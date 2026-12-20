import os
import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def train_linear_regression():

    print("\nPROJECTILEX - LINEAR REGRESSION")
    print("--------------------------------")

    # Load training and testing datasets
    X_train = pd.read_csv("dataset/processed/X_train.csv")
    X_test = pd.read_csv("dataset/processed/X_test.csv")

    y_train = pd.read_csv("dataset/processed/y_train.csv")
    y_test = pd.read_csv("dataset/processed/y_test.csv")

    # Define target variables
    target_features = [
        "maximum_height",
        "horizontal_range",
        "flight_duration",
        "final_velocity",
        "maximum_drag_force"
    ]

    # Create model directory
    os.makedirs("ml/models", exist_ok=True)

    results = []

    # Train a separate model for each target
    for target in target_features:

        print(f"\nTraining model for: {target}")

        # Create a pipeline with feature scaling
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ])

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

        rmse = mean_squared_error(
            y_test[target],
            predictions
        ) ** 0.5

        r2 = r2_score(
            y_test[target],
            predictions
        )

        # Store evaluation results
        results.append({
            "target": target,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse,
            "R2": r2
        })

        # Save trained model
        model_path = f"ml/models/{target}_linear.pkl"

        joblib.dump(model, model_path)

        print(f"MAE:  {mae:.4f}")
        print(f"MSE:  {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"R2:   {r2:.4f}")

        print(f"Model saved: {model_path}")

    # Create results table
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        "ml/linear_regression_results.csv",
        index=False
    )

    print("\nLINEAR REGRESSION RESULTS")
    print("-------------------------")
    print(results_df.to_string(index=False))

    print("\nLinear Regression training completed!")


if __name__ == "__main__":
    train_linear_regression()

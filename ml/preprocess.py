import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split


def preprocess_dataset():

    print("\nPROJECTILEX - DATA PREPROCESSING")
    print("--------------------------------")

    # Load dataset
    df = pd.read_csv("dataset/projectile_dataset.csv")

    # Define input features
    input_features = [
        "initial_velocity",
        "launch_angle",
        "mass",
        "diameter",
        "drag_coefficient",
        "air_density",
        "gravity",
        "launch_height"
    ]

    # Define prediction targets
    target_features = [
        "maximum_height",
        "horizontal_range",
        "flight_duration",
        "final_velocity",
        "maximum_drag_force"
    ]

    # Separate input and output variables
    X = df[input_features]
    y = df[target_features]

    # Check for missing values
    if X.isnull().values.any() or y.isnull().values.any():
        raise ValueError("Dataset contains missing values.")

    # Check for infinite values
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Input features contain infinite values.")

    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Target variables contain infinite values.")

    # Split dataset: 80% training, 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Create output directory
    os.makedirs("dataset/processed", exist_ok=True)

    # Save processed datasets
    X_train.to_csv(
        "dataset/processed/X_train.csv",
        index=False
    )

    X_test.to_csv(
        "dataset/processed/X_test.csv",
        index=False
    )

    y_train.to_csv(
        "dataset/processed/y_train.csv",
        index=False
    )

    y_test.to_csv(
        "dataset/processed/y_test.csv",
        index=False
    )

    # Display results
    print("\nOriginal dataset:", df.shape)

    print("\nTraining input shape:", X_train.shape)
    print("Testing input shape:", X_test.shape)

    print("\nTraining target shape:", y_train.shape)
    print("Testing target shape:", y_test.shape)

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    preprocess_dataset()


import os
import pandas as pd

from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_validate


def cross_validate_xgboost():

    print("\nPROJECTILEX - XGBOOST CROSS-VALIDATION")
    print("--------------------------------------")

    # Load the complete synthetic dataset
    dataset = pd.read_csv("dataset/projectile_dataset.csv")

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

    target_features = [
        "maximum_height",
        "horizontal_range",
        "flight_duration",
        "final_velocity",
        "maximum_drag_force"
    ]

    X = dataset[input_features]

    # Five-fold cross-validation
    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    for target in target_features:

        print(f"\nEvaluating target: {target}")

        y = dataset[target]

        # Same hyperparameters as train_xgboost.py
        model = XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            verbosity=0
        )

        scores = cross_validate(
            model,
            X,
            y,
            cv=kfold,
            scoring={
                "MAE": "neg_mean_absolute_error",
                "MSE": "neg_mean_squared_error",
                "R2": "r2"
            },
            n_jobs=1
        )

        mae_scores = -scores["test_MAE"]
        mse_scores = -scores["test_MSE"]
        rmse_scores = mse_scores ** 0.5
        r2_scores = scores["test_R2"]

        results.append({
            "target": target,
            "MAE_mean": mae_scores.mean(),
            "MAE_std": mae_scores.std(),
            "MSE_mean": mse_scores.mean(),
            "RMSE_mean": rmse_scores.mean(),
            "R2_mean": r2_scores.mean(),
            "R2_std": r2_scores.std()
        })

        print(f"Mean MAE:  {mae_scores.mean():.4f}")
        print(f"Mean RMSE: {rmse_scores.mean():.4f}")
        print(f"Mean R2:   {r2_scores.mean():.4f}")
        print(f"R2 Std:    {r2_scores.std():.4f}")

    results_df = pd.DataFrame(results)

    os.makedirs("ml", exist_ok=True)

    results_df.to_csv(
        "ml/xgboost_cross_validation_results.csv",
        index=False
    )

    print("\nCROSS-VALIDATION SUMMARY")
    print("------------------------")
    print(results_df.to_string(index=False))

    print("\nResults saved:")
    print("ml/xgboost_cross_validation_results.csv")

    print("\nXGBoost cross-validation completed!")


if __name__ == "__main__":
    cross_validate_xgboost()

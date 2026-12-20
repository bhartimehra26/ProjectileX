import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance


def analyze_feature_importance():

    print("\nPROJECTILEX - FEATURE IMPORTANCE ANALYSIS")
    print("------------------------------------------")

    X_test = pd.read_csv("dataset/processed/X_test.csv")
    y_test = pd.read_csv("dataset/processed/y_test.csv")

    target_features = [
        "maximum_height",
        "horizontal_range",
        "flight_duration",
        "final_velocity",
        "maximum_drag_force"
    ]

    os.makedirs("analysis/plots", exist_ok=True)
    os.makedirs("analysis", exist_ok=True)

    all_results = []

    for target in target_features:

        print(f"\nAnalyzing target: {target}")

        model_path = f"ml/models/{target}_xgboost.pkl"

        model = joblib.load(model_path)

        importance = permutation_importance(
            model,
            X_test,
            y_test[target],
            scoring="neg_mean_absolute_error",
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )

        result = pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std
        })

        result = result.sort_values(
            by="importance_mean",
            ascending=False
        )

        result["target"] = target

        all_results.append(result)

        print(result.to_string(index=False))

        # Plot feature importance
        plt.figure(figsize=(10, 6))

        plt.barh(
            result["feature"],
            result["importance_mean"],
            xerr=result["importance_std"]
        )

        plt.xlabel("Decrease in Model Performance (MAE)")
        plt.ylabel("Input Features")
        plt.title(f"Feature Importance - {target}")
        plt.gca().invert_yaxis()

        plt.tight_layout()

        plt.savefig(
            f"analysis/plots/{target}_feature_importance.png"
        )

        plt.close()

    # Combine results for all targets
    final_results = pd.concat(
        all_results,
        ignore_index=True
    )

    final_results.to_csv(
        "analysis/feature_importance_results.csv",
        index=False
    )

    print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
    print("Results: analysis/feature_importance_results.csv")
    print("Plots saved in: analysis/plots/")


if __name__ == "__main__":
    analyze_feature_importance()

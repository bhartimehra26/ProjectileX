
import os
import pandas as pd
import matplotlib.pyplot as plt

def compare_models():

    print("\nPROJECTILEX - MODEL COMPARISON")
    print("--------------------------------")

    result_files = {
        "Linear Regression": "ml/linear_regression_results.csv",
        "Random Forest": "ml/random_forest_results.csv",
        "Gradient Boosting": "ml/gradient_boosting_results.csv",
        "XGBoost": "ml/xgboost_results.csv"
    }

    all_results = []

    for model_name, file_path in result_files.items():

        if not os.path.exists(file_path):
            print(f"Missing result file: {file_path}")
            return

        df = pd.read_csv(file_path)
        df["model"] = model_name
        all_results.append(df)

    comparison = pd.concat(all_results, ignore_index=True)

    comparison = comparison[
        ["target", "model", "MAE", "MSE", "RMSE", "R2"]
    ]

    comparison.to_csv(
        "ml/model_comparison_results.csv",
        index=False
    )

    print("\nCOMPLETE MODEL COMPARISON")
    print(comparison.to_string(index=False))

    print("\nBEST MODEL FOR EACH TARGET")
    print("--------------------------")

    best_models = comparison.loc[
        comparison.groupby("target")["R2"].idxmax()
    ]

    print(
        best_models[
            ["target", "model", "MAE", "RMSE", "R2"]
        ].to_string(index=False)
    )

    os.makedirs("analysis/plots", exist_ok=True)

    # R2 comparison chart
    r2_pivot = comparison.pivot(
        index="target",
        columns="model",
        values="R2"
    )

    r2_pivot.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("ProjectileX - R2 Comparison of ML Models")
    plt.xlabel("Prediction Target")
    plt.ylabel("R2 Score")
    plt.xticks(rotation=20)
    plt.legend(title="Algorithm")
    plt.tight_layout()

    plt.savefig(
        "analysis/plots/model_r2_comparison.png"
    )
    plt.close()

    # MAE comparison chart
    mae_pivot = comparison.pivot(
        index="target",
        columns="model",
        values="MAE"
    )

    mae_pivot.plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("ProjectileX - MAE Comparison of ML Models")
    plt.xlabel("Prediction Target")
    plt.ylabel("Mean Absolute Error")
    plt.xticks(rotation=20)
    plt.legend(title="Algorithm")
    plt.tight_layout()

    plt.savefig(
        "analysis/plots/model_mae_comparison.png"
    )
    plt.close()

    print("\nComparison saved:")
    print("ml/model_comparison_results.csv")
    print("analysis/plots/model_r2_comparison.png")
    print("analysis/plots/model_mae_comparison.png")


if __name__ == "__main__":
    compare_models()

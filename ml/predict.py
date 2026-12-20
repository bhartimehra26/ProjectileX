
import joblib
import numpy as np
import pandas as pd

from physics.simulator import simulate_trajectory


def predict_projectile():

    print("\nPROJECTILEX - CUSTOM PREDICTION")
    print("--------------------------------")

    velocity = float(input("Initial velocity (m/s): "))
    angle = float(input("Launch angle (degrees): "))
    mass = float(input("Mass (kg): "))
    diameter = float(input("Diameter (m): "))
    cd = float(input("Drag coefficient: "))

    print("\nOPTIONAL ENVIRONMENTAL PARAMETERS")
    print("Press Enter to use the default value.")

    air_density = float(
        input("Air density (kg/m3) [Default: 1.225]: ") or 1.225
    )

    gravity = float(
        input("Gravity (m/s2) [Default: 9.81]: ") or 9.81
    )

    launch_height = float(
        input("Launch height (m) [Default: 0]: ") or 0
    )

    # Arrange input in the same order used during training
    input_data = pd.DataFrame([{
        "initial_velocity": velocity,
        "launch_angle": angle,
        "mass": mass,
        "diameter": diameter,
        "drag_coefficient": cd,
        "air_density": air_density,
        "gravity": gravity,
        "launch_height": launch_height
    }])

    # Run the physics simulation
    simulation = simulate_trajectory(
        initial_velocity=velocity,
        launch_angle=angle,
        mass=mass,
        diameter=diameter,
        drag_coefficient=cd,
        air_density=air_density,
        gravity=gravity,
        launch_height=launch_height
    )

    actual_results = {
        "maximum_height": simulation["maximum_height"],
        "horizontal_range": simulation["horizontal_range"],
        "flight_duration": simulation["flight_time"],
        "final_velocity": simulation["speed"][-1],
        "maximum_drag_force": np.max(simulation["drag_force"])
    }

    # Select the best-performing model for each target
    model_selection = {
        "maximum_height": "xgboost",
        "horizontal_range": "xgboost",
        "flight_duration": "xgboost",
        "final_velocity": "xgboost",
        "maximum_drag_force": "random_forest"
    }

    print("\nPREDICTION COMPARISON")
    print("--------------------")

    print(
        f"{'Target':<25}"
        f"{'ML Prediction':>16}"
        f"{'Physics Result':>17}"
        f"{'Difference':>15}"
    )

    for target, model_type in model_selection.items():

        model_path = f"ml/models/{target}_{model_type}.pkl"

        model = joblib.load(model_path)

        prediction = float(model.predict(input_data)[0])
        actual = float(actual_results[target])

        difference = abs(prediction - actual)

        print(
            f"{target:<25}"
            f"{prediction:>16.4f}"
            f"{actual:>17.4f}"
            f"{difference:>15.4f}"
        )


if __name__ == "__main__":
    predict_projectile()

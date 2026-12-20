import os
import math

import joblib
import numpy as np
import pandas as pd

from flask import Flask, jsonify, render_template, request

from physics.simulator import simulate_trajectory

app = Flask(__name__)


# Best-performing model for each prediction target
MODEL_SELECTION = {
    "maximum_height": "xgboost",
    "horizontal_range": "xgboost",
    "flight_duration": "xgboost",
    "final_velocity": "xgboost",
    "maximum_drag_force": "random_forest"
}
# Load trained ML models once when the application starts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "ml", "models")

ML_MODELS = {}

for target, model_type in MODEL_SELECTION.items():

    model_path = os.path.join(
        MODEL_DIR,
        f"{target}_{model_type}.pkl"
    )

    ML_MODELS[target] = joblib.load(model_path)

print("ProjectileX: All ML models loaded successfully.")
def validate_simulation_inputs(data):

    if not isinstance(data, dict):
        raise ValueError("Request data must be a valid JSON object.")

    required_fields = [
        "initial_velocity",
        "launch_angle",
        "mass",
        "diameter",
        "drag_coefficient"
    ]

    defaults = {
        "air_density": 1.225,
        "gravity": 9.81,
        "launch_height": 0.0
    }

    inputs = {}

    # Check required fields
    for field in required_fields:
        if field not in data or data[field] is None or data[field] == "":
            raise ValueError(f"{field} is required.")

    # Read required and optional fields
    for field in required_fields + list(defaults.keys()):

        value = data.get(field, defaults.get(field))

        if isinstance(value, bool):
            raise ValueError(f"{field} must be a numeric value.")

        try:
            value = float(value)
        except (ValueError, TypeError):
            raise ValueError(f"{field} must be a valid number.")

        if not math.isfinite(value):
            raise ValueError(f"{field} must be a finite number.")

        inputs[field] = value

    # Physical constraints
    if inputs["initial_velocity"] <= 0:
        raise ValueError("Initial velocity must be greater than zero.")

    if not 0 < inputs["launch_angle"] < 90:
        raise ValueError("Launch angle must be between 0 and 90 degrees.")

    if inputs["mass"] <= 0:
        raise ValueError("Mass must be greater than zero.")

    if inputs["diameter"] <= 0:
        raise ValueError("Diameter must be greater than zero.")

    if inputs["drag_coefficient"] <= 0:
        raise ValueError("Drag coefficient must be greater than zero.")

    if inputs["air_density"] <= 0:
        raise ValueError("Air density must be greater than zero.")

    if inputs["gravity"] <= 0:
        raise ValueError("Gravity must be greater than zero.")

    if inputs["launch_height"] < 0:
        raise ValueError("Launch height cannot be negative.")

    return inputs

def load_ml_predictions(input_data):

    predictions = {}

    for target, model in ML_MODELS.items():

        predictions[target] = float(
            model.predict(input_data)[0]
        )

    return predictions


@app.route("/")
def home():
    return render_template("index.html")



@app.route("/api/health")
def health():

    return jsonify({
        "status": "healthy",
        "message": "ProjectileX backend is operational"
    })


@app.route("/api/simulate", methods=["POST"])
def simulate():

    try:

        data = request.get_json(silent=True)

        if not isinstance(data, dict):
            return jsonify({"error": "A JSON object is required"}), 400

        # Read input parameters
        # Validate and read input parameters
        inputs = validate_simulation_inputs(data)

        velocity = inputs["initial_velocity"]
        angle = inputs["launch_angle"]
        mass = inputs["mass"]
        diameter = inputs["diameter"]
        cd = inputs["drag_coefficient"]

        air_density = inputs["air_density"]
        gravity = inputs["gravity"]
        launch_height = inputs["launch_height"]

        

        # Prepare ML input in the same feature order used during training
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

        # Run physics simulation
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

        # Physics results
        physics_results = {
            "maximum_height": float(simulation["maximum_height"]),
            "horizontal_range": float(simulation["horizontal_range"]),
            "flight_duration": float(simulation["flight_time"]),
            "final_velocity": float(simulation["speed"][-1]),
            "maximum_drag_force": float(np.max(simulation["drag_force"]))
        }

        # ML predictions
        ml_predictions = load_ml_predictions(input_data)

        # Calculate prediction differences
        differences = {
            target: abs(ml_predictions[target] - physics_results[target])
            for target in physics_results
        }

        # Trajectory coordinates
        trajectory = {
            "time": simulation["time"].tolist(),
            "x": simulation["x"].tolist(),
            "y": simulation["y"].tolist(),

            "velocity_x": simulation["velocity_x"].tolist(),
            "velocity_y": simulation["velocity_y"].tolist(),
            "speed": simulation["speed"].tolist(),

            "acceleration_x": simulation["acceleration_x"].tolist(),
            "acceleration_y": simulation["acceleration_y"].tolist()
            }

        return jsonify({
            "physics_results": physics_results,
            "ml_predictions": ml_predictions,
            "differences": differences,
            "trajectory": trajectory
        })

    except (ValueError, TypeError, KeyError) as error:

        return jsonify({
            "error": f"Invalid input: {error}"
        }), 400

    except (RuntimeError, OSError) as error:

        return jsonify({
            "error": str(error)
        }), 500
    except Exception:
        app.logger.exception("Unexpected error during projectile simulation.")

        return jsonify({
            "error": "An unexpected server error occurred. Please try again."
        }), 500


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )

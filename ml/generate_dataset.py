
import os
import numpy as np
import pandas as pd

from physics.simulator import simulate_trajectory


def generate_dataset(num_samples=1000, random_state=42):

    rng = np.random.default_rng(random_state)

    records = []

    print(f"Generating {num_samples} projectile simulations...")

    for i in range(num_samples):

        # Generate random physical parameters
        initial_velocity = rng.uniform(5, 50)
        launch_angle = rng.uniform(10, 80)
        mass = rng.uniform(0.1, 10)
        diameter = rng.uniform(0.02, 0.30)
        drag_coefficient = rng.uniform(0.1, 1.5)
        air_density = rng.uniform(0.9, 1.3)
        gravity = rng.uniform(9.7, 9.9)
        launch_height = rng.uniform(0, 5)

        try:
            result = simulate_trajectory(
                initial_velocity=initial_velocity,
                launch_angle=launch_angle,
                mass=mass,
                diameter=diameter,
                drag_coefficient=drag_coefficient,
                air_density=air_density,
                gravity=gravity,
                launch_height=launch_height
            )

            records.append({
                "initial_velocity": initial_velocity,
                "launch_angle": launch_angle,
                "mass": mass,
                "diameter": diameter,
                "drag_coefficient": drag_coefficient,
                "air_density": air_density,
                "gravity": gravity,
                "launch_height": launch_height,

                "maximum_height": result["maximum_height"],
                "horizontal_range": result["horizontal_range"],
                "flight_duration": result["flight_time"],
                "final_velocity": result["speed"][-1],
                "maximum_drag_force": np.max(result["drag_force"])
            })

        except (ValueError, RuntimeError) as error:
            print(f"Simulation {i + 1} skipped: {error}")

        if (i + 1) % 100 == 0:
            print(f"Completed {i + 1}/{num_samples} simulations")

    # Convert records into a DataFrame
    df = pd.DataFrame(records)

    # Create dataset directory if it does not exist
    os.makedirs("dataset", exist_ok=True)

    # Save dataset
    output_path = os.path.join(
        "dataset",
        "projectile_dataset.csv"
    )

    df.to_csv(output_path, index=False)

    print("\nDataset generation completed!")
    print(f"Total valid records: {len(df)}")
    print(f"Dataset saved to: {output_path}")

    return df


if __name__ == "__main__":
    generate_dataset(num_samples=5000)

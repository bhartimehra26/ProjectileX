
from physics.projectile import calculate_ideal_trajectory

result = calculate_ideal_trajectory(
    initial_velocity=20,
    launch_angle=45
)

print("PROJECTILEX - IDEAL TRAJECTORY RESULTS")
print("--------------------------------------")

print("Initial velocity: 20 m/s")
print("Launch angle: 45 degrees")

print(f"Maximum height: {result['maximum_height']:.2f} m")
print(f"Horizontal range: {result['horizontal_range']:.2f} m")
print(f"Flight duration: {result['flight_time']:.2f} seconds")

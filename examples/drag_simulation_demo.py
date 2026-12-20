
from physics.simulator import simulate_trajectory

result = simulate_trajectory(
    initial_velocity=30,
    launch_angle=45,
    mass=1.0,
    diameter=0.1,
    drag_coefficient=0.47
)

print("\nPROJECTILEX - DRAG SIMULATION")
print("--------------------------------")

print(f"Maximum height: {result['maximum_height']:.2f} m")
print(f"Horizontal range: {result['horizontal_range']:.2f} m")
print(f"Flight duration: {result['flight_time']:.2f} seconds")

print(f"Maximum drag force: {max(result['drag_force']):.4f} N")

print(
    f"Initial speed: {result['speed'][0]:.2f} m/s"
)

print(
    f"Final speed: {result['speed'][-1]:.2f} m/s"
)


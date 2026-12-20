
import numpy as np
from scipy.integrate import solve_ivp

from physics.drag_model import calculate_acceleration


def simulate_trajectory(
    initial_velocity,
    launch_angle,
    mass,
    diameter,
    drag_coefficient,
    air_density=1.225,
    gravity=9.81,
    launch_height=0.0,
    num_points=500
):
    """
    Simulate projectile motion with aerodynamic drag.

    Assumptions:
        - Two-dimensional motion
        - Constant gravitational acceleration
        - Quadratic aerodynamic drag
        - Constant drag coefficient
        - Still air
        - Flat landing surface at y = 0
        - No spin or lift

    Returns:
        Dictionary containing trajectory, velocity,
        acceleration, drag and energy information.
    """

    # Validate inputs
    if initial_velocity <= 0:
        raise ValueError("Initial velocity must be positive.")

    if not 0 < launch_angle < 90:
        raise ValueError("Launch angle must be between 0 and 90 degrees.")

    if mass <= 0 or diameter <= 0:
        raise ValueError("Mass and diameter must be positive.")

    if drag_coefficient < 0:
        raise ValueError("Drag coefficient cannot be negative.")

    if air_density <= 0 or gravity <= 0:
        raise ValueError("Air density and gravity must be positive.")

    if launch_height < 0:
        raise ValueError("Launch height cannot be negative.")

    if num_points < 2:
        raise ValueError("At least two output points are required.")

    # Convert launch angle to radians
    angle_rad = np.radians(launch_angle)

    # Initial velocity components
    vx_initial = initial_velocity * np.cos(angle_rad)
    vy_initial = initial_velocity * np.sin(angle_rad)

    # Initial state: x, y, vx, vy
    initial_state = [
        0.0,
        launch_height,
        vx_initial,
        vy_initial
    ]

    # Define the differential equations
    def equations(time, state):

        x, y, vx, vy = state

        acceleration = calculate_acceleration(
            velocity_x=vx,
            velocity_y=vy,
            mass=mass,
            diameter=diameter,
            drag_coefficient=drag_coefficient,
            air_density=air_density,
            gravity=gravity
        )

        return [
            vx,
            vy,
            acceleration["acceleration_x"],
            acceleration["acceleration_y"]
        ]

    # Stop simulation when projectile reaches ground
    def ground_event(time, state):
        return state[1]

    ground_event.terminal = True
    ground_event.direction = -1

    # Integrate the equations of motion
    solution = solve_ivp(
        equations,
        t_span=(0, 300),
        y0=initial_state,
        events=ground_event,
        method="RK45",
        dense_output=True,
        rtol=1e-7,
        atol=1e-9,
        max_step=0.1
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    if len(solution.t_events[0]) == 0:
        raise RuntimeError(
            "Projectile did not reach the ground within 300 seconds."
        )

    # Obtain exact landing time
    flight_time = solution.t_events[0][0]

    # Generate evenly spaced output times
    time = np.linspace(0, flight_time, num_points)

    # Evaluate numerical solution at these times
    trajectory = solution.sol(time)

    x = trajectory[0]
    y = trajectory[1]
    velocity_x = trajectory[2]
    velocity_y = trajectory[3]

    # Correct numerical landing position
    y[-1] = 0.0

    # Calculate resultant velocity
    speed = np.sqrt(velocity_x**2 + velocity_y**2)

    # Calculate drag force and acceleration at each point
    drag_force = []
    acceleration_x = []
    acceleration_y = []

    for vx, vy in zip(velocity_x, velocity_y):

        result = calculate_acceleration(
            velocity_x=vx,
            velocity_y=vy,
            mass=mass,
            diameter=diameter,
            drag_coefficient=drag_coefficient,
            air_density=air_density,
            gravity=gravity
        )

        drag_force.append(result["drag_force"])
        acceleration_x.append(result["acceleration_x"])
        acceleration_y.append(result["acceleration_y"])

    drag_force = np.array(drag_force)
    acceleration_x = np.array(acceleration_x)
    acceleration_y = np.array(acceleration_y)

    # Calculate energy
    kinetic_energy = 0.5 * mass * speed**2
    potential_energy = mass * gravity * y
    total_mechanical_energy = kinetic_energy + potential_energy

    return {
        "time": time,
        "x": x,
        "y": y,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "speed": speed,
        "acceleration_x": acceleration_x,
        "acceleration_y": acceleration_y,
        "drag_force": drag_force,
        "kinetic_energy": kinetic_energy,
        "potential_energy": potential_energy,
        "total_mechanical_energy": total_mechanical_energy,
        "maximum_height": float(np.max(y)),
        "horizontal_range": float(x[-1]),
        "flight_time": float(flight_time)
    }

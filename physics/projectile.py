
import numpy as np


def calculate_ideal_trajectory(
    initial_velocity,
    launch_angle,
    gravity=9.81,
    time_step=0.01
):
    """
    Calculate ideal projectile motion without air resistance.

    Parameters:
        initial_velocity: Initial speed in m/s
        launch_angle: Launch angle in degrees
        gravity: Gravitational acceleration in m/s^2
        time_step: Time interval in seconds

    Returns:
        Dictionary containing trajectory and motion metrics.
    """

    if initial_velocity <= 0:
        raise ValueError("Initial velocity must be positive.")

    if not 0 < launch_angle < 90:
        raise ValueError("Launch angle must be between 0 and 90 degrees.")

    if gravity <= 0 or time_step <= 0:
        raise ValueError("Gravity and time step must be positive.")

    angle_rad = np.radians(launch_angle)

    vx = initial_velocity * np.cos(angle_rad)
    vy = initial_velocity * np.sin(angle_rad)

    flight_time = (2 * vy) / gravity

    time = np.arange(0, flight_time + time_step, time_step)
    time = time[time <= flight_time]

    x = vx * time
    y = vy * time - 0.5 * gravity * time**2

    # Ensuring exact landing point is included.
    time = np.append(time, flight_time)
    x = np.append(x, vx * flight_time)
    y = np.append(y, 0.0)

    maximum_height = (vy**2) / (2 * gravity)
    horizontal_range = vx * flight_time

    velocity_x = np.full_like(time, vx)
    velocity_y = vy - gravity * time

    return {
        "time": time,
        "x": x,
        "y": y,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "maximum_height": maximum_height,
        "horizontal_range": horizontal_range,
        "flight_time": flight_time
    }

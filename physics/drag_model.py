import numpy as np


def calculate_drag_force(
    velocity_x,
    velocity_y,
    diameter,
    drag_coefficient,
    air_density=1.225
):
    """
    Calculate aerodynamic drag force components.

    Assumes still air and a constant drag coefficient.

    Parameters:
        velocity_x: Horizontal velocity (m/s)
        velocity_y: Vertical velocity (m/s)
        diameter: Projectile diameter (m)
        drag_coefficient: Drag coefficient (dimensionless)
        air_density: Air density (kg/m^3)

    Returns:
        Dictionary containing drag force magnitude and components.
    """

    if diameter <= 0:
        raise ValueError("Diameter must be positive.")

    if drag_coefficient < 0:
        raise ValueError("Drag coefficient cannot be negative.")

    if air_density <= 0:
        raise ValueError("Air density must be positive.")

    # cross-sectional area
    area = np.pi * (diameter / 2) ** 2

    #resultant speed
    speed = np.sqrt(velocity_x**2 + velocity_y**2)

    #drag force magnitude
    drag_force = (
        0.5
        * air_density
        * drag_coefficient
        * area
        * speed**2
    )

    # Resolving drag into horizontal and vertical components
    if speed == 0:
        drag_x = 0.0
        drag_y = 0.0
    else:
        drag_x = -drag_force * velocity_x / speed
        drag_y = -drag_force * velocity_y / speed

    return {
        "area": area,
        "speed": speed,
        "drag_force": drag_force,
        "drag_x": drag_x,
        "drag_y": drag_y
    }


def calculate_acceleration(
    velocity_x,
    velocity_y,
    mass,
    diameter,
    drag_coefficient,
    air_density=1.225,
    gravity=9.81
):
    """
    Calculate acceleration due to aerodynamic drag and gravity.
    """

    if mass <= 0:
        raise ValueError("Mass must be positive.")

    if gravity < 0:
        raise ValueError("Gravity cannot be negative.")

    drag = calculate_drag_force(
        velocity_x,
        velocity_y,
        diameter,
        drag_coefficient,
        air_density
    )

    acceleration_x = drag["drag_x"] / mass
    acceleration_y = -gravity + drag["drag_y"] / mass

    return {
        "acceleration_x": acceleration_x,
        "acceleration_y": acceleration_y,
        "drag_force": drag["drag_force"],
        "drag_x": drag["drag_x"],
        "drag_y": drag["drag_y"]
    }

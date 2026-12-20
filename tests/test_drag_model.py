import pytest

from physics.drag_model import (
    calculate_drag_force,
    calculate_acceleration
)


def test_drag_force_is_positive():

    result = calculate_drag_force(
        velocity_x=20,
        velocity_y=10,
        diameter=0.1,
        drag_coefficient=0.47
    )

    assert result["drag_force"] > 0
    assert result["area"] > 0


def test_drag_opposes_motion():

    result = calculate_drag_force(
        velocity_x=20,
        velocity_y=10,
        diameter=0.1,
        drag_coefficient=0.47
    )

    assert result["drag_x"] < 0
    assert result["drag_y"] < 0


def test_zero_velocity_produces_zero_drag():

    result = calculate_drag_force(
        velocity_x=0,
        velocity_y=0,
        diameter=0.1,
        drag_coefficient=0.47
    )

    assert result["drag_force"] == 0
    assert result["drag_x"] == 0
    assert result["drag_y"] == 0


def test_acceleration():

    result = calculate_acceleration(
        velocity_x=20,
        velocity_y=10,
        mass=1.0,
        diameter=0.1,
        drag_coefficient=0.47
    )

    assert result["acceleration_x"] < 0
    assert result["acceleration_y"] < -9.81


def test_invalid_mass():

    with pytest.raises(ValueError):
        calculate_acceleration(
            velocity_x=20,
            velocity_y=10,
            mass=0,
            diameter=0.1,
            drag_coefficient=0.47
        )


def test_invalid_diameter():

    with pytest.raises(ValueError):
        calculate_drag_force(
            velocity_x=20,
            velocity_y=10,
            diameter=-0.1,
            drag_coefficient=0.47
        )

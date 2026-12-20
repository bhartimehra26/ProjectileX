
import pytest

from physics.projectile import calculate_ideal_trajectory


def test_basic_projectile_motion():

    result = calculate_ideal_trajectory(
        initial_velocity=20,
        launch_angle=45
    )

    assert result["maximum_height"] > 0
    assert result["horizontal_range"] > 0
    assert result["flight_time"] > 0

    assert result["y"][0] == 0
    assert result["y"][-1] == 0


def test_invalid_velocity():

    with pytest.raises(ValueError):
        calculate_ideal_trajectory(
            initial_velocity=-10,
            launch_angle=45
        )


def test_invalid_angle():

    with pytest.raises(ValueError):
        calculate_ideal_trajectory(
            initial_velocity=20,
            launch_angle=100
        )

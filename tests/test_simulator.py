
import pytest

from physics.simulator import simulate_trajectory
from physics.projectile import calculate_ideal_trajectory


def get_sample_result(drag_coefficient=0.47):

    return simulate_trajectory(
        initial_velocity=30,
        launch_angle=45,
        mass=1.0,
        diameter=0.1,
        drag_coefficient=drag_coefficient
    )


def test_simulation_returns_valid_results():

    result = get_sample_result()

    assert result["horizontal_range"] > 0
    assert result["maximum_height"] > 0
    assert result["flight_time"] > 0


def test_projectile_starts_at_origin():

    result = get_sample_result()

    assert result["x"][0] == pytest.approx(0)
    assert result["y"][0] == pytest.approx(0)


def test_projectile_lands_on_ground():

    result = get_sample_result()

    assert result["y"][-1] == pytest.approx(0, abs=1e-8)


def test_drag_reduces_horizontal_range():

    drag_result = get_sample_result(drag_coefficient=0.47)

    ideal_result = calculate_ideal_trajectory(
        initial_velocity=30,
        launch_angle=45
    )

    assert (
        drag_result["horizontal_range"]
        < ideal_result["horizontal_range"]
    )


def test_zero_drag_approximates_ideal_motion():

    result = get_sample_result(drag_coefficient=0)

    ideal = calculate_ideal_trajectory(
        initial_velocity=30,
        launch_angle=45
    )

    assert result["horizontal_range"] == pytest.approx(
        ideal["horizontal_range"], rel=1e-5
    )

    assert result["maximum_height"] == pytest.approx(
        ideal["maximum_height"], rel=1e-5
    )

    assert result["flight_time"] == pytest.approx(
        ideal["flight_time"], rel=1e-5
    )


def test_velocity_and_energy_are_calculated():

    result = get_sample_result()

    assert len(result["speed"]) == 500
    assert len(result["drag_force"]) == 500
    assert len(result["kinetic_energy"]) == 500
    assert len(result["potential_energy"]) == 500

    assert all(result["drag_force"] >= 0)


def test_invalid_mass_is_rejected():

    with pytest.raises(ValueError):

        simulate_trajectory(
            initial_velocity=30,
            launch_angle=45,
            mass=0,
            diameter=0.1,
            drag_coefficient=0.47
        )

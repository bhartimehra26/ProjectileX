
import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True

    with app.test_client() as test_client:
        yield test_client


def test_valid_simulation_request(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 30,
            "launch_angle": 45,
            "mass": 1,
            "diameter": 0.1,
            "drag_coefficient": 0.47
        }
    )

    assert response.status_code == 200

    data = response.get_json()

    assert "physics_results" in data
    assert "ml_predictions" in data
    assert "differences" in data
    assert "trajectory" in data


@pytest.mark.parametrize("input_data", [
    {
        "initial_velocity": -10,
        "launch_angle": 45,
        "mass": 1,
        "diameter": 0.1,
        "drag_coefficient": 0.47
    },
    {
        "initial_velocity": 30,
        "launch_angle": 90,
        "mass": 1,
        "diameter": 0.1,
        "drag_coefficient": 0.47
    },
    {
        "initial_velocity": 30,
        "launch_angle": 45,
        "mass": 0,
        "diameter": 0.1,
        "drag_coefficient": 0.47
    }
])
def test_invalid_simulation_requests(client, input_data):
    response = client.post("/api/simulate", json=input_data)

    assert response.status_code == 400


def test_missing_input(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 30,
            "launch_angle": 45
        }
    )

    assert response.status_code == 400


def test_health_endpoint(client):
    response = client.get("/api/health")

    assert response.status_code == 200

    data = response.get_json()

    assert data["status"] == "healthy"


def test_high_velocity_simulation(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 100,
            "launch_angle": 45,
            "mass": 2,
            "diameter": 0.1,
            "drag_coefficient": 0.47
        }
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["physics_results"]["maximum_height"] > 0
    assert data["physics_results"]["horizontal_range"] > 0
    assert data["physics_results"]["flight_duration"] > 0


def test_high_launch_height(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 30,
            "launch_angle": 45,
            "mass": 1,
            "diameter": 0.1,
            "drag_coefficient": 0.47,
            "launch_height": 100
        }
    )

    assert response.status_code == 200

    data = response.get_json()

    assert data["physics_results"]["maximum_height"] >= 100
    assert data["physics_results"]["flight_duration"] > 0


def test_small_diameter_simulation(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 30,
            "launch_angle": 45,
            "mass": 1,
            "diameter": 0.001,
            "drag_coefficient": 0.47
        }
    )

    assert response.status_code == 200


@pytest.mark.parametrize("invalid_value", [
    float("nan"),
    float("inf"),
    float("-inf"),
    True,
    "thirty"
])
def test_invalid_velocity_values(client, invalid_value):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": invalid_value,
            "launch_angle": 45,
            "mass": 1,
            "diameter": 0.1,
            "drag_coefficient": 0.47
        }
    )

    assert response.status_code == 400


def test_non_object_json_payload(client):
    response = client.post(
        "/api/simulate",
        json=[30, 45, 1, 0.1, 0.47]
    )

    assert response.status_code == 400


import math


def test_simulation_outputs_are_finite(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 30,
            "launch_angle": 45,
            "mass": 1,
            "diameter": 0.1,
            "drag_coefficient": 0.47
        }
    )

    assert response.status_code == 200

    data = response.get_json()

    # Check physics results
    for value in data["physics_results"].values():
        assert isinstance(value, (int, float))
        assert math.isfinite(value)

    # Check ML predictions
    for value in data["ml_predictions"].values():
        assert isinstance(value, (int, float))
        assert math.isfinite(value)

    # Check trajectory values
    for values in data["trajectory"].values():
        for value in values:
            assert math.isfinite(value)


def test_simulation_outputs_are_physically_valid(client):
    response = client.post(
        "/api/simulate",
        json={
            "initial_velocity": 30,
            "launch_angle": 45,
            "mass": 1,
            "diameter": 0.1,
            "drag_coefficient": 0.47
        }
    )

    assert response.status_code == 200

    results = response.get_json()["physics_results"]

    assert results["maximum_height"] >= 0
    assert results["horizontal_range"] >= 0
    assert results["flight_duration"] > 0
    assert results["final_velocity"] >= 0
    assert results["maximum_drag_force"] >= 0

let animationFrame = 0;
let animationInterval = null;
let currentTrajectory = null;
let animationSpeed = 1;
const form = document.getElementById("simulationForm");

form.addEventListener("submit", async function (event) {

    event.preventDefault();

    const button = document.getElementById("simulateButton");
    const status = document.getElementById("statusMessage");

    button.disabled = true;
    button.textContent = "Simulating...";
    status.textContent = "Running physics simulation and ML predictions...";

    const inputData = {
        initial_velocity: Number(document.getElementById("velocity").value),
        launch_angle: Number(document.getElementById("angle").value),
        mass: Number(document.getElementById("mass").value),
        diameter: Number(document.getElementById("diameter").value),
        drag_coefficient: Number(document.getElementById("cd").value),
        air_density: Number(document.getElementById("airDensity").value),
        gravity: Number(document.getElementById("gravity").value),
        launch_height: Number(document.getElementById("launchHeight").value)
    };

    try {

        const response = await fetch("/api/simulate", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputData)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Simulation failed.");
        }

        document.getElementById("resultsPlaceholder").hidden = true;
        document.getElementById("resultsContainer").hidden = false;

        displayResults(data);
        displayComparisonTable(data);
        drawTrajectory(data.trajectory);
        drawVelocityChart(data.trajectory);
        drawAccelerationChart(data.trajectory);

        status.textContent = "Simulation completed successfully.";

    } catch (error) {

        status.textContent = error.message;

    } finally {

        button.disabled = false;
        button.textContent = "Run Simulation";

    }

});


function displayResults(data) {

    const labels = {
        maximum_height: "Maximum Height (m)",
        horizontal_range: "Horizontal Range (m)",
        flight_duration: "Flight Duration (s)",
        final_velocity: "Final Velocity (m/s)",
        maximum_drag_force: "Maximum Drag Force (N)"
    };

    function createCards(results, isDifference = false) {

        return Object.entries(results).map(([key, value]) => {

            return `
                <div class="result-card">
                    <span>${labels[key]}</span>
                    <strong>${Number(value).toFixed(4)}</strong>
                </div>
            `;

        }).join("");

    }

    document.getElementById("physicsResults").innerHTML =
        createCards(data.physics_results);

    document.getElementById("mlResults").innerHTML =
        createCards(data.ml_predictions);

    document.getElementById("differenceResults").innerHTML =
        createCards(data.differences, true);

}


function displayComparisonTable(data) {
    const tableBody = document.getElementById("comparisonTableBody");

    const physics = data.physics_results;
    const predictions = data.ml_predictions;
    const differences = data.differences;

    const parameterLabels = {
        maximum_height: "Maximum Height (m)",
        horizontal_range: "Horizontal Range (m)",
        flight_duration: "Flight Duration (s)",
        final_velocity: "Final Velocity (m/s)",
        maximum_drag_force: "Maximum Drag Force (N)"
    };

    tableBody.innerHTML = "";

    Object.keys(parameterLabels).forEach(key => {
        const row = document.createElement("tr");

        const physicsValue = Number(physics[key]);
        const mlValue = Number(predictions[key]);
        const difference = Number(differences[key]);

        const percentageError = physicsValue !== 0
            ? (difference / Math.abs(physicsValue)) * 100
            : null;

        row.innerHTML = `
            <td>${parameterLabels[key]}</td>
            <td>${physicsValue.toFixed(4)}</td>
            <td>${mlValue.toFixed(4)}</td>
            <td>${difference.toFixed(4)}</td>
            <td>${percentageError !== null? percentageError.toFixed(2) + "%": "N/A"}</td>
        `;
        tableBody.appendChild(row);
    });
    const summary = document.getElementById("accuracySummary");

const errors = Object.keys(parameterLabels)
    .map(key => {
        const physicsValue = Number(physics[key]);
        const difference = Number(differences[key]);

        if (physicsValue === 0) return null;

        return (difference / Math.abs(physicsValue)) * 100;
    })
    .filter(error => error !== null && Number.isFinite(error));

const averageError = errors.length > 0
    ? errors.reduce((total, error) => total + error, 0) / errors.length
    : null;

let interpretation = "Unable to calculate prediction accuracy.";

if (averageError !== null) {
    if (averageError < 5) {
        interpretation = "Very close overall predictions.";
    } else if (averageError < 10) {
        interpretation = "Close overall predictions.";
    } else if (averageError < 20) {
        interpretation = "Moderate differences in overall predictions.";
    } else {
        interpretation = "High differences in overall predictions.";
    }
}

summary.innerHTML = `
    <h4>Prediction Accuracy Summary</h4>
    <p>Average percentage error: ${
        averageError !== null ? averageError.toFixed(2) + "%" : "N/A"
    }</p>
    <p>${interpretation}</p>
`;
}


function drawTrajectory(trajectory) {

    stopAnimation();

    currentTrajectory = trajectory;
    animationFrame = 0;

    const x = trajectory.x;
    const y = trajectory.y;

    const maxHeight = Math.max(...y);
    const maxHeightIndex = y.indexOf(maxHeight);

    const data = [
        {
            x: x,
            y: y,
            mode: "lines",
            name: "Complete Trajectory",
            line: {
                color: "#cbd5e1",
                width: 2,
                dash: "dash"
            }
        },
        {
            x: [x[0]],
            y: [y[0]],
            mode: "lines",
            name: "Travelled Path",
            line: {
                color: "#1976D2",
                width: 3
            }
        },
        {
            x: [x[0]],
            y: [y[0]],
            mode: "markers",
            name: "Projectile",
            marker: {
                color: "#F44336",
                size: 13
            }
        },
        {
            x: [x[0]],
            y: [y[0]],
            mode: "markers",
            name: "Launch Point",
            marker: {
                color: "#43A047",
                size: 9
            }
        },
        {
            x: [x[x.length - 1]],
            y: [y[y.length - 1]],
            mode: "markers",
            name: "Landing Point",
            marker: {
                color: "#FF9800",
                size: 9
            }
        },
        {
            x: [x[maxHeightIndex]],
            y: [maxHeight],
            mode: "markers",
            name: "Maximum Height",
            marker: {
                color: "#9C27B0",
                size: 10
            }
        }
    ];

    const layout = {
        title: {
            text: "Animated Projectile Trajectory"
        },
        xaxis: {
            title: {
                text: "Horizontal Distance (m)"
            },
            zeroline: true
        },
        yaxis: {
            title: {
                text: "Vertical Height (m)"
            },
            zeroline: true
        },
        height: 450,
        margin: {
            l: 60,
            r: 30,
            t: 60,
            b: 60
        },
        showlegend: true
    };

    Plotly.newPlot(
        "trajectoryChart",
        data,
        layout,
        { responsive: true }
    );
}


function drawVelocityChart(trajectory) {

    const time = trajectory.time;

    const velocityX = {
        x: time,
        y: trajectory.velocity_x,
        type: "scatter",
        mode: "lines",
        name: "Horizontal Velocity (Vx)",
        line: {
            color: "#2563eb",
            width: 2.5
        }
    };

    const velocityY = {
        x: time,
        y: trajectory.velocity_y,
        type: "scatter",
        mode: "lines",
        name: "Vertical Velocity (Vy)",
        line: {
            color: "#16a34a",
            width: 2.5
        }
    };

    const speed = {
        x: time,
        y: trajectory.speed,
        type: "scatter",
        mode: "lines",
        name: "Resultant Speed",
        line: {
            color: "#ea580c",
            width: 2.5,
            dash: "dash"
        }
    };

    const layout = {

        title: "Velocity vs Time",

        xaxis: {
            title:
            {
                text: "Time (s)"
            },
            showgrid: true,
            gridcolor: "#e2e8f0"
        },

        yaxis: {
            title: {
                text: "Velocity (m/s)"
            },
            showgrid: true,
            gridcolor: "#e2e8f0"
        },

        hovermode: "x unified",

        legend: {
            orientation: "h",
            y: -0.25
        },

        margin: {
            t: 60,
            l: 65,
            r: 30,
            b: 90
        },

        plot_bgcolor: "#ffffff",
        paper_bgcolor: "#ffffff"
    };

    Plotly.newPlot(
        "velocityChart",
        [velocityX, velocityY, speed],
        layout,
        { responsive: true }
    );

}


function drawAccelerationChart(trajectory) {

    const time = trajectory.time;

    const accelerationX = {
        x: time,
        y: trajectory.acceleration_x,
        type: "scatter",
        mode: "lines",
        name: "Horizontal Acceleration (Ax)",
        line: {
            color: "#2563eb",
            width: 2.5
        }
    };

    const accelerationY = {
        x: time,
        y: trajectory.acceleration_y,
        type: "scatter",
        mode: "lines",
        name: "Vertical Acceleration (Ay)",
        line: {
            color: "#dc2626",
            width: 2.5
        }
    };

    const layout = {

        title: "Acceleration vs Time",

        xaxis: {
            title: {
                text: "Time (s)"
            },
            showgrid: true,
            gridcolor: "#e2e8f0"
        },

        yaxis: {
            title: {
                text: "Acceleration (m/s²)"
            },
            showgrid: true,
            gridcolor: "#e2e8f0",
            zeroline: true
        },

        hovermode: "x unified",

        legend: {
            orientation: "h",
            y: -0.25
        },

        margin: {
            t: 60,
            l: 65,
            r: 30,
            b: 90
        },

        plot_bgcolor: "#ffffff",
        paper_bgcolor: "#ffffff"
    };

    Plotly.newPlot(
        "accelerationChart",
        [accelerationX, accelerationY],
        layout,
        { responsive: true }
    );

}

let animationRequestId = null;
let animationStartTimestamp = null;
let animationStartTime = 0;


function stopAnimation() {

    if (animationRequestId !== null) {
        cancelAnimationFrame(animationRequestId);
        animationRequestId = null;
    }

    animationStartTimestamp = null;
}


function updateAnimation() {

    if (!currentTrajectory) {
        return;
    }

    const x = currentTrajectory.x;
    const y = currentTrajectory.y;
    const time = currentTrajectory.time;

    const travelledX = x.slice(0, animationFrame + 1);
    const travelledY = y.slice(0, animationFrame + 1);

    Plotly.restyle(
        "trajectoryChart",
        {
            x: [travelledX],
            y: [travelledY]
        },
        [1]
    );

    Plotly.restyle(
        "trajectoryChart",
        {
            x: [[x[animationFrame]]],
            y: [[y[animationFrame]]]
        },
        [2]
    );

    document.getElementById("animationProgress").textContent =
        `Simulation time: ${time[animationFrame].toFixed(2)} s / ${time[time.length - 1].toFixed(2)} s`;
}


function animateProjectile(timestamp) {

    if (!currentTrajectory) {
        stopAnimation();
        return;
    }

    if (animationStartTimestamp === null) {
        animationStartTimestamp = timestamp;
    }

    const elapsedTime = (timestamp - animationStartTimestamp) / 1000;

    const simulatedTime =
        animationStartTime + elapsedTime * animationSpeed;

    const time = currentTrajectory.time;

    while (
        animationFrame < time.length - 1 &&
        time[animationFrame + 1] <= simulatedTime
    ) {
        animationFrame++;
    }

    updateAnimation();

    if (animationFrame >= time.length - 1) {

        stopAnimation();

        document.getElementById("animationProgress").textContent =
            `Flight completed! Total flight time: ${time[time.length - 1].toFixed(2)} s`;

        return;
    }

    animationRequestId = requestAnimationFrame(animateProjectile);
}


function playAnimation() {

    if (!currentTrajectory || animationRequestId !== null) {
        return;
    }

    const time = currentTrajectory.time;

    if (animationFrame >= time.length - 1) {
        animationFrame = 0;
        updateAnimation();
    }

    animationStartTime = time[animationFrame];
    animationStartTimestamp = null;

    animationRequestId = requestAnimationFrame(animateProjectile);
}


function pauseAnimation() {

    stopAnimation();
}


function resetAnimation() {

    stopAnimation();

    animationFrame = 0;

    updateAnimation();

    document.getElementById("animationProgress").textContent =
        "Simulation time: 0.00 s";
}

document.getElementById("playButton").addEventListener(
    "click",
    playAnimation
);

document.getElementById("pauseButton").addEventListener(
    "click",
    pauseAnimation
);

document.getElementById("resetButton").addEventListener(
    "click",
    resetAnimation
);

document.getElementById("animationSpeed").addEventListener(
    "change",
    function () {
        animationSpeed = Number(this.value);

        if (animationInterval !== null) {
            pauseAnimation();
            playAnimation();
        }
    }
);
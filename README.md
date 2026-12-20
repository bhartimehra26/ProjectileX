# ProjectileX: A Physics-Based Projectile Trajectory Simulation and Prediction Platform

## 1. Project Overview

ProjectileX is a web-based physics simulation and machine learning platform that models and predicts projectile motion under ideal conditions and aerodynamic drag.

The application allows users to enter physical parameters such as initial velocity, launch angle, mass, diameter, drag coefficient, air density, gravity, and launch height.

It uses numerical integration to simulate projectile trajectories and machine learning models to estimate important motion characteristics.

The platform also provides interactive visualizations and a comparison between physics-based simulation results and machine learning predictions.

## 2. Key Features

- **Projectile Motion Simulation:** Models two-dimensional projectile motion.
- **Aerodynamic Drag:** Implements quadratic aerodynamic drag.
- **Numerical Integration:** Uses SciPy's `solve_ivp()` with the RK45 method.
- **Machine Learning Predictions:** Uses trained regression models to predict projectile motion metrics.
- **Model Comparison:** Evaluates Linear Regression, Random Forest, Gradient Boosting, and XGBoost.
- **Interactive Visualization:** Displays trajectory, velocity, and acceleration graphs using Plotly.
- **Trajectory Animation:** Provides playback controls and adjustable animation speeds.
- **Physics vs ML Comparison:** Displays simulation results alongside ML predictions and their differences.
- **Input Validation:** Checks user inputs against numerical and physical constraints.

## 3. Technology Stack

| Component | Technologies |
|---|---|
| Backend | Python, Flask |
| Physics Computation | NumPy, SciPy |
| Data Processing | Pandas |
| Machine Learning | Scikit-learn, XGBoost |
| Model Persistence | Joblib |
| Visualization | Plotly |
| Frontend | HTML, CSS, JavaScript |
| Testing | Pytest |

## 4. Physics Methodology

ProjectileX models two-dimensional projectile motion under ideal conditions and aerodynamic drag.

The simulation considers horizontal and vertical motion independently while accounting for the interaction between velocity, gravity, and aerodynamic resistance.

### 4.1 Ideal Projectile Motion

In ideal projectile motion, air resistance is neglected and gravitational acceleration is assumed constant.

The horizontal and vertical positions are calculated using:

**Horizontal position:**

$$
x(t) = v_0 \cos(\theta)t
$$

**Vertical position:**

$$
y(t) = h_0 + v_0 \sin(\theta)t - \frac{1}{2}gt^2
$$

Where:

- \(v_0\) represents initial velocity.
- \(\theta\) represents launch angle.
- \(h_0\) represents initial launch height.
- \(g\) represents gravitational acceleration.
- \(t\) represents elapsed time.

### 4.2 Aerodynamic Drag Model

ProjectileX implements quadratic aerodynamic drag.

The magnitude of drag force is:

$$
F_d = \frac{1}{2}\rho C_dAv^2
$$

Where:

- \(\rho\) is air density.
- \(C_d\) is the drag coefficient.
- \(A\) is the projectile's cross-sectional area.
- \(v\) is the resultant velocity.

For a circular cross-section:

$$
A = \frac{\pi d^2}{4}
$$

The drag force acts in the direction opposite to the projectile's velocity.

### 4.3 Equations of Motion with Drag

The horizontal and vertical acceleration components are:

$$
a_x = -\frac{F_d(v_x/v)}{m}
$$

$$
a_y = -g - \frac{F_d(v_y/v)}{m}
$$

Where:

- \(v_x\) and \(v_y\) are horizontal and vertical velocity components.
- \(v\) is the resultant speed.
- \(m\) is projectile mass.

The equations are integrated numerically to obtain projectile position and velocity over time.

### 4.4 Numerical Integration

ProjectileX uses the `solve_ivp()` function from SciPy with the Runge-Kutta 4(5) method (RK45).

The numerical solver calculates the projectile's state over time:

- Horizontal position.
- Vertical position.
- Horizontal velocity.
- Vertical velocity.

An event function detects downward crossing of ground level and terminates the simulation at impact.

### 4.5 Derived Physical Quantities

The application calculates:

**Resultant velocity:**

$$
v = \sqrt{v_x^2 + v_y^2}
$$

**Kinetic energy:**

$$
KE = \frac{1}{2}mv^2
$$

**Potential energy:**

$$
PE = mgy
$$

**Total mechanical energy:**

$$
E = KE + PE
$$

**Acceleration magnitude:**

$$
a = \sqrt{a_x^2 + a_y^2}
$$

The application also determines maximum height, horizontal range, flight duration, and maximum drag force from the simulated trajectory.

### 4.6 Simulation Assumptions

The current model assumes:

- Constant gravitational acceleration.
- Uniform air density.
- Constant drag coefficient.
- Still air without wind.
- Flat ground.
- Circular cross-sectional area for drag calculations.
- No spin or Magnus effect.

These assumptions establish a controlled simulation environment while leaving scope for more advanced aerodynamic modelling in future versions.

## 5. Machine Learning Methodology and Evaluation

ProjectileX integrates machine learning regression models to estimate important projectile motion metrics from physical input parameters.

### 5.1 Dataset Generation

A synthetic dataset containing 5,000 samples was generated using the physics simulation engine.

The dataset contains eight input features:

1. Initial velocity
2. Launch angle
3. Mass
4. Diameter
5. Drag coefficient
6. Air density
7. Gravitational acceleration
8. Launch height

Five target variables are predicted:

1. Maximum height
2. Horizontal range
3. Flight duration
4. Final velocity
5. Maximum drag force

### 5.2 Data Preprocessing

The dataset was divided into training and testing subsets using an 80:20 split.

Feature scaling was applied to the Linear Regression pipeline using StandardScaler. Tree-based models were trained without feature scaling.

### 5.3 Models Evaluated

Four regression algorithms were implemented and compared:

- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

### 5.4 Evaluation Metrics

The models were evaluated using four regression metrics:

- **Mean Absolute Error (MAE):** Measures the average absolute difference between predicted and actual values.
- **Mean Squared Error (MSE):** Measures the average squared prediction error.
- **Root Mean Squared Error (RMSE):** Represents prediction error in the target variable's original units.
- **R² Score:** Measures how much of the variance in the target variable is explained by the model.

### 5.5 Test-Set Model Comparison

The best-performing model for each target was selected based on the lowest test-set MAE.

| Prediction Target | Selected Model | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| Maximum Height | XGBoost | 1.5558 | 2.4303 | 0.9877 |
| Horizontal Range | XGBoost | 4.2976 | 6.4480 | 0.9838 |
| Flight Duration | XGBoost | 0.1064 | 0.1541 | 0.9942 |
| Final Velocity | XGBoost | 0.6460 | 0.9373 | 0.9919 |
| Maximum Drag Force | Random Forest | 0.8760 | 1.8132 | 0.9867 |

### 5.6 XGBoost Cross-Validation

Five-fold cross-validation was performed to examine the consistency of XGBoost performance.

| Prediction Target | Mean R² | R² Standard Deviation |
|---|---:|---:|
| Maximum Height | 0.9860 | 0.0020 |
| Horizontal Range | 0.9835 | 0.0016 |
| Flight Duration | 0.9929 | 0.0004 |
| Final Velocity | 0.9903 | 0.0008 |
| Maximum Drag Force | 0.9849 | 0.0024 |

The relatively low standard deviations indicate consistent XGBoost performance across the five validation folds.

### 5.7 Final Model Selection

Based on the held-out test-set MAE, ProjectileX uses a target-specific model selection strategy:

- XGBoost for maximum height.
- XGBoost for horizontal range.
- XGBoost for flight duration.
- XGBoost for final velocity.
- Random Forest for maximum drag force.

This hybrid approach allows each prediction target to use the model that performed best during the evaluation.

### 5.8 Interpretation and Limitations

The evaluation results demonstrate that the selected regression models can approximate the physics engine's calculated output metrics with relatively low errors on the generated dataset.

However, the dataset is synthetic and generated using the same physics simulation framework that defines the target values. Consequently, these results measure the models' ability to approximate the simulation system rather than their accuracy against independent experimental measurements.

The physics engine remains the primary source of trajectory calculations, while machine learning provides approximate predictions of selected summary metrics.

## 6. System Architecture

The application follows a layered architecture:

1. **Frontend Layer:** Collects user inputs and displays results and visualizations.
2. **Flask API Layer:** Validates requests and coordinates application operations.
3. **Physics Simulation Layer:** Calculates projectile trajectories and physical quantities.
4. **Machine Learning Layer:** Loads trained models and generates predictions.
5. **Response Layer:** Returns physics results, ML predictions, differences, and trajectory data to the frontend.

## 7. Project Structure

```text
ProjectileX/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── physics/
│   ├── __init__.py
│   ├── projectile.py
│   ├── drag_model.py
│   └── simulator.py
│
├── ml/
│   ├── __init__.py
│   ├── generate_dataset.py
│   ├── inspect_dataset.py
│   ├── preprocess.py
│   ├── train_linear_regression.py
│   ├── train_random_forest.py
│   ├── train_gradient_boosting.py
│   ├── train_xgboost.py
│   ├── compare_models.py
│   ├── cross_validate_xgboost.py
│   ├── feature_importance.py
│   ├── predict.py
│   └── models/
│
├── dataset/
│   └── processed/
│
├── analysis/
│   ├── analyze_dataset.py
│   └── plots/
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── script.js
│
└── tests/
    ├── test_projectile.py
    ├── test_drag_model.py
    ├── test_simulator.py
    └── test_api.py
```

## 8. Installation and Execution

### Prerequisites

- Python
- pip
- Git

### Clone the Repository

```bash
git clone https://github.com/bhartimehra26/ProjectileX.git
cd ProjectileX
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Generate the Dataset and Train Models

If the generated dataset and trained model files are not already present, run the following commands from the project root:

```bash
python -m ml.generate_dataset
python -m ml.preprocess
python -m ml.train_linear_regression
python -m ml.train_random_forest
python -m ml.train_gradient_boosting
python -m ml.train_xgboost
```

Run the model comparison and evaluation scripts as needed.

### Start the Application

```bash
python app.py
```

Open the application in your browser:

http://127.0.0.1:5000

## 9. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Loads the web application |
| GET | `/api/health` | Checks backend health |
| POST | `/api/simulate` | Runs a projectile simulation and generates ML predictions |

The simulation endpoint accepts JSON input containing the physical parameters and returns physics results, ML predictions, prediction differences, and trajectory coordinates.

## 10. Testing

Automated tests are implemented using Pytest.

Run the test suite:

```bash
python -m pytest tests/ -v
```

The current test suite contains 33 passing tests covering physics calculations, drag models, numerical simulation, and API functionality.

## 11. Assumptions and Limitations

The current implementation assumes:

- Uniform gravitational acceleration.
- Constant air density.
- Constant drag coefficient.
- Still air without wind.
- A flat ground surface.
- A circular cross-sectional area for drag calculations.
- No spin or Magnus effect.

The ML models are trained on synthetic data generated by the physics engine. Their evaluation results therefore measure how well they approximate that simulation system, not independent real-world accuracy.

Machine learning predictions are approximate and should not replace the physics simulation.

## 12. Future Enhancements

- Wind-aware projectile simulation.
- Variable atmospheric conditions.
- Spin and Magnus effect modelling.
- More advanced aerodynamic models.
- Fine-tuning using experimentally measured trajectory data.
- Improved machine learning architectures.
- Cloud deployment and user-specific simulation history.

---

**ProjectileX** combines classical mechanics, numerical methods, machine learning, and interactive web development in a unified simulation platform.
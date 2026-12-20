
import pandas as pd
import numpy as np
import os

# Load the synthetic dataset
df = pd.read_csv("dataset/projectile_dataset.csv")

print("\nPROJECTILEX - EXPLORATORY DATA ANALYSIS")
print("----------------------------------------")

# 1. Dataset dimensions
print("\n1. Dataset Shape:")
print(df.shape)

# 2. First five records
print("\n2. First Five Records:")
print(df.head())

# 3. Dataset information
print("\n3. Dataset Information:")
df.info()

# 4. Check missing values
print("\n4. Missing Values:")
print(df.isnull().sum())

# 5. Check duplicate records
print("\n5. Duplicate Records:")
print(df.duplicated().sum())

# 6. Statistical summary
print("\n6. Statistical Summary:")
print(df.describe())

# 7. Check infinite values
print("\n7. Infinite Values:")
print(np.isinf(df.select_dtypes(include=np.number)).sum())


import matplotlib.pyplot as plt

# Create directory for saving plots
os.makedirs("analysis/plots", exist_ok=True)

# Select target variables
target_features = [
    "maximum_height",
    "horizontal_range",
    "flight_duration",
    "final_velocity",
    "maximum_drag_force"
]

# Plot distributions
df[target_features].hist(
    figsize=(14, 10),
    bins=25,
    edgecolor="black"
)

plt.suptitle(
    "ProjectileX - Target Variable Distributions",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    "analysis/plots/target_distributions.png",
    dpi=300
)

plt.show()
plt.close()

print("\nTarget distribution plots generated.")


import seaborn as sns

# Calculate correlation matrix
correlation = df.corr(numeric_only=True)

# Generate heatmap
plt.figure(figsize=(13, 10))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    center=0
)

plt.title(
    "ProjectileX - Feature Correlation Heatmap",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    "analysis/plots/correlation_heatmap.png",
    dpi=300
)

plt.show()
plt.close()

print("\nCorrelation heatmap generated.")


plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="initial_velocity",
    y="horizontal_range",
    hue="drag_coefficient",
    palette="viridis"
)

plt.title("Initial Velocity vs Horizontal Range")
plt.xlabel("Initial Velocity (m/s)")
plt.ylabel("Horizontal Range (m)")

plt.tight_layout()

plt.savefig(
    "analysis/plots/velocity_vs_range.png",
    dpi=300
)

plt.show()
plt.close()



plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="launch_angle",
    y="maximum_height",
    hue="initial_velocity",
    palette="viridis"
)

plt.title("Launch Angle vs Maximum Height")
plt.xlabel("Launch Angle (degrees)")
plt.ylabel("Maximum Height (m)")
plt.legend(title="Initial Velocity (m/s)")

plt.tight_layout()

plt.savefig(
    "analysis/plots/angle_vs_height.png",
    dpi=300
)

plt.show()
plt.close()

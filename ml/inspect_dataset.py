import pandas as pd

df = pd.read_csv("dataset/projectile_dataset.csv")

print("\nPROJECTILEX DATASET")
print("-------------------")

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. First five records:")
print(df.head())

print("\n3. Dataset information:")
df.info()

print("\n4. Missing values:")
print(df.isnull().sum())

print("\n5. Statistical summary:")
print(df.describe())

# Investigate maximum drag force
print("\n6. MAXIMUM DRAG FORCE ANALYSIS")
print("------------------------------")

print("\nBasic statistics:")
print(df["maximum_drag_force"].describe())

print("\nDrag force distribution:")
print(
    df["maximum_drag_force"].quantile(
        [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    )
)

# Check relationship with important input features
print("\nCorrelation with maximum drag force:")

features = [
    "initial_velocity",
    "mass",
    "diameter",
    "drag_coefficient",
    "air_density",
    "launch_angle"
]

print(
    df[features + ["maximum_drag_force"]]
    .corr()["maximum_drag_force"]
    .sort_values(ascending=False)
)

# Check records with particularly low drag force
print("\nLowest 10 drag force records:")
print(
    df.nsmallest(10, "maximum_drag_force")[
        features + ["maximum_drag_force"]
    ]
)

# Check records with particularly high drag force
print("\nHighest 10 drag force records:")
print(
    df.nlargest(10, "maximum_drag_force")[
        features + ["maximum_drag_force"]
    ]
)

print("\nDataset inspection completed!")


# Check records closest to Test 3 parameters
print("\n7. TEST 3 SIMILARITY ANALYSIS")
print("-----------------------------")

test_input = {
    "initial_velocity": 20,
    "launch_angle": 25,
    "mass": 0.5,
    "diameter": 0.08,
    "drag_coefficient": 0.3,
    "air_density": 1.225,
    "gravity": 9.81,
    "launch_height": 0
}

# Normalize distances using each feature's range
feature_columns = list(test_input.keys())

normalized = (
    df[feature_columns] - df[feature_columns].min()
) / (
    df[feature_columns].max() - df[feature_columns].min()
)

normalized_test = pd.Series(test_input)

normalized_test = (
    normalized_test - df[feature_columns].min()
) / (
    df[feature_columns].max() - df[feature_columns].min()
)

distances = (
    (normalized - normalized_test) ** 2
).sum(axis=1) ** 0.5

closest_indices = distances.nsmallest(5).index

print("\nFive closest training records:")
print(
    df.loc[
        closest_indices,
        feature_columns + ["maximum_drag_force"]
    ]
)

print("\nDistance from Test 3:")
print(distances.loc[closest_indices])

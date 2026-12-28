
from pathlib import Path
import json

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT_DIR / "data" / "raw" / "data.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load the original dataset
df = pd.read_csv(RAW_PATH, sep=";")

# Normalize column names
df.columns = df.columns.str.strip()
df = df.rename(columns={"Nacionality": "Nationality"})

# Generate stable identifiers for knowledge graph entities
df.insert(
    0,
    "student_id",
    [f"student_{i:05d}" for i in range(1, len(df) + 1)]
)

# Exclude second-semester information
excluded_columns = [
    column for column in df.columns
    if "2nd sem" in column
]

# Separate features from target labels
X = df.drop(columns=excluded_columns + ["Target"])
y = df[["student_id", "Target"]].copy()

# Define categorical variables
categorical_features = [
    "Marital status",
    "Application mode",
    "Course",
    "Daytime/evening attendance",
    "Previous qualification",
    "Nationality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

numerical_features = [
    column for column in X.columns
    if column not in categorical_features + ["student_id"]
]

# Validate the prepared dataset
assert X["student_id"].is_unique
assert y["student_id"].is_unique
assert X["student_id"].equals(y["student_id"])
assert "Target" not in X.columns
assert not any("2nd sem" in col for col in X.columns)
assert len(X) == len(df)
assert len(categorical_features) + len(numerical_features) == 30

# Save the baseline dataset and separate labels
X.to_csv(OUTPUT_DIR / "D0_features.csv", index=False)
y.to_csv(OUTPUT_DIR / "target.csv", index=False)

# Save feature metadata for subsequent experiments
metadata = {
    "number_of_students": len(X),
    "number_of_predictors": X.shape[1] - 1,
    "identifier": "student_id",
    "target": "Target",
    "categorical_features": categorical_features,
    "numerical_features": numerical_features,
    "excluded_features": excluded_columns,
    "prediction_horizon": "End of first semester",
}

with open(
    OUTPUT_DIR / "feature_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# Display results
print("=" * 60)
print("D0 BASELINE DATASET")
print("=" * 60)

print(f"Students: {len(X)}")
print(f"Predictors: {X.shape[1] - 1}")
print(f"Categorical features: {len(categorical_features)}")
print(f"Numerical features: {len(numerical_features)}")
print(f"Feature dataset shape: {X.shape}")
print(f"Target dataset shape: {y.shape}")

print("\nNumerical features:")

for column in numerical_features:
    print(f" - {column}")

print("\nGenerated files:")

for filename in [
    "D0_features.csv",
    "target.csv",
    "feature_metadata.json"
]:
    print(f" - {filename}")

print("\nData preparation completed successfully.")

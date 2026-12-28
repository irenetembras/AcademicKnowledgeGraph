
from pathlib import Path

import pandas as pd


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "data.csv"

# Load the original dataset
df = pd.read_csv(DATA_PATH, sep=";")

# Display configuration
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# 1. Dataset overview
print_section("1. DATASET OVERVIEW")

print(f"Number of instances: {df.shape[0]}")
print(f"Number of columns: {df.shape[1]}")
print(f"Number of predictors: {df.shape[1] - 1}")


# 2. Columns and data types
print_section("2. COLUMNS AND DATA TYPES")

for index, column in enumerate(df.columns, start=1):
    print(f"{index:2}. {column}: {df[column].dtype}")


# 3. Missing values
print_section("3. MISSING VALUES")

missing_values = df.isna().sum()

print(f"Total missing values: {missing_values.sum()}")

if missing_values.sum() > 0:
    print(missing_values[missing_values > 0])


# 4. Duplicate records
print_section("4. DUPLICATE RECORDS")

print(f"Fully duplicated rows: {df.duplicated().sum()}")


# 5. Target distribution
print_section("5. TARGET DISTRIBUTION")

target_distribution = pd.DataFrame({
    "Count": df["Target"].value_counts(),
    "Percentage": df["Target"].value_counts(normalize=True) * 100
})

print(target_distribution.round(2))


# 6. Unique values
print_section("6. UNIQUE VALUES PER FEATURE")

for column in df.columns:
    print(f"{column}: {df[column].nunique()} unique values")


# 7. Numerical summary
print_section("7. DESCRIPTIVE STATISTICS")

print(df.describe().T.round(2))


# 8. First records
print_section("8. FIRST FIVE RECORDS")

print(df.head())


print("\nDataset inspection completed successfully.")

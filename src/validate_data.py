
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "data.csv"

df = pd.read_csv(DATA_PATH, sep=";")

# Remove whitespace from column names
df.columns = df.columns.str.strip()


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# First-semester academic variables
enrolled = df["Curricular units 1st sem (enrolled)"]
approved = df["Curricular units 1st sem (approved)"]
evaluations = df["Curricular units 1st sem (evaluations)"]
grade = df["Curricular units 1st sem (grade)"]
credited = df["Curricular units 1st sem (credited)"]
without_evaluations = df[
    "Curricular units 1st sem (without evaluations)"
]


# 1. Academic edge cases
print_section("1. ACADEMIC EDGE CASES")

checks = {
    "Students with zero enrolled units": enrolled == 0,
    "Students with zero approved units": approved == 0,
    "Students with zero evaluations": evaluations == 0,
    "Students with zero average grade": grade == 0,
    "Enrolled students without evaluations":
        (enrolled > 0) & (evaluations == 0),
    "Enrolled students without approved units":
        (enrolled > 0) & (approved == 0),
    "Zero grade despite positive evaluations":
        (grade == 0) & (evaluations > 0),
    "Zero grade despite approved units":
        (grade == 0) & (approved > 0),
    "Positive grade without approved units":
        (grade > 0) & (approved == 0),
    "Students with all enrolled units approved":
        (enrolled > 0) & (approved == enrolled),
}

for name, condition in checks.items():
    count = int(condition.sum())
    percentage = count / len(df) * 100
    print(f"{name}: {count} ({percentage:.2f}%)")


# 2. Potential semantic inconsistencies
print_section("2. POTENTIAL SEMANTIC INCONSISTENCIES")

checks = {
    "Approved units greater than enrolled units":
        approved > enrolled,
    "Credited units greater than enrolled units":
        credited > enrolled,
    "Evaluations greater than enrolled units":
        evaluations > enrolled,
    "Units without evaluations greater than enrolled units":
        without_evaluations > enrolled,
    "Approved units without evaluations":
        (approved > 0) & (evaluations == 0),
    "Grades outside the 0-20 range":
        (grade < 0) | (grade > 20),
}

for name, condition in checks.items():
    print(f"{name}: {int(condition.sum())}")


# 3. Course distribution
print_section("3. COURSE DISTRIBUTION")

print(df["Course"].value_counts().sort_index())


# 4. Financial information
print_section("4. FINANCIAL INFORMATION")

financial_columns = [
    "Debtor",
    "Tuition fees up to date",
    "Scholarship holder",
]

for column in financial_columns:
    print(f"\n{column}:")
    print(df[column].value_counts().sort_index())


print("\nFinancial status combinations:")

print(
    df.groupby(financial_columns)
    .size()
    .rename("Count")
    .reset_index()
    .to_string(index=False)
)


# 5. Categorical and binary values
print_section("5. CATEGORICAL AND BINARY VALUES")

columns = [
    "Previous qualification",
    "Mother's qualification",
    "Father's qualification",
    "Daytime/evening attendance",
    "International",
    "Educational special needs",
]

for column in columns:
    print(f"{column}: {sorted(df[column].unique().tolist())}")


# 6. First-semester feature selection
print_section("6. FEATURE SELECTION")

second_semester_columns = [
    column for column in df.columns
    if "2nd sem" in column
]

X = df.drop(columns=second_semester_columns + ["Target"])
y = df["Target"]

print("Excluded features:")

for column in second_semester_columns:
    print(f" - {column}")

print(f"\nCandidate feature matrix shape: {X.shape}")
print(f"Target shape: {y.shape}")

print("\nSemantic data validation completed successfully.")

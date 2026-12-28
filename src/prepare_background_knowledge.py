
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT_DIR / "data" / "external"
DATA_PATH = ROOT_DIR / "data" / "processed" / "D0_features.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Programme names from the UCI dataset documentation.
# ISCED-F mappings are manually curated based on programme names.
# They are not official institutional assignments.

programmes = [
    (33, "Biofuel Production Technologies", "071"),
    (171, "Animation and Multimedia Design", "0211"),
    (8014, "Social Service (evening attendance)", "0923"),
    (9003, "Agronomy", "0811"),
    (9070, "Communication Design", "021"),
    (9085, "Veterinary Nursing", "0841"),
    (9119, "Informatics Engineering", "061"),
    (9130, "Equinculture", "0811"),
    (9147, "Management", "0413"),
    (9238, "Social Service", "0923"),
    (9254, "Tourism", "1015"),
    (9500, "Nursing", "0913"),
    (9556, "Oral Hygiene", "0911"),
    (9670, "Advertising and Marketing Management", "0414"),
    (9773, "Journalism and Communication", "0321"),
    (9853, "Basic Education", "011"),
    (9991, "Management (evening attendance)", "0413"),
]


# Relevant subset of the ISCED-F 2013 classification.
# Each tuple contains:
# code, English label, parent code.

fields = [
    # Broad fields
    ("01", "Education", None),
    ("02", "Arts and humanities", None),
    ("03", "Social sciences, journalism and information", None),
    ("04", "Business, administration and law", None),
    ("06", "Information and Communication Technologies", None),
    ("07", "Engineering, manufacturing and construction", None),
    ("08", "Agriculture, forestry, fisheries and veterinary", None),
    ("09", "Health and welfare", None),
    ("10", "Services", None),

    # Narrow fields
    ("011", "Education", "01"),
    ("021", "Arts", "02"),
    ("032", "Journalism and information", "03"),
    ("041", "Business and administration", "04"),
    ("061", "Information and Communication Technologies", "06"),
    ("071", "Engineering and engineering trades", "07"),
    ("081", "Agriculture", "08"),
    ("084", "Veterinary", "08"),
    ("091", "Health", "09"),
    ("092", "Welfare", "09"),
    ("101", "Personal services", "10"),

    # Detailed fields
    ("0211", "Audio-visual techniques and media production", "021"),
    ("0321", "Journalism and reporting", "032"),
    ("0413", "Management and administration", "041"),
    ("0414", "Marketing and advertising", "041"),
    ("0811", "Crop and livestock production", "081"),
    ("0841", "Veterinary", "084"),
    ("0911", "Dental studies", "091"),
    ("0913", "Nursing and midwifery", "091"),
    ("0923", "Social work and counselling", "092"),
    ("1015", "Travel, tourism and leisure", "101"),
]


# Create background knowledge tables

programmes_df = pd.DataFrame(
    programmes,
    columns=[
        "course_code",
        "programme_name",
        "isced_code",
    ],
)

programmes_df["mapping_method"] = "manual_title_based"

fields_df = pd.DataFrame(
    fields,
    columns=[
        "isced_code",
        "field_name",
        "parent_code",
    ],
)

fields_df["level"] = fields_df["isced_code"].str.len().map({
    2: "broad",
    3: "narrow",
    4: "detailed",
})


# Validate the background knowledge

df = pd.read_csv(DATA_PATH)

dataset_courses = set(df["Course"].unique())
mapped_courses = set(programmes_df["course_code"])
field_codes = set(fields_df["isced_code"])

assert dataset_courses == mapped_courses
assert programmes_df["course_code"].is_unique
assert fields_df["isced_code"].is_unique

assert set(programmes_df["isced_code"]).issubset(
    field_codes
)

assert set(
    fields_df["parent_code"].dropna()
).issubset(field_codes)

# Validate the hierarchy structure
for code, label, parent in fields:
    if parent is not None:
        assert code.startswith(parent)
        assert len(code) == len(parent) + 1
    else:
        assert len(code) == 2


# Save external background knowledge

programmes_df.to_csv(
    OUTPUT_DIR / "programme_isced_mapping.csv",
    index=False,
)

fields_df.to_csv(
    OUTPUT_DIR / "isced_fields.csv",
    index=False,
)


# Display summary

print("=" * 65)
print("EXTERNAL BACKGROUND KNOWLEDGE")
print("=" * 65)

print(f"Programmes mapped: {len(programmes_df)}")
print(f"ISCED-F concepts: {len(fields_df)}")
print(f"Students covered: {len(df)}")

print("\nISCED-F concepts by level:")
print(fields_df["level"].value_counts())

print("\nProgramme mappings:")
print(programmes_df.to_string(index=False))

print("\nISCED-F hierarchy:")
print(fields_df.to_string(index=False))

print("\nMapping coverage: 100%")
print("\nBackground knowledge preparation completed successfully.")

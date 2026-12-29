
from pathlib import Path
import json

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from sklearn.impute import SimpleImputer


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"

ID_COLUMN = "student_id"
TARGET_COLUMN = "Target"

SCALED_MODELS = {
    "LogisticRegression",
    "SVM",
}

VALID_MODELS = {
    "Dummy",
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
}


# --------------------------------------------------
# 2. Load dataset metadata
# --------------------------------------------------

def load_metadata():

    with open(
        DATA_DIR / "semantic_feature_metadata.json",
        encoding="utf-8",
    ) as file:

        return json.load(file)


# --------------------------------------------------
# 3. Load experimental dataset
# --------------------------------------------------

def load_dataset(dataset_name):

    metadata = load_metadata()

    if dataset_name not in metadata["datasets"]:

        raise ValueError(
            f"Unknown dataset: {dataset_name}"
        )

    info = metadata["datasets"][dataset_name]

    categorical = info["categorical_features"]

    dtypes = {
        ID_COLUMN: str,
    }

    # Preserve categorical codes as strings,
    # including leading zeros in ISCED-F codes.

    dtypes.update({
        column: str
        for column in categorical
    })

    features = pd.read_csv(
        DATA_DIR / info["file"],
        dtype=dtypes,
    )

    target = pd.read_csv(
        DATA_DIR / "target.csv",
        dtype={ID_COLUMN: str},
    )

    assert features[ID_COLUMN].is_unique
    assert target[ID_COLUMN].is_unique

    assert features[ID_COLUMN].equals(
        target[ID_COLUMN]
    )

    student_ids = features[ID_COLUMN].copy()

    X = features.drop(
        columns=[ID_COLUMN]
    )

    y = target[TARGET_COLUMN].copy()

    assert TARGET_COLUMN not in X.columns
    assert ID_COLUMN not in X.columns

    assert len(X) == len(y) == 4424

    return X, y, student_ids


# --------------------------------------------------
# 4. Identify feature groups
# --------------------------------------------------

def get_feature_groups(dataset_name):

    metadata = load_metadata()

    info = metadata["datasets"][dataset_name]

    categorical = list(
        info["categorical_features"]
    )

    numerical = list(
        info["numerical_features"]
    )

    # Semantic class memberships are binary.
    # Approval ratio remains a continuous feature.

    binary = [
        column
        for column in numerical
        if column.startswith("kg_")
        and column != "kg_approval_ratio"
    ]

    continuous = [
        column
        for column in numerical
        if column not in binary
    ]

    assert not set(categorical) & set(continuous)
    assert not set(categorical) & set(binary)
    assert not set(continuous) & set(binary)

    return {
        "categorical": categorical,
        "numerical": continuous,
        "binary": binary,
    }


# --------------------------------------------------
# 5. Build preprocessing transformer
# --------------------------------------------------

def build_preprocessor(dataset_name, model_name):

    if model_name not in VALID_MODELS:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    groups = get_feature_groups(dataset_name)

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent",
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
            ),
        ),
    ])

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
            ),
        ),
    ]

    if model_name in SCALED_MODELS:

        numerical_steps.append((
            "scaler",
            StandardScaler(),
        ))

    numerical_pipeline = Pipeline(
        numerical_steps
    )

    transformers = []

    if groups["categorical"]:

        transformers.append((
            "categorical",
            categorical_pipeline,
            groups["categorical"],
        ))

    if groups["numerical"]:

        transformers.append((
            "numerical",
            numerical_pipeline,
            groups["numerical"],
        ))

    if groups["binary"]:

        transformers.append((
            "binary",
            "passthrough",
            groups["binary"],
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
        sparse_threshold=0.3,
    )

    return preprocessor


# --------------------------------------------------
# 6. Build complete machine learning pipeline
# --------------------------------------------------

def build_pipeline(
    dataset_name,
    model_name,
    estimator,
):

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                dataset_name,
                model_name,
            ),
        ),
        (
            "classifier",
            estimator,
        ),
    ])


from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_SEED = 42

MODEL_NAMES = [
    "Dummy",
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVM",
]


# --------------------------------------------------
# 2. Model factory
# --------------------------------------------------

def get_model(model_name):

    if model_name == "Dummy":

        estimator = DummyClassifier(
            strategy="most_frequent",
            random_state=RANDOM_SEED,
        )

        param_grid = {}

    elif model_name == "LogisticRegression":

        estimator = LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            random_state=RANDOM_SEED,
        )

        param_grid = {
            "classifier__C": [
                0.1, 1.0, 10.0,
            ],

            "classifier__class_weight": [
                None, "balanced",
            ],
        }

    elif model_name == "DecisionTree":

        estimator = DecisionTreeClassifier(
            criterion="gini",
            random_state=RANDOM_SEED,
        )

        param_grid = {
            "classifier__max_depth": [
                4, 8, None,
            ],

            "classifier__min_samples_leaf": [
                5, 15,
            ],

            "classifier__class_weight": [
                None, "balanced",
            ],
        }

    elif model_name == "RandomForest":

        estimator = RandomForestClassifier(
            n_estimators=150,
            criterion="gini",
            max_features="sqrt",
            random_state=RANDOM_SEED,
            n_jobs=1,
        )

        param_grid = {
            "classifier__max_depth": [
                8, None,
            ],

            "classifier__min_samples_leaf": [
                2, 8,
            ],

            "classifier__class_weight": [
                None, "balanced",
            ],
        }

    elif model_name == "SVM":

        estimator = SVC(
            kernel="rbf",
            cache_size=200,
            random_state=RANDOM_SEED,
        )

        param_grid = {
            "classifier__C": [
                0.1, 1.0, 10.0,
            ],

            "classifier__gamma": [
                "scale", 0.01,
            ],

            "classifier__class_weight": [
                None, "balanced",
            ],
        }

    else:

        raise ValueError(
            f"Unknown model: {model_name}"
        )

    return estimator, param_grid

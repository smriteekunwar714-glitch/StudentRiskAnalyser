"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Modelling (CRISP-DM phase: Modelling).

Supervised binary classification: at_risk (1) vs pass (0).
Every model is a scikit-learn Pipeline = preprocessing + classifier, so the
same steps run in training, testing and prediction, and imputation/scaling
statistics are learned from the training folds only.

Candidate models (all covered in the lectures on classification):
  - Majority-class baseline (to show the models learn something)
  - Logistic Regression
  - Decision Tree
  - Random Forest
  - k-Nearest Neighbours
Hyper-parameters are tuned with stratified 5-fold cross-validation on the
training set. The best model is chosen by mean cross-validated F1 score for
the at-risk class, never by the test set.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config


def build_preprocessor(scenario: str) -> ColumnTransformer:
    """Numeric: median imputation + standard scaling. Categorical: mode imputation + one-hot."""
    spec = config.SCENARIOS[scenario]
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, spec["numeric"]),
        ("cat", categorical, spec["categorical"]),
    ])


def candidate_models() -> dict[str, tuple[object, dict]]:
    """Name -> (unfitted classifier, hyper-parameter grid)."""
    rs = config.RANDOM_STATE
    return {
        "Baseline (majority)": (DummyClassifier(strategy="most_frequent"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=rs),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=rs),
            {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 5, 10]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   random_state=rs, n_jobs=-1),
            {"clf__max_depth": [None, 8], "clf__min_samples_leaf": [1, 3, 5]},
        ),
        "k-Nearest Neighbours": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [5, 11, 21], "clf__weights": ["uniform", "distance"]},
        ),
    }


def split(df: pd.DataFrame, scenario: str):
    """Stratified train/test split. Returns X_train, X_test, y_train, y_test.

    X keeps the audit columns (e.g. sex) so the fairness audit can use them;
    the preprocessor only selects the scenario's feature columns.
    """
    cols = list(dict.fromkeys(config.features_for(scenario) + config.AUDIT_GROUPS))
    X = df[cols]
    y = df[config.TARGET].astype(int)
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                            random_state=config.RANDOM_STATE)


@dataclass
class TrainedModel:
    name: str
    pipeline: Pipeline
    best_params: dict
    cv_f1: float
    cv_f1_std: float
    fit_seconds: float


def train_all(X_train: pd.DataFrame, y_train: pd.Series, scenario: str) -> list[TrainedModel]:
    """Tune and fit every candidate model on the training data."""
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    trained = []
    for name, (clf, grid) in candidate_models().items():
        pipe = Pipeline([("prep", build_preprocessor(scenario)), ("clf", clf)])
        search = GridSearchCV(pipe, grid or {}, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        start = time.perf_counter()
        search.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        best = search.best_index_
        trained.append(TrainedModel(
            name=name,
            pipeline=search.best_estimator_,
            best_params={k.replace("clf__", ""): v for k, v in search.best_params_.items()},
            cv_f1=float(search.cv_results_["mean_test_score"][best]),
            cv_f1_std=float(search.cv_results_["std_test_score"][best]),
            fit_seconds=seconds,
        ))
    return trained


def select_best(trained: list[TrainedModel]) -> TrainedModel:
    """Best = highest mean cross-validated F1 (the test set is not used for selection)."""
    return max(trained, key=lambda m: m.cv_f1)

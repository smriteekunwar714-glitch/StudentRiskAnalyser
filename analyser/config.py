"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Student Risk Analyser - configuration.

All paths, constants and the data dictionary live here so that every other
module uses the same definitions (single source of truth).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT / "data" / "raw"
RAW_FILE = DATA_RAW_DIR / "student-por.csv"          # UCI Student Performance (Portuguese class)
DB_FILE = ROOT / "data" / "processed" / "students.db"  # cleaned data (SQLite)
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------------------------------------------------------------- experiment settings
RANDOM_STATE = 42          # fixed seed so every run is reproducible
TEST_SIZE = 0.20           # 80 % train / 20 % hold-out test
CV_FOLDS = 5               # stratified k-fold cross-validation on the training set
PASS_MARK = 10             # Portuguese grading scale 0-20; below 10 is a fail
TARGET = "at_risk"         # 1 = final grade G3 < PASS_MARK, 0 = pass
POSITIVE_LABEL = "At risk"
NEGATIVE_LABEL = "Pass"

# ---------------------------------------------------------------- data dictionary
# Numeric columns and their valid ranges (from student.txt, the UCI description file).
NUMERIC_RANGES = {
    "age": (15, 22),
    "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4), "failures": (0, 4),
    "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
    "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}

# Categorical columns and their allowed values.
YES_NO = ("yes", "no")
CATEGORICAL_VALUES = {
    "school": ("GP", "MS"),
    "sex": ("F", "M"),
    "address": ("U", "R"),
    "famsize": ("LE3", "GT3"),
    "Pstatus": ("T", "A"),
    "Mjob": ("teacher", "health", "services", "at_home", "other"),
    "Fjob": ("teacher", "health", "services", "at_home", "other"),
    "reason": ("home", "reputation", "course", "other"),
    "guardian": ("mother", "father", "other"),
    "schoolsup": YES_NO, "famsup": YES_NO, "paid": YES_NO, "activities": YES_NO,
    "nursery": YES_NO, "higher": YES_NO, "internet": YES_NO, "romantic": YES_NO,
}

ALL_COLUMNS = list(CATEGORICAL_VALUES) + list(NUMERIC_RANGES)

# Protected attribute: NOT used as a model input ("fairness through unawareness"),
# but kept in the data so the fairness audit can compare results between groups.
SENSITIVE = ["sex"]
AUDIT_GROUPS = ["sex", "address", "school"]

_BASE_NUMERIC = [c for c in NUMERIC_RANGES if c not in ("G1", "G2", "G3")]
_BASE_CATEGORICAL = [c for c in CATEGORICAL_VALUES if c not in SENSITIVE]

# Two prediction scenarios:
#   early - start of the school year, no grades known yet
#   term1 - after the first term, first-period grade G1 is known
SCENARIOS = {
    "early": {"numeric": _BASE_NUMERIC, "categorical": _BASE_CATEGORICAL,
              "title": "Start of year (no grades)"},
    "term1": {"numeric": _BASE_NUMERIC + ["G1"], "categorical": _BASE_CATEGORICAL,
              "title": "After term 1 (G1 known)"},
}

# Risk bands shown to the user
RISK_BANDS = [(0.30, "Low"), (0.60, "Medium"), (1.01, "High")]


def features_for(scenario: str) -> list[str]:
    """Return the ordered list of input columns for a scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Use one of {list(SCENARIOS)}")
    s = SCENARIOS[scenario]
    return s["numeric"] + s["categorical"]


def risk_band(probability: float) -> str:
    """Map a probability of being at risk to Low / Medium / High."""
    for limit, name in RISK_BANDS:
        if probability < limit:
            return name
    return RISK_BANDS[-1][1]

"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Deployment (CRISP-DM phase: Deployment): load a saved model and predict new students.

Input is validated with the same data dictionary used for cleaning, so a typo
or an impossible value gives a clear error message instead of a wrong prediction.
Fields that are left out are filled in by the model's imputer (training median
or most frequent value).
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config


def model_path(scenario: str, models_dir: Path = config.MODELS_DIR) -> Path:
    return models_dir / f"model_{scenario}.joblib"


def meta_path(scenario: str, models_dir: Path = config.MODELS_DIR) -> Path:
    return models_dir / f"model_{scenario}.json"


def save_model(pipeline, meta: dict, scenario: str, models_dir: Path = config.MODELS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path(scenario, models_dir))
    meta_path(scenario, models_dir).write_text(json.dumps(meta, indent=2, default=str))


class RiskPredictor:
    """Wraps a trained pipeline for one scenario ('early' or 'term1')."""

    def __init__(self, scenario: str = "term1", models_dir: Path = config.MODELS_DIR):
        self.scenario = scenario
        self.features = config.features_for(scenario)
        path = model_path(scenario, models_dir)
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run 'python main.py pipeline' first.")
        self.pipeline = joblib.load(path)
        mp = meta_path(scenario, models_dir)
        self.meta = json.loads(mp.read_text()) if mp.exists() else {}

    # ---------------------------------------------------------------- validation
    def validate(self, record: dict) -> dict:
        """Check field names and values. Returns a clean copy; raises ValueError if invalid."""
        unknown = [k for k in record if k not in self.features and k not in config.ALL_COLUMNS]
        if unknown:
            raise ValueError(f"Unknown field(s): {unknown}")
        clean = {}
        for col in self.features:
            value = record.get(col)
            if value is None or (isinstance(value, str) and value.strip() == ""):
                clean[col] = np.nan                       # left blank -> imputed
            elif col in config.NUMERIC_RANGES:
                try:
                    num = float(value)
                except (TypeError, ValueError):
                    raise ValueError(f"{col} must be a number, got '{value}'") from None
                low, high = config.NUMERIC_RANGES[col]
                if not low <= num <= high:
                    raise ValueError(f"{col} must be between {low} and {high}, got {value}")
                clean[col] = num
            else:
                text = str(value).strip()
                allowed = config.CATEGORICAL_VALUES[col]
                if text not in allowed:
                    raise ValueError(f"{col} must be one of {allowed}, got '{value}'")
                clean[col] = text
        return clean

    # ---------------------------------------------------------------- prediction
    def predict_one(self, record: dict) -> dict:
        """Predict one student. Returns probability, label and risk band."""
        row = pd.DataFrame([self.validate(record)], columns=self.features)
        prob = float(self.pipeline.predict_proba(row)[0, 1])
        label = int(self.pipeline.predict(row)[0])
        return {
            "probability_at_risk": round(prob, 3),
            "prediction": config.POSITIVE_LABEL if label == 1 else config.NEGATIVE_LABEL,
            "risk_band": config.risk_band(prob),
            "imputed_fields": [c for c in self.features if pd.isna(row.at[0, c])],
        }

    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict a table of students. Invalid rows get an 'error' message instead of a result."""
        results = []
        for _, rec in df.iterrows():
            data = {k: (None if pd.isna(v) else v) for k, v in rec.items() if k in self.features}
            try:
                r = self.predict_one(data)
                r["imputed_fields"] = ", ".join(r["imputed_fields"])
                r["error"] = ""
            except ValueError as exc:
                r = {"probability_at_risk": np.nan, "prediction": "", "risk_band": "",
                     "imputed_fields": "", "error": str(exc)}
            results.append(r)
        return pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)

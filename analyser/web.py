"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Web interface (Flask). Runs locally in the browser at http://127.0.0.1:5000

Pages
  /          Dashboard  - data set summary and the deployed models
  /predict   Predict    - form for one student -> probability, risk band
  /batch     Batch      - upload a CSV of students -> table + download
  /results   Results    - test-set metrics and evaluation charts
  /data      Data       - exploratory charts and summary statistics

The web layer only handles HTTP and HTML. All validation and prediction is done
by analyser.predictor.RiskPredictor, the same code used by the CLI and desktop GUI.
"""
from __future__ import annotations

import io
import json
import secrets
import uuid
from pathlib import Path

import pandas as pd
from flask import (Flask, abort, render_template, request, send_file,
                   send_from_directory)

from . import config
from .predictor import RiskPredictor

# Human-readable labels for every input field (from the UCI data description).
LABELS = {
    "G1": "First-term grade G1 (0-20)",
    "failures": "Past class failures (0-4)",
    "absences": "Number of absences (0-93)",
    "studytime": "Weekly study time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)",
    "higher": "Wants to take higher education",
    "school": "School (GP = Gabriel Pereira, MS = Mousinho da Silveira)",
    "schoolsup": "Extra educational support from school",
    "age": "Age (15-22)",
    "address": "Home address (U = urban, R = rural)",
    "famsize": "Family size (LE3 = 3 or fewer, GT3 = more than 3)",
    "Pstatus": "Parents (T = living together, A = apart)",
    "Medu": "Mother's education (0 none - 4 higher)",
    "Fedu": "Father's education (0 none - 4 higher)",
    "Mjob": "Mother's job",
    "Fjob": "Father's job",
    "reason": "Reason for choosing this school",
    "guardian": "Guardian",
    "traveltime": "Travel time to school (1: <15 min - 4: >1 hour)",
    "famsup": "Educational support from family",
    "paid": "Extra paid classes",
    "activities": "Extra-curricular activities",
    "nursery": "Attended nursery school",
    "internet": "Internet access at home",
    "romantic": "In a romantic relationship",
    "famrel": "Quality of family relationships (1-5)",
    "freetime": "Free time after school (1-5)",
    "goout": "Going out with friends (1-5)",
    "Dalc": "Weekday alcohol consumption (1-5)",
    "Walc": "Weekend alcohol consumption (1-5)",
    "health": "Current health status (1-5)",
}
# Shown first on the form; the rest are under "More details".
KEY_FIELDS = ["G1", "failures", "absences", "studytime", "higher", "school", "schoolsup", "age"]

RESULT_CHARTS = [
    ("confusion_matrix_term1.png", "Confusion matrix - after term 1"),
    ("confusion_matrix_early.png", "Confusion matrix - start of year"),
    ("model_comparison.png", "Model comparison"),
    ("roc_term1.png", "ROC curves - after term 1"),
    ("roc_early.png", "ROC curves - start of year"),
    ("feature_importance_term1.png", "Feature importance - after term 1"),
    ("feature_importance_early.png", "Feature importance - start of year"),
    ("swot.png", "SWOT analysis"),
]
DATA_CHARTS = [
    ("eda_grade_distribution.png", "Final grade distribution"),
    ("eda_risk_by_failures.png", "At-risk rate by past failures"),
    ("eda_risk_by_higher.png", "At-risk rate by wish for higher education"),
    ("eda_risk_by_studytime.png", "At-risk rate by study time"),
    ("eda_risk_by_school.png", "At-risk rate by school"),
    ("eda_g1_vs_g3.png", "First-term vs final grade"),
    ("eda_absences.png", "Absences by outcome"),
    ("eda_correlation.png", "Correlation matrix"),
]
MAX_UPLOAD_MB = 2


def field_spec(name: str) -> dict:
    """Describe one form field for the template (number box or drop-down)."""
    spec = {"name": name, "label": LABELS.get(name, name)}
    if name in config.NUMERIC_RANGES:
        low, high = config.NUMERIC_RANGES[name]
        if high - low <= 5:                         # small ordinal scale -> drop-down
            spec.update(kind="select", options=[str(v) for v in range(low, high + 1)])
        else:
            spec.update(kind="number", min=low, max=high)
    else:
        spec.update(kind="select", options=list(config.CATEGORICAL_VALUES[name]))
    return spec


def create_app(models_dir: Path = config.MODELS_DIR, results_dir: Path = config.RESULTS_DIR) -> Flask:
    """Application factory (lets the tests use their own folders)."""
    app = Flask(__name__)
    app.config["SECRET_KEY"] = secrets.token_hex(16)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
    figures_dir = results_dir / "figures"
    predictors: dict[str, RiskPredictor] = {}
    batch_cache: dict[str, bytes] = {}            # last few batch results, for download

    def get_predictor(scenario: str) -> RiskPredictor:
        if scenario not in config.SCENARIOS:
            abort(400, f"Unknown scenario '{scenario}'")
        if scenario not in predictors:
            predictors[scenario] = RiskPredictor(scenario, models_dir)
        return predictors[scenario]

    def model_info() -> list[dict]:
        info = []
        for sc, spec in config.SCENARIOS.items():
            path = models_dir / f"model_{sc}.json"
            if path.exists():
                info.append(json.loads(path.read_text()) | {"scenario": sc})
        return info

    @app.context_processor
    def nav():
        return {"nav": [("/", "Dashboard"), ("/predict", "Predict"), ("/batch", "Batch"),
                        ("/results", "Results"), ("/data", "Data")],
                "scenarios": config.SCENARIOS}

    # ------------------------------------------------------------------ pages
    @app.get("/")
    def home():
        summary = {}
        report = results_dir / "cleaning_report.json"
        if report.exists():
            summary = json.loads(report.read_text())
        return render_template("home.html", summary=summary, models=model_info())

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        scenario = request.values.get("scenario", "term1")
        values = {k: v for k, v in request.form.items() if k != "scenario"}
        result, error = None, None
        if request.method == "POST":
            record = {k: v for k, v in values.items() if k in config.features_for(scenario)}
            try:
                predictor = get_predictor(scenario)
                result = predictor.predict_one(record)
                result["n_features"] = len(predictor.features)
                result["model"] = predictor.meta
            except (ValueError, FileNotFoundError) as exc:
                error = str(exc)
        features = config.features_for(scenario)
        key = [field_spec(f) for f in KEY_FIELDS if f in features]
        more = [field_spec(f) for f in features if f not in KEY_FIELDS]
        return render_template("predict.html", scenario=scenario, key_fields=key, more_fields=more,
                               values=values, result=result, error=error)

    @app.route("/batch", methods=["GET", "POST"])
    def batch():
        scenario = request.values.get("scenario", "term1")
        if request.method == "GET":
            return render_template("batch.html", scenario=scenario)
        upload = request.files.get("file")
        if not upload or not upload.filename:
            return render_template("batch.html", scenario=scenario, error="Choose a CSV file to upload."), 400
        if not upload.filename.lower().endswith(".csv"):
            return render_template("batch.html", scenario=scenario, error="Only .csv files are accepted."), 400
        try:
            text = upload.read().decode("utf-8-sig")
            first_line = text.splitlines()[0] if text.strip() else ""
            df = pd.read_csv(io.StringIO(text), sep=";" if ";" in first_line else ",")
            if df.empty:
                raise ValueError("The file has no rows.")
            out = get_predictor(scenario).predict_batch(df)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            return render_template("batch.html", scenario=scenario, error=f"Cannot read file: {exc}"), 400
        token = uuid.uuid4().hex
        batch_cache[token] = out.to_csv(index=False).encode()
        while len(batch_cache) > 20:                      # keep memory bounded
            batch_cache.pop(next(iter(batch_cache)))
        ok = out[out["error"] == ""]
        cols = [c for c in ["school", "age", "failures", "absences", "G1"] if c in out.columns]
        table = out[cols + ["probability_at_risk", "prediction", "risk_band", "error"]]
        return render_template("batch.html", scenario=scenario, token=token, filename=upload.filename,
                               n=len(out), n_ok=len(ok), n_risk=int((ok["prediction"] == "At risk").sum()),
                               rows=table.fillna("").to_dict("records"), columns=list(table.columns))

    @app.get("/batch/download/<token>")
    def batch_download(token):
        data = batch_cache.get(token)
        if data is None:
            abort(404)
        return send_file(io.BytesIO(data), mimetype="text/csv", as_attachment=True,
                         download_name="predictions.csv")

    @app.get("/results")
    def results():
        path = results_dir / "metrics.csv"
        metrics = pd.read_csv(path) if path.exists() else pd.DataFrame()
        cols = ["scenario", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "TP", "FP", "TN", "FN"]
        rows = metrics[cols].round(3).to_dict("records") if not metrics.empty else []
        fairness = {}
        for sc in config.SCENARIOS:
            f = results_dir / f"fairness_{sc}.csv"
            if f.exists():
                fairness[sc] = pd.read_csv(f).round(3).to_dict("records")
        selected = {m["scenario"]: m["model"] for m in model_info()}
        return render_template("results.html", rows=rows, columns=cols, selected=selected,
                               fairness=fairness, charts=RESULT_CHARTS)

    @app.get("/data")
    def data():
        path = results_dir / "data_summary.csv"
        summary = pd.read_csv(path).rename(columns={"Unnamed: 0": "variable"}) if path.exists() else pd.DataFrame()
        return render_template("data.html", charts=DATA_CHARTS,
                               columns=list(summary.columns), rows=summary.to_dict("records"))

    @app.get("/figures/<name>")
    def figure(name):
        allowed = {n for n, _ in RESULT_CHARTS + DATA_CHARTS}
        if name not in allowed:                           # only known charts, no path tricks
            abort(404)
        return send_from_directory(figures_dir, name)

    @app.errorhandler(413)
    def too_large(_e):
        return render_template("batch.html", scenario="term1",
                               error=f"File is larger than {MAX_UPLOAD_MB} MB."), 413

    return app


def main(host: str = "127.0.0.1", port: int = 5000) -> None:
    print(f"Student Risk Analyser web app: http://{host}:{port}  (Ctrl+C to stop)")
    create_app().run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()

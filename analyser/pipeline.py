"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
End-to-end pipeline following the CRISP-DM data science lifecycle:

  1. Business understanding  - goal: flag students at risk of failing early
  2. Data understanding      - load raw data, EDA charts
  3. Data preparation        - clean, validate, store in SQLite
  4. Modelling               - train and tune 5 classifiers per scenario
  5. Evaluation              - test-set metrics, confusion matrix, ROC, fairness
  6. Deployment              - save the best model for the CLI / GUI predictor
"""
from __future__ import annotations

import json
import platform

import pandas as pd
import sklearn

from . import cleaning, config, eda, evaluation, models, storage
from .predictor import save_model


def run(verbose: bool = True) -> pd.DataFrame:
    log = print if verbose else (lambda *a, **k: None)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 2-3. data understanding + preparation
    log("[1/5] Loading and cleaning raw data ...")
    raw = cleaning.load_raw()
    df, report = cleaning.clean(raw)
    storage.save_students(df)
    df = storage.load_students()              # the rest of the pipeline reads from the database
    (config.RESULTS_DIR / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    eda.summary_table(df).to_csv(config.RESULTS_DIR / "data_summary.csv")
    log(f"      {report['rows_out']} students, {report['at_risk_rate']:.1%} at risk. Report: {report}")

    log("[2/5] Drawing exploratory charts ...")
    eda.run_all(df)

    all_metrics = []
    for scenario in config.SCENARIOS:
        title = config.SCENARIOS[scenario]["title"]
        log(f"[3/5] Training models - scenario '{scenario}' ({title}) ...")
        X_train, X_test, y_train, y_test = models.split(df, scenario)
        trained = models.train_all(X_train, y_train, scenario)

        log(f"[4/5] Evaluating on the hold-out test set ({len(X_test)} students) ...")
        rows = [evaluation.evaluate_model(m, X_test, y_test) | {"scenario": scenario} for m in trained]
        metrics = pd.DataFrame(rows)
        all_metrics.append(metrics)

        best = models.select_best(trained)
        y_pred = best.pipeline.predict(X_test)
        evaluation.plot_confusion_matrix(
            y_test, y_pred, f"{best.name} - {title}",
            config.FIGURES_DIR / f"confusion_matrix_{scenario}.png")
        evaluation.plot_roc(trained, X_test, y_test, f"ROC curves - {title}",
                            config.FIGURES_DIR / f"roc_{scenario}.png")
        evaluation.feature_importance(best.pipeline, X_test, y_test, scenario,
                                      config.FIGURES_DIR / f"feature_importance_{scenario}.png"
                                      ).to_csv(config.RESULTS_DIR / f"feature_importance_{scenario}.csv", index=False)
        evaluation.fairness_audit(best.pipeline, X_test, y_test).round(3).to_csv(
            config.RESULTS_DIR / f"fairness_{scenario}.csv", index=False)

        # keep the train/test split for the report appendix
        pd.concat([X_train, y_train], axis=1).to_csv(config.RESULTS_DIR / f"train_{scenario}.csv")
        test_out = pd.concat([X_test, y_test], axis=1)
        test_out["predicted"] = y_pred
        test_out["probability_at_risk"] = best.pipeline.predict_proba(X_test)[:, 1].round(3)
        test_out.to_csv(config.RESULTS_DIR / f"test_predictions_{scenario}.csv")

        best_row = metrics[metrics.model == best.name].iloc[0]
        log("[5/5] Saving model ...")
        save_model(best.pipeline, {
            "scenario": scenario, "title": title, "model": best.name,
            "best_params": best.best_params, "features": config.features_for(scenario),
            "test_accuracy": best_row.accuracy, "test_precision": best_row.precision,
            "test_recall": best_row.recall, "test_f1": best_row.f1,
            "train_size": len(X_train), "test_size": len(X_test),
            "python": platform.python_version(), "sklearn": sklearn.__version__,
        }, scenario)
        log(f"      Best model: {best.name} {best.best_params} | "
            f"accuracy {best_row.accuracy:.3f}, precision {best_row.precision:.3f}, "
            f"recall {best_row.recall:.3f}, F1 {best_row.f1:.3f}")

    metrics = pd.concat(all_metrics, ignore_index=True)
    order = ["scenario", "model", "accuracy", "precision", "recall", "f1", "roc_auc",
             "precision_macro", "TP", "FP", "TN", "FN", "cv_f1", "cv_f1_std",
             "fit_seconds", "predict_ms_per_student", "best_params"]
    metrics = metrics[order]
    metrics.round(4).to_csv(config.RESULTS_DIR / "metrics.csv", index=False)
    storage.log_run(metrics.round(4))
    evaluation.plot_model_comparison(metrics, config.FIGURES_DIR / "model_comparison.png")
    log(f"Done. Results in {config.RESULTS_DIR}")
    return metrics

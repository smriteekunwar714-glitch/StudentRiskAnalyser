# Student Risk Analyser

COMP09118_CW_CAMPUSxx_LastName_BannerID — Fundamentals of Data Science coursework

A Python data-analysis application that predicts which secondary-school students are **at risk of failing** (final grade G3 below 10 out of 20), so a tutor can offer support early. It follows the **CRISP-DM** lifecycle and compares five **classification** models.

## Requirements

- Python 3.11 or later (tested with 3.13)
- `pip install -r requirements.txt` (pandas, numpy, scikit-learn, matplotlib, joblib, Flask)
- tkinter (included with the standard Windows / macOS Python installer)

## How to run

```powershell
pip install -r requirements.txt
python main.py pipeline        # clean -> store -> charts -> train -> evaluate -> save models (about 1 minute)
python main.py web             # web interface -> open http://127.0.0.1:5000
python main.py gui             # desktop interface
python main.py predict --csv data/sample/new_students.csv               # batch prediction (after term 1)
python main.py predict --scenario early --csv data/sample/new_students.csv
python main.py swot            # draw the SWOT figure
python -m unittest -v          # run the 39 tests
python docs/diagrams.py        # data flow + lifecycle diagrams
python docs/build_report.py    # build the report draft (docs/Report.docx)
```

## Data

| | |
|---|---|
| Source | UCI Machine Learning Repository, *Student Performance* (Cortez, 2008), doi:10.24432/C5TG7T |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) |
| File used | `data/raw/student-por.csv`: Portuguese language class, 649 students, 33 columns |
| Personal data | Anonymised. No names or IDs, only demographic, social and school attributes |
| Target | `at_risk` = 1 if G3 < 10, otherwise 0. 100 of 649 students (15.4 %) are at risk |

`student-mat.csv` (maths class) is used only for the sample input in `data/sample/new_students.csv`.

## Two scenarios

| Scenario | When | Inputs |
|---|---|---|
| `early` | Start of the school year | 29 attributes, no grades |
| `term1` | After the first term | the same plus first-period grade G1 |

`sex` is **never** a model input. It is kept only for the fairness audit.

## Project structure

```
main.py                 command-line entry point
analyser/
  config.py             paths, data dictionary, valid ranges, scenarios
  cleaning.py           load raw CSV, validate, clean, create target
  storage.py            SQLite storage of clean data and run history
  eda.py                exploratory charts
  models.py             preprocessing + 5 classifiers, grid search with 5-fold CV
  evaluation.py         metrics, confusion matrix, ROC, feature importance, fairness audit
  pipeline.py           CRISP-DM pipeline (runs all the above)
  predictor.py          load saved model, validate input, predict
  web.py                Flask web interface (templates/, static/)
  gui.py                tkinter desktop interface
  swot.py               SWOT figure
tests/test_analyser.py  30 unit / integration / ML tests
tests/test_web.py       9 web system tests (Flask test client)
data/raw                original UCI files (+ student.txt data dictionary)
data/processed          students.db (created by the pipeline)
data/sample             example input for batch prediction
models/                 saved best model per scenario (.joblib) + metadata (.json)
results/                metrics.csv, fairness, feature importance, train/test data, figures/
docs/                   diagrams, report builder
```

## Results (hold-out test set, 130 students, 20 at risk)

| Scenario | Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| early | Baseline (majority) | 0.846 | 0.000 | 0.00 | 0.000 | 0.500 |
| early | Logistic Regression | 0.792 | 0.379 | 0.55 | 0.449 | 0.783 |
| early | **Random Forest** (selected) | 0.823 | 0.421 | 0.40 | 0.410 | 0.816 |
| term1 | Logistic Regression | 0.854 | 0.515 | 0.85 | 0.642 | 0.886 |
| term1 | **Decision Tree** (selected) | 0.800 | 0.425 | 0.85 | 0.567 | 0.874 |
| term1 | Random Forest | 0.877 | 0.577 | 0.75 | 0.652 | 0.895 |

The selected model has the best **cross-validated** F1 on the training data. The test set is not used to choose. Full table: `results/metrics.csv`.

## Test plan

| ID | Type | What is tested | Expected |
|---|---|---|---|
| TC01 | Unit | Raw file loads | 649 rows × 33 columns |
| TC02 | Unit | Missing column | ValueError |
| TC03 | Unit | Duplicate rows | removed and counted |
| TC04 | Unit | Out-of-range / non-numeric value | set to missing and counted |
| TC05 | Unit | Invalid category | set to missing and counted |
| TC06 | Unit | Row without G3 | dropped |
| TC07 | Unit (boundary) | G3 = 9 / 10 / 0 | at_risk = 1 / 0 / 1 |
| TC08 | Integration | Clean full data | 649 rows, no missing, 15.4 % at risk |
| TC10 | Integration | SQLite save and load | identical data |
| TC11 | Unit | Missing database | FileNotFoundError |
| TC20 | Unit | Metrics vs hand calculation | accuracy 0.75, precision 0.667, recall 0.667 |
| TC21 | Unit | No positive predictions | precision 0, no crash |
| TC30 | ML | Stratified 80/20 split | 130 test rows, same at-risk rate |
| TC31 | ML | Train/test overlap | none |
| TC32 | Fairness | `sex` not an input | absent from both scenarios |
| TC33 | ML | Best model vs baseline | F1 > 0.5, recall > 0.5 |
| TC34 | ML | Model selection | chosen by CV F1 only |
| TC35 | ML | Reproducibility | same probabilities on retraining |
| TC36 | Robustness | Missing / unknown values | valid probabilities |
| TC37 | ML (metamorphic) | Lower G1 | risk does not decrease |
| TC40 | System | Valid record | probability in [0, 1] and band |
| TC41 | System | Weak vs strong student | At risk vs Pass |
| TC42–45 | Validation | Out of range, wrong type, bad category, unknown field | ValueError with message |
| TC46 | System | Blank fields | imputed and listed |
| TC47 | Robustness | Batch with bad row | other rows still predicted |
| TC48 | Unit | Missing model file | FileNotFoundError |
| TC49 | Unit | Unknown scenario | ValueError |
| TC60 | Web | All pages load | HTTP 200 |
| TC61–62 | Web | Predict weak / strong student | High risk / Low risk |
| TC63 | Web | Invalid form value | error message shown |
| TC64 | Web | Start-of-year form | no G1 field |
| TC65 | Web | Upload CSV with a bad row | table, error row, CSV download |
| TC66 | Web | Non-CSV or no file | HTTP 400 |
| TC67 | Web | Unknown / path-traversal figure name | HTTP 404 |
| TC68 | Web | Unknown download token | HTTP 404 |

## Before submitting

- Replace `CAMPUSxx_LastName_BannerID` in every file (search the project for `CAMPUSxx`).
- Zip as `COMP09118_CW_CAMPUS.._LastName_BannerID` with `DOC/` (report + declaration), `CODE/` (this folder) and `RESULTS/` (video mp4 + figures).

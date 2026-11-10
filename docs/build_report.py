"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Builds the report (docs/Report.docx) from the latest results.
Numbers in the tables are read from results/, so re-running the pipeline and then
this script keeps the report consistent with the code.

Run:  python docs/build_report.py      (needs: pip install python-docx)
"""
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = RES / "figures"
DFIG = ROOT / "docs" / "figures"
OUT = ROOT / "docs" / "Report.docx"
# ---- student details: fill these in once, then run this script again ----
STUDENT = {
    "name": "Smriti Kunwar",
    "banner_id": "B000000",            # TODO: your Banner ID
    "campus": "xx",                    # TODO: PA, LK, GA or NCL
    "last_name": "Kunwar",
}
FILE_NAME = f"COMP09118_CW_CAMPUS{STUDENT['campus']}_{STUDENT['last_name']}_{STUDENT['banner_id']}"

metrics = pd.read_csv(RES / "metrics.csv")
clean_report = json.loads((RES / "cleaning_report.json").read_text())
meta = {s: json.loads((ROOT / "models" / f"model_{s}.json").read_text()) for s in ("early", "term1")}
fair = {s: pd.read_csv(RES / f"fairness_{s}.csv") for s in ("early", "term1")}
imp = {s: pd.read_csv(RES / f"feature_importance_{s}.csv") for s in ("early", "term1")}


def m(scenario, model, col):
    return metrics[(metrics.scenario == scenario) & (metrics.model == model)][col].iloc[0]


best_e, best_t = meta["early"]["model"], meta["term1"]["model"]

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(11)
section = doc.sections[0]
section.header.paragraphs[0].text = FILE_NAME
for s in doc.sections:
    s.left_margin = s.right_margin = Cm(2.2)

fig_no = [0]
tab_no = [0]


def h(text, level=1):
    doc.add_heading(text, level=level)


def p(text, bold_start=None):
    para = doc.add_paragraph()
    if bold_start:
        para.add_run(bold_start).bold = True
    para.add_run(text)
    return para


def bullets(items):
    for it in items:
        doc.add_paragraph(it, style="List Bullet")


def figure(path, caption, width=15):
    fig_no[0] += 1
    doc.add_picture(str(path), width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph(f"Figure {fig_no[0]}: {caption}")
    c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.runs[0].italic = True


def table(df, caption, col_widths=None):
    tab_no[0] += 1
    c = doc.add_paragraph(f"Table {tab_no[0]}: {caption}")
    c.runs[0].italic = True
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for i, col in enumerate(df.columns):
        t.rows[0].cells[i].text = str(col)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = f"{v:.3f}" if isinstance(v, float) else str(v)
    for row in t.rows:
        for cell in row.cells:
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph()


# ======================================================================= cover page
def field(paragraph, instruction):
    """Insert a Word field (e.g. TOC, PAGE). Word fills it in when fields are updated."""
    run = paragraph.add_run()
    for tag, text in (("begin", None), (None, instruction), ("separate", None), (None, ""), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        elif text:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = text
        else:
            el = OxmlElement("w:t")
            el.text = "Right-click and choose 'Update Field' to show the contents." if "TOC" in instruction else "1"
        run._r.append(el)


def centred(text, size=12, bold=False, space_after=6, colour=None):
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_after = Pt(space_after)
    run = para.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    if colour:
        run.font.color.rgb = RGBColor.from_string(colour)
    return para


for _ in range(3):
    doc.add_paragraph()
centred("University of the West of Scotland", 18, True, 2)
centred("Faculty of Computing, Sciences and Engineering", 12, False, 36)
centred("Coursework Report", 14, True, 48)
centred("Student Risk Analyser", 26, True, 4, "1F4E79")
centred("Predicting students at risk of failing with machine learning", 14, False, 60, "404040")

details = [
    ("Student name", STUDENT["name"]),
    ("Banner ID", STUDENT["banner_id"]),
    ("Campus", STUDENT["campus"]),
    ("Module", "COMP09118 Fundamentals of Data Science"),
    ("Module co-ordinator", "Dr Joanna Olszewska"),
]
info = doc.add_table(rows=0, cols=2)
info.style = "Table Grid"
info.alignment = WD_TABLE_ALIGNMENT.CENTER
for label, value in details:
    cells = info.add_row().cells
    cells[0].text, cells[1].text = label, value
    cells[0].paragraphs[0].runs[0].bold = True
    cells[0].width, cells[1].width = Cm(5), Cm(10)
doc.add_page_break()

# ======================================================================= contents
doc.add_heading("Contents", 1)
toc_paragraph = doc.add_paragraph()
field(toc_paragraph, 'TOC \\o "1-2" \\h \\z \\u')
doc.add_page_break()

# page numbers in the footer
foot = section.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(foot, "PAGE")

# ask Word to refresh the contents and page numbers when the file is opened
upd = OxmlElement("w:updateFields")
upd.set(qn("w:val"), "true")
doc.settings.element.append(upd)

# ======================================================================= 1 overview
h("1. Overview")
p("Course failure is costly for students and schools: it delays progression, increases drop-out and "
  "uses resources for repeat teaching. Tutors usually notice that a student is struggling only after "
  "poor results have already been recorded. This project develops a data-analysis application, the "
  "Student Risk Analyser, that predicts whether a secondary-school student is at risk of failing a "
  "course (final grade below 10 out of 20) from demographic, social and school-related attributes. "
  "Two scenarios are studied: a prediction at the start of the year, when no grades are known, and a "
  "prediction after the first term, when the first-period grade is available. The application cleans "
  "and stores the data, visualises it, trains and compares five classification models, evaluates them "
  "with a confusion matrix, accuracy and precision, audits fairness between groups, and offers a desktop "
  "interface where a tutor can assess a student. The purpose is decision support for early, targeted "
  "help, not automatic judgement of students.")

# ======================================================================= 2 lifecycle
h("2. Data science lifecycle")
p("The project followed CRISP-DM, the Cross-Industry Standard Process for Data Mining (Chapman et al., "
  "2000; Wirth and Hipp, 2000). CRISP-DM was chosen because it is the most widely used process model "
  "for data-mining projects, it is iterative, and its six phases map directly onto the modules of the "
  "software, which gives clear evidence that each phase was carried out (Table 1, Figure 1).")
figure(DFIG / "crisp_dm.png", "CRISP-DM lifecycle as followed in this project", 11)
table(pd.DataFrame([
    ["1 Business understanding", "Goal, success criteria (catch most failing students, beat baseline), two scenarios",
     "README, config.py (PASS_MARK, SCENARIOS)"],
    ["2 Data understanding", "Data dictionary, summary statistics, 8 charts", "eda.py, results/data_summary.csv, figures/eda_*.png"],
    ["3 Data preparation", "Schema and range validation, duplicates, target, SQLite storage", "cleaning.py, storage.py, cleaning_report.json"],
    ["4 Modelling", "5 classifiers, grid search with stratified 5-fold CV", "models.py"],
    ["5 Evaluation", "Test metrics, confusion matrix, ROC, feature importance, fairness", "evaluation.py, results/metrics.csv"],
    ["6 Deployment", "Saved model, input validation, GUI and CLI", "predictor.py, gui.py, main.py, models/"],
], columns=["Phase", "Activities", "Evidence in the project"]), "Evidence of each CRISP-DM phase")
p("The cycle was iterative. Two scenarios were defined in business understanding, because a warning "
  "is most useful early but grades are the strongest evidence; the evaluation then confirmed how much "
  "precision is lost without grades. Testing found a defect in the storage module (database connections "
  "were not closed) and a chart legend that hid results; both were fixed and the pipeline was run again "
  "before the final results were recorded.")

# ======================================================================= 3 approach
h("3. Approach")
h("3.1 Data collection", 2)
p("The data set is the Student Performance data set by Cortez and Silva (2008), published in the UCI "
  "Machine Learning Repository (Cortez, 2008). It was collected in 2005-2006 from school reports and "
  "questionnaires at two Portuguese secondary schools, Gabriel Pereira (GP) and Mousinho da Silveira (MS). "
  "The Portuguese-language class file was used because it is the larger file (649 students); the "
  "mathematics file (395 students) was used only to produce sample input for the batch-prediction demo.")
bullets([
    "Lawful use: the data set is licensed under Creative Commons Attribution 4.0, which allows reuse "
    "for any purpose with attribution. It is cited in this report and in the README.",
    "Privacy: the data are anonymised. There are no names, student numbers or contact details, so no "
    "individual can be identified directly. No new personal data were collected, so no ethics approval "
    "or consent was needed for this project. Using real student records would make the data personal data "
    "under UK GDPR, which would require a lawful basis, a data protection impact assessment and transparency "
    "towards students (ICO, 2023).",
    f"Sample size and type: {clean_report['rows_out']} rows and 33 columns: 16 numeric (age, ordinal "
    "scales such as study time 1-4, counts such as absences, and grades G1, G2, G3 on a 0-20 scale) and "
    "17 categorical (binary yes/no attributes and nominal attributes such as parents' jobs).",
    f"Target: at_risk = 1 if the final grade G3 < 10. {clean_report['at_risk_rate']:.1%} of students "
    "are at risk, so the classes are imbalanced (about 1 in 6).",
    "Quality and bias: the data have no missing values or duplicates (Section 3.2). However, the sample "
    "comes from only two schools in one country and one school year, so it may not represent other "
    "populations. MS has a much higher fail rate than GP (Appendix C), and 15 students have G3 = 0, "
    "which probably means they did not sit the final exam rather than scoring zero.",
])

h("3.2 Data storage and processing", 2)
p("Raw files are kept unchanged in data/raw. The cleaning module validates the data against a data "
  "dictionary written from the UCI description (config.py): every expected column must exist, numbers "
  "must lie in their documented range, and categorical values must be in the allowed list. Invalid values "
  "are set to missing and counted, duplicate rows are removed, rows without a final grade are removed, and "
  "the target column is created. The cleaned data are stored in a SQLite database (data/processed/students.db), "
  "and the rest of the pipeline reads from the database. SQLite was chosen because it is part of the Python "
  "standard library, needs no server and keeps the data in one portable file; a 'runs' table also records the "
  "metrics of every training run as an audit trail.")
table(pd.DataFrame(list(clean_report.items()), columns=["Cleaning step", "Result"]),
      "Cleaning report for the Portuguese data set")
p("Missing values are not filled in during cleaning. Instead, imputation (median for numbers, most "
  "frequent value for categories), standard scaling and one-hot encoding are steps inside a scikit-learn "
  "Pipeline, so their statistics are learned from the training data only. This prevents information from "
  "the test set leaking into the model (Kaufman et al., 2012) and means the same transformations are "
  "applied automatically when a new student is predicted. The cleaning rules were tested by injecting "
  "faults (duplicates, out-of-range values, invalid categories, missing grades) in the unit tests.")

h("3.3 Implementation and design", 2)
p("The application is written in Python 3 and is structured as a package with one module per CRISP-DM "
  "activity (Figure 2). It uses the standard data science libraries: pandas for data handling "
  "(McKinney, 2010), NumPy for numerical arrays (Harris et al., 2020), scikit-learn for machine learning "
  "(Pedregosa et al., 2011), Matplotlib for charts (Hunter, 2007), joblib to save models and Flask for "
  "the web interface (Pallets, 2024). tkinter, sqlite3, unittest and argparse come from the Python standard "
  "library, so the software has few dependencies and runs on Windows, macOS and Linux.")
figure(DFIG / "data_flow_diagram.png", "Level-1 data flow diagram")
p("Three interfaces are provided, all using the same prediction and validation code. The main interface "
  "is a web application built with Flask and opened in the browser (python main.py web, Figure 3). It has "
  "five pages: Dashboard, with a summary of the data and the deployed models; Predict, where a tutor enters "
  "what is known about one student and receives a probability and a Low / Medium / High risk band; Batch, "
  "where a CSV file for a whole class is uploaded and the results are shown in a table and can be "
  "downloaded; Results, with the metrics table, confusion matrices, evaluation charts and fairness audit; "
  "and Data, with the exploratory charts and summary statistics. A web interface was chosen because staff "
  "can use it from any browser without installing anything on their own computer if it is hosted centrally. "
  "A tkinter desktop interface with the same Predict, Results and Data functions, and a command-line "
  "interface (main.py) that runs the whole pipeline with one command, are also included (Appendix C).")
p("Fields left blank are filled by the model's imputer and the interface tells the user how many were "
  "filled. Every input is validated, and invalid values produce a clear message instead of a prediction. "
  "Uploads are limited to .csv files of at most 2 MB, and only known chart files can be requested, which "
  "prevents path-traversal attacks. Every page states that the result is decision support only.")
figure(DFIG / "web_predict.png", "Web interface - Predict page with the result for one student", 15)

h("3.4 Machine learning approach", 2)
p("The problem is supervised binary classification: given a student's attributes x, predict y in "
  "{0 = pass, 1 = at risk}. Five models from the lectures were compared:")
bullets([
    "Majority-class baseline: always predicts 'pass'. Any useful model must beat it.",
    "Logistic regression: models P(y = 1 | x) = 1 / (1 + e^-(w·x + b)). It is fast and interpretable, "
    "and its coefficients show the direction of each effect. It assumes a linear relationship between the "
    "features and the log-odds. Regularisation strength C was tuned.",
    "Decision tree (CART): splits the data on the feature that most reduces Gini impurity. It handles "
    "non-linear effects and can be read as rules, but it overfits if it is too deep, so max_depth and "
    "min_samples_leaf were tuned.",
    "Random forest: an ensemble of 300 trees trained on bootstrap samples with random feature subsets, "
    "voting by averaged probability (Breiman, 2001). It reduces the variance of single trees.",
    "k-nearest neighbours: predicts from the k most similar students (Euclidean distance on scaled "
    "features). k and the weighting were tuned.",
])
p("Because only about 15 % of students fail, a model can reach 85 % accuracy by never predicting failure. "
  "Class weights ('balanced') were therefore used, so errors on the minority class cost more, and models "
  "were tuned and selected by the F1 score of the at-risk class rather than by accuracy. The protected "
  "attribute sex was excluded from the inputs and kept only for the fairness audit. Two input sets were "
  "used: 'early' (29 attributes, no grades) and 'term1' (the same plus the first-term grade G1). G2 was not "
  "used, because by the second term the outcome is almost known and early support is less useful.")

h("3.5 Training and testing process", 2)
p(f"The data were split once into a stratified training set (80 %, {meta['term1']['train_size']} students) "
  f"and a hold-out test set (20 %, {meta['term1']['test_size']} students, 20 at risk), with a fixed random "
  "seed (42) so that every run is reproducible. Hyper-parameters were tuned by grid search with stratified "
  "5-fold cross-validation on the training set only. The model with the highest mean cross-validated F1 was "
  "selected for deployment; the test set was used only once, for the final evaluation, so the reported "
  "results are an unbiased estimate. The train and test sets, with the predictions for every test student, "
  "are saved in results/ and summarised in Appendix B.")
p("The software itself was tested with 39 automated tests (Appendix A): unit tests for cleaning, storage and "
  "metrics (including a hand-calculated confusion matrix), ML tests (stratification, no train/test overlap, "
  "the best model beats the baseline, model selection does not use the test set, reproducibility, and a "
  "metamorphic test that a lower G1 never lowers the predicted risk), and system tests of the predictor "
  "(valid input, invalid input of each kind, missing fields, batch prediction with a bad row), and web "
  "system tests through HTTP (every page loads, predictions, error messages, CSV upload and download, "
  "rejected files and blocked file paths). All 39 tests pass.")

h("3.6 Data visualisation", 2)
p("Each chart was chosen to answer one question. A histogram shows the distribution of final grades "
  "and the pass mark (Figure 4). Bar charts of the at-risk rate by category show the effect of single "
  "attributes and print the group size, so small groups are not over-interpreted (Figure 5). A scatter plot "
  "shows the strong link between first-term and final grade (Figure 6). A box plot compares absences, and a "
  "correlation heat map gives an overview of the numeric variables (Appendix C). For evaluation, confusion "
  "matrices, ROC curves, a grouped bar chart of metrics and a permutation-importance chart are used. Colours "
  "are consistent: red for at risk and blue for pass.")
figure(FIG / "eda_grade_distribution.png", "Distribution of final grades with the pass mark", 11)
figure(FIG / "eda_risk_by_failures.png", "At-risk rate by number of past class failures", 11)
figure(FIG / "eda_g1_vs_g3.png", "First-term grade G1 against final grade G3", 11)
p("The charts show that past failures are the strongest background warning sign (the at-risk rate rises "
  "from 9 % with no past failures to around 50 % with one or more), that students who do not plan higher "
  "education fail far more often (48 % against 12 %), and that G1 is highly correlated with G3 (r = 0.83).")

# ======================================================================= 4 results
h("4. Results and discussion")
cols = ["scenario", "model", "accuracy", "precision", "recall", "f1", "roc_auc", "cv_f1"]
table(metrics[cols].round(3), "Test-set results for all models (positive class = at risk)")
figure(FIG / "model_comparison.png", "Accuracy, precision, recall and F1 of every model on the test set")
figure(FIG / "confusion_matrix_term1.png", f"Confusion matrix of the deployed model ({best_t}, after term 1)", 9)
figure(FIG / "confusion_matrix_early.png", f"Confusion matrix of the deployed model ({best_e}, start of year)", 9)
p(f"After term 1 the deployed {best_t} (max depth 3) found {int(m('term1', best_t, 'TP'))} of the 20 "
  f"failing students in the test set (recall {m('term1', best_t, 'recall'):.2f}) with accuracy "
  f"{m('term1', best_t, 'accuracy'):.3f} and precision {m('term1', best_t, 'precision'):.3f}: of the "
  f"{int(m('term1', best_t, 'TP') + m('term1', best_t, 'FP'))} students it flagged, "
  f"{int(m('term1', best_t, 'TP'))} really failed. Accuracy is below the 0.846 of the baseline, but the "
  "baseline finds no failing students at all, which shows why accuracy alone is misleading on imbalanced "
  "data. For an early-warning tool a false alarm (an extra conversation with a tutor) costs much less than "
  "a missed student, so high recall with moderate precision is an acceptable trade-off.")
p(f"On the test set the random forest was slightly better than the selected decision tree (F1 "
  f"{m('term1', 'Random Forest', 'f1'):.3f} against {m('term1', best_t, 'f1'):.3f}). Its cross-validated F1 "
  "was marginally lower, so the selection rule correctly kept the test set unused for choosing. With only "
  "20 at-risk test students, one student changes recall by 0.05, so differences of this size between the "
  "models are within the noise (the CV standard deviation is about 0.07). The decision tree has the advantage "
  "of being explainable as a few rules.")
p(f"At the start of the year, prediction is much harder. The best models reach ROC AUC of about 0.8, so "
  f"they rank students better than chance, but precision is only {m('early', best_e, 'precision'):.2f} "
  f"and recall {m('early', best_e, 'recall'):.2f}. k-NN found no failing students in this scenario: with "
  "29 mostly categorical one-hot features, distances are not informative and the majority class dominates "
  "the neighbourhood. Permutation importance (Figure 10) shows that G1 dominates after term 1, while school, "
  "the wish to go to higher education and past failures matter most at the start of the year.")
figure(FIG / "feature_importance_term1.png", "Permutation feature importance (after term 1)", 11)
figure(FIG / "roc_term1.png", "ROC curves of all models (after term 1)", 11)
p("Efficiency: the whole pipeline (cleaning, 8 charts, tuning 5 models with 5-fold CV in two scenarios, "
  "evaluation) runs in about one minute on a laptop. Fitting with grid search took between 0.1 s (baseline) "
  "and 5 s (random forest). Prediction costs under 0.1 ms per student for logistic regression and the tree "
  "and about 0.6 ms for the 300-tree forest, so the system can score a whole school instantly. Logistic "
  "regression and the shallow tree are also the cheapest to store and explain.")
h("4.1 Fairness audit", 2)
ft = fair["term1"][["attribute", "group", "n", "actual_at_risk_rate", "flagged_rate", "precision", "recall"]]
table(ft, "Fairness audit of the deployed model after term 1 (test set)")
p("Recall is similar for girls and boys (0.80 and 0.90), urban and rural students, and both schools, so "
  "the model does not miss failing students of one group more than another. Flagging rates differ between "
  "groups, but they follow the actual differences in fail rates (for example MS 28 % against GP 8 %). Groups "
  "in the test set are small (33 to 97 students), so these numbers are indicative only.")

# ======================================================================= 5 conclusions
h("5. Conclusions")
h("5.1 Reflection on the data science process", 2)
bullets([
    "Data collection: using an open, documented and licensed data set avoided legal and ethical problems, but "
    "limited the project to the attributes and the population that the original authors chose.",
    "Data representation: writing the data dictionary as code (valid ranges and categories) made validation, "
    "the GUI and the tests use one definition. Keeping imputation and encoding inside the pipeline prevented "
    "leakage and made deployment simple.",
    "Data visualisation: the EDA charts showed the class imbalance and the strength of G1 before any model was "
    "trained, which directly shaped the choice of metrics and the two scenarios.",
    "Evaluation: accuracy alone would have chosen the useless baseline. Precision, recall, the confusion "
    "matrix and cross-validation gave a much more honest picture.",
])
h("5.2 Reflection on the product and ML method", 2)
p("The product meets its main goal after term 1: it finds most failing students early enough for support. "
  "Its limitations are the small data set (wide uncertainty on the metrics), the age and local origin of "
  "the data, low precision before grades exist, and the fact that 15 students with G3 = 0 probably dropped "
  "out rather than failed. Alternatives include gradient-boosted trees, threshold tuning to set the "
  "precision-recall trade-off explicitly, regression of the grade itself instead of classification, "
  "clustering to find student profiles, oversampling such as SMOTE, and per-student explanations with SHAP.")
figure(FIG / "swot.png", "SWOT analysis of the Student Risk Analyser", 15)
h("5.3 Software quality", 2)
bullets([
    "Robustness: every input is validated, a bad row in a batch does not stop the others, and the pipeline "
    "handles missing or unknown values.",
    "Reliability: 39 automated tests pass, and a fixed seed makes results reproducible.",
    "Privacy and security: only anonymised open data are used, everything runs locally and no data leave the "
    "machine. Real deployment would need access control and encryption of the database.",
    "Fairness: sex is excluded from the inputs, and recall is audited across groups.",
    "Accountability and explainability: every run is logged in the database, model metadata are saved with "
    "each model, and the deployed tree is three levels deep and readable as rules.",
    "Sustainability: the models are small and train in seconds on a laptop, so energy use is negligible.",
])
h("5.4 Professional, social, ethical and legal aspects", 2)
p("Professionally, the project follows the BCS Code of Conduct by acting in the public interest, reporting "
  "limitations honestly and crediting the data source. Socially, an early-warning system can help students "
  "who need support, but a label of 'at risk' can also lower expectations or stigmatise students, so the "
  "output must go to a tutor and never be used automatically for decisions such as admission or streaming. "
  "Ethically, historical data can carry existing inequalities, which is why the protected attribute was "
  "excluded and the results were audited by group (Barocas, Hardt and Narayanan, 2023). Legally, the data "
  "set is used under CC BY 4.0. Using real student data would fall under UK GDPR and the Data Protection Act "
  "2018, including Article 22 on solely automated decisions, which supports keeping a human in the loop.")

# ======================================================================= references
h("References")
for ref in [
    "Barocas, S., Hardt, M. and Narayanan, A. (2023) Fairness and machine learning: limitations and opportunities. Cambridge, MA: MIT Press.",
    "Breiman, L. (2001) 'Random forests', Machine Learning, 45(1), pp. 5-32.",
    "Chapman, P. et al. (2000) CRISP-DM 1.0: step-by-step data mining guide. SPSS Inc.",
    "Cortez, P. (2008) Student Performance [Dataset]. UCI Machine Learning Repository. Available at: https://doi.org/10.24432/C5TG7T (Accessed: 10 November 2026).",
    "Cortez, P. and Silva, A. (2008) 'Using data mining to predict secondary school student performance', in Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008). Porto: EUROSIS, pp. 5-12.",
    "Harris, C.R. et al. (2020) 'Array programming with NumPy', Nature, 585, pp. 357-362.",
    "Hunter, J.D. (2007) 'Matplotlib: a 2D graphics environment', Computing in Science & Engineering, 9(3), pp. 90-95.",
    "ICO (2023) Guide to the UK General Data Protection Regulation (UK GDPR). Available at: https://ico.org.uk/for-organisations/uk-gdpr-guidance-and-resources/ (Accessed: 10 November 2026).",
    "Kaufman, S. et al. (2012) 'Leakage in data mining: formulation, detection, and avoidance', ACM Transactions on Knowledge Discovery from Data, 6(4), pp. 1-21.",
    "McKinney, W. (2010) 'Data structures for statistical computing in Python', in Proceedings of the 9th Python in Science Conference, pp. 56-61.",
    "Pallets (2024) Flask documentation (3.x). Available at: https://flask.palletsprojects.com/ (Accessed: 10 November 2026).",
    "Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', Journal of Machine Learning Research, 12, pp. 2825-2830.",
    "Wirth, R. and Hipp, J. (2000) 'CRISP-DM: towards a standard process model for data mining', in Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining, pp. 29-39.",
]:
    doc.add_paragraph(ref)

# ======================================================================= appendices
doc.add_page_break()
h("Appendix A: Test plan and test cases")
tests = [
    ("TC01", "Unit", "Load raw file", "student-por.csv", "649 x 33", "Pass"),
    ("TC02", "Unit", "Missing column", "data without 'absences'", "ValueError", "Pass"),
    ("TC03", "Unit", "Duplicates", "3 rows + 1 duplicate", "3 rows, 1 removed", "Pass"),
    ("TC04", "Unit", "Invalid numbers", "age 99, absences 'lots'", "missing, counted 2", "Pass"),
    ("TC05", "Unit", "Invalid category", "Mjob 'astronaut'", "missing, counted 1", "Pass"),
    ("TC06", "Unit", "No final grade", "G3 empty", "row dropped", "Pass"),
    ("TC07", "Boundary", "Target at pass mark", "G3 = 9, 10, 0", "1, 0, 1", "Pass"),
    ("TC08", "Integration", "Clean full data", "649 rows", "no missing, 15.4 % at risk", "Pass"),
    ("TC10", "Integration", "SQLite round trip", "10 clean rows", "identical", "Pass"),
    ("TC11", "Unit", "Missing database", "wrong path", "FileNotFoundError", "Pass"),
    ("TC20", "Unit", "Metrics", "TP2 FN1 FP1 TN4", "acc 0.75, prec 0.667", "Pass"),
    ("TC21", "Unit", "No positives predicted", "all 0", "precision 0", "Pass"),
    ("TC30", "ML", "Stratified split", "649 rows", "130 test, equal rate", "Pass"),
    ("TC31", "ML", "No train/test overlap", "split indices", "empty intersection", "Pass"),
    ("TC32", "Fairness", "Protected attribute", "feature lists", "'sex' absent", "Pass"),
    ("TC33", "ML", "Beats baseline", "best model", "F1 > 0.5, recall > 0.5", "Pass"),
    ("TC34", "ML", "Selection by CV", "5 models", "max CV F1 chosen", "Pass"),
    ("TC35", "ML", "Reproducible", "train twice", "same probabilities", "Pass"),
    ("TC36", "Robustness", "Missing / unknown values", "NaN in inputs", "valid probabilities", "Pass"),
    ("TC37", "Metamorphic", "Lower G1", "G1 16 vs 5", "risk(5) >= risk(16)", "Pass"),
    ("TC40", "System", "Valid record", "G1 15, ...", "probability, band", "Pass"),
    ("TC41", "System", "Weak vs strong", "G1 6 vs 17", "At risk vs Pass", "Pass"),
    ("TC42", "Validation", "Out of range", "G1 25", "ValueError", "Pass"),
    ("TC43", "Validation", "Wrong type", "absences 'many'", "ValueError", "Pass"),
    ("TC44", "Validation", "Bad category", "higher 'maybe'", "ValueError", "Pass"),
    ("TC45", "Validation", "Unknown field", "shoe_size", "ValueError", "Pass"),
    ("TC46", "System", "Blank fields", "only G1", "others imputed and listed", "Pass"),
    ("TC47", "Robustness", "Batch with bad row", "G1 14 and 99", "row 1 ok, row 2 error", "Pass"),
    ("TC48", "Unit", "Missing model", "empty folder", "FileNotFoundError", "Pass"),
    ("TC49", "Unit", "Unknown scenario", "'term9'", "ValueError", "Pass"),
    ("TC60", "Web", "All pages load", "5 pages + early form", "HTTP 200", "Pass"),
    ("TC61", "Web", "Predict weak student", "G1 6, 3 failures", "High risk shown", "Pass"),
    ("TC62", "Web", "Predict strong student", "G1 17, 0 failures", "Low risk shown", "Pass"),
    ("TC63", "Web", "Invalid form value", "G1 25", "error message shown", "Pass"),
    ("TC64", "Web", "Start-of-year form", "scenario=early", "no G1 field", "Pass"),
    ("TC65", "Web", "Batch upload + download", "CSV with 1 bad row", "table, error, 3-row CSV", "Pass"),
    ("TC66", "Web", "Wrong or missing file", ".txt / no file", "HTTP 400", "Pass"),
    ("TC67", "Security", "Figure path traversal", "../metrics.csv", "HTTP 404", "Pass"),
    ("TC68", "Web", "Unknown download", "bad token", "HTTP 404", "Pass"),
]
table(pd.DataFrame(tests, columns=["ID", "Type", "Test", "Input", "Expected", "Result"]),
      "Test cases (python -m unittest: 39 tests, all pass)")

h("Appendix B: Training and testing data")
p(f"Training set: {meta['term1']['train_size']} students (results/train_term1.csv). Test set: "
  f"{meta['term1']['test_size']} students with the deployed model's predictions "
  "(results/test_predictions_term1.csv). The first 15 test students are shown below.")
tp = pd.read_csv(RES / "test_predictions_term1.csv", index_col=0)
show = tp[["school", "age", "failures", "studytime", "higher", "absences", "G1", "at_risk", "predicted",
           "probability_at_risk"]].head(15).reset_index().rename(columns={"index": "row"})
table(show, "Sample of the test set with predictions (after term 1)")
table(fair["early"][["attribute", "group", "n", "actual_at_risk_rate", "flagged_rate", "precision", "recall"]],
      "Fairness audit at the start of the year")

h("Appendix C: Additional figures")
for name, cap in [("eda_risk_by_higher.png", "At-risk rate by wish to go to higher education"),
                  ("eda_risk_by_school.png", "At-risk rate by school"),
                  ("eda_risk_by_studytime.png", "At-risk rate by weekly study time"),
                  ("eda_absences.png", "Absences by outcome"),
                  ("eda_correlation.png", "Correlation matrix of numeric variables"),
                  ("roc_early.png", "ROC curves (start of year)"),
                  ("feature_importance_early.png", "Permutation feature importance (start of year)")]:
    figure(FIG / name, cap, 11)
figure(DFIG / "web_dashboard.png", "Web interface - Dashboard page", 15)
figure(DFIG / "web_results.png", "Web interface - Results page", 15)
figure(DFIG / "gui_predict.png", "Desktop interface - Predict tab", 14)
figure(DFIG / "gui_results.png", "Desktop interface - Results tab", 14)
figure(DFIG / "gui_data.png", "Desktop interface - Data tab", 14)

h("Appendix D: User guide")
bullets([
    "Install Python 3.11+ and run: pip install -r requirements.txt",
    "Run the pipeline once: python main.py pipeline",
    "Open the web interface: python main.py web, then go to http://127.0.0.1:5000 in a browser. On the "
    "Predict page choose the scenario, enter what is known and press 'Assess risk'. On the Batch page upload a CSV file.",
    "Or open the desktop interface: python main.py gui.",
    "Predict many students: python main.py predict --csv file.csv (results saved next to the input file).",
    "Run the tests: python -m unittest -v",
])

# ======================================================================= Appendix E: code
import inspect
import sys

sys.path.insert(0, str(ROOT))
from analyser import cleaning, evaluation, models, pipeline, predictor  # noqa: E402

h("Appendix E: Python implementation - code walkthrough")
p("The whole system is written in Python 3. The source is organised as a package, analyser/, with one "
  "module per task, and an entry point, main.py. Table E1 lists the modules; the listings after it are "
  "the key functions, copied automatically from the source files so that they always match the submitted code.")
modules = [
    ("main.py", "Command-line entry point (argparse): pipeline, predict, gui, swot commands", "main()"),
    ("analyser/config.py", "Paths, random seed, data dictionary (valid ranges and categories), the two scenarios, risk bands", "features_for(), risk_band()"),
    ("analyser/cleaning.py", "Load the raw CSV, check the schema, remove duplicates, range/category checks, create the target", "load_raw(), clean()"),
    ("analyser/storage.py", "Save and load the cleaned data in SQLite; log every training run", "save_students(), load_students(), log_run()"),
    ("analyser/eda.py", "Exploratory charts (histogram, bar charts, scatter, box plot, heat map)", "run_all()"),
    ("analyser/models.py", "Preprocessing pipeline, 5 classifiers, grid search with stratified 5-fold CV, model selection", "build_preprocessor(), train_all(), select_best()"),
    ("analyser/evaluation.py", "Metrics, confusion matrix, ROC curves, permutation importance, fairness audit", "compute_metrics(), fairness_audit()"),
    ("analyser/pipeline.py", "Runs the CRISP-DM phases in order and saves all results", "run()"),
    ("analyser/predictor.py", "Saves/loads models, validates new input, predicts one student or a CSV file", "RiskPredictor"),
    ("analyser/web.py", "Flask web interface: Dashboard, Predict, Batch, Results and Data pages (templates/, static/)", "create_app()"),
    ("analyser/gui.py", "tkinter desktop interface with Predict, Results and Data tabs", "App"),
    ("analyser/swot.py", "Draws the SWOT analysis figure", "draw()"),
    ("tests/test_analyser.py", "30 unit, integration, ML and system tests (unittest)", "TC01-TC49"),
    ("tests/test_web.py", "9 web system tests through HTTP (Flask test client)", "TC60-TC68"),
]
table(pd.DataFrame(modules, columns=["File", "Responsibility", "Main functions / classes"]),
      "Python modules of the Student Risk Analyser")


def listing(title, obj, explanation):
    doc.add_heading(title, 3)
    p(explanation)
    src = inspect.getsource(obj).rstrip()
    para = doc.add_paragraph()
    para.paragraph_format.left_indent = Cm(0.4)
    run = para.add_run(src)
    run.font.name = "Consolas"
    run.font.size = Pt(7.5)


listing("E.1 Data cleaning - cleaning.clean()", cleaning.clean,
        "Validates the raw data against the data dictionary: missing columns raise an error, invalid numbers "
        "and categories become missing values, duplicates and rows without G3 are removed, and the target "
        "at_risk is created. It returns the clean data and a report of every change.")
listing("E.2 Preprocessing - models.build_preprocessor()", models.build_preprocessor,
        "Builds a ColumnTransformer: numeric columns are imputed with the median and standardised; categorical "
        "columns are imputed with the most frequent value and one-hot encoded. Because it is part of the model "
        "pipeline, it learns these statistics from the training data only.")
listing("E.3 Candidate models - models.candidate_models()", models.candidate_models,
        "Defines the five classifiers and the hyper-parameter grid searched for each. Class weights "
        "'balanced' make errors on the smaller at-risk class count more.")
listing("E.4 Training with cross-validation - models.train_all()", models.train_all,
        "For each model, GridSearchCV tries every parameter combination with stratified 5-fold cross-validation "
        "on the training set, scores it with F1 for the at-risk class, and keeps the best one. Training time is "
        "measured for the efficiency analysis.")
listing("E.5 Metrics - evaluation.compute_metrics()", evaluation.compute_metrics,
        "Computes the confusion matrix (TP, FP, TN, FN), accuracy, precision, recall, F1 and ROC AUC, with "
        "'at risk' as the positive class.")
listing("E.6 Fairness audit - evaluation.fairness_audit()", evaluation.fairness_audit,
        "Splits the test set by sex, address and school and compares the actual at-risk rate, the rate of "
        "students flagged, precision and recall in each group.")
listing("E.7 Input validation - RiskPredictor.validate()", predictor.RiskPredictor.validate,
        "Checks every field of a new student before prediction. Unknown fields, numbers out of range, wrong "
        "types and invalid categories raise a clear error; blank fields are left for the model to impute.")
listing("E.8 Prediction - RiskPredictor.predict_one()", predictor.RiskPredictor.predict_one,
        "Turns the validated record into a one-row table, asks the pipeline for the probability of being at "
        "risk and returns the prediction, the Low / Medium / High band and the list of imputed fields.")
listing("E.9 CRISP-DM pipeline - pipeline.run()", pipeline.run,
        "Runs the whole lifecycle: load and clean, store in SQLite, draw charts, then for each scenario split, "
        "train, evaluate, draw the result charts, audit fairness and save the best model.")

# Pre-fill the contents with the headings so they show even before Word updates the field
# (Word replaces this with the full table and page numbers when fields are updated).
headings = [(int(par.style.name[-1]), par.text) for par in doc.paragraphs
            if par.style.name in ("Heading 1", "Heading 2") and par.text != "Contents"]
placeholder = next(toc_paragraph._p.iter(qn("w:t")))
toc_run = placeholder.getparent()
toc_run.remove(placeholder)
for i, (level, text) in enumerate(headings):
    if i:
        toc_run.append(OxmlElement("w:br"))
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = ("      " if level == 2 else "") + text
    toc_run.append(t)

doc.save(OUT)
print(f"Saved {OUT}")

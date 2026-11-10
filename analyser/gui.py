"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Desktop interface (tkinter, Python standard library).

Tabs
  Predict - enter one student's details and get the probability of being at risk
            (empty fields are filled in by the model); or load a CSV for many students
  Results - test-set metrics table and evaluation charts
  Data    - exploratory charts of the training data
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from . import config
from .predictor import RiskPredictor

# Fields shown on the form (the most important ones). Others are imputed.
FORM_FIELDS = [
    ("G1", "First-term grade G1 (0-20)", None),
    ("failures", "Past class failures (0-4)", None),
    ("absences", "Absences (0-93)", None),
    ("studytime", "Weekly study time (1=<2h ... 4=>10h)", ["", "1", "2", "3", "4"]),
    ("higher", "Wants higher education", ["", "yes", "no"]),
    ("school", "School", ["", "GP", "MS"]),
    ("schoolsup", "Extra school support", ["", "yes", "no"]),
    ("Dalc", "Weekday alcohol use (1-5)", ["", "1", "2", "3", "4", "5"]),
    ("Walc", "Weekend alcohol use (1-5)", ["", "1", "2", "3", "4", "5"]),
    ("goout", "Going out with friends (1-5)", ["", "1", "2", "3", "4", "5"]),
    ("Medu", "Mother's education (0-4)", ["", "0", "1", "2", "3", "4"]),
    ("age", "Age (15-22)", None),
]
BAND_COLOURS = {"Low": "#2E7D32", "Medium": "#E08E0B", "High": "#C62828"}


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Student Risk Analyser")
        self.geometry("980x720")
        self.minsize(820, 600)
        self._images = {}          # keep references so tkinter does not drop images
        self.predictors = {}

        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=8, pady=8)
        nb.add(self._predict_tab(nb), text="Predict")
        nb.add(self._results_tab(nb), text="Results")
        nb.add(self._data_tab(nb), text="Data")

    # ------------------------------------------------------------ helpers
    def _predictor(self, scenario: str) -> RiskPredictor:
        if scenario not in self.predictors:
            self.predictors[scenario] = RiskPredictor(scenario)
        return self.predictors[scenario]

    def _load_image(self, canvas: tk.Canvas, path: Path, max_width: int = 900) -> None:
        """Show a PNG on a scrollable canvas (shrunk if wider than max_width)."""
        canvas.delete("all")
        if not path.exists():
            canvas.create_text(10, 10, anchor="nw",
                               text=f"Missing {path.name}. Run 'python main.py pipeline'.")
            return
        img = tk.PhotoImage(file=str(path))
        factor = max(1, -(-img.width() // max_width))      # ceiling division
        if factor > 1:
            img = img.subsample(factor)
        self._images[id(canvas)] = img
        x = max(0, (canvas.winfo_width() - img.width()) // 2)
        canvas.create_image(x, 0, anchor="nw", image=img)
        canvas.configure(scrollregion=(0, 0, img.width(), img.height()))
        canvas.yview_moveto(0)

    # ------------------------------------------------------------ predict tab
    def _predict_tab(self, parent):
        frame = ttk.Frame(parent, padding=12)
        left = ttk.LabelFrame(frame, text="Student details (leave blank if unknown)", padding=10)
        left.pack(side="left", fill="y")

        self.scenario = tk.StringVar(value="term1")
        sc = ttk.Frame(left)
        sc.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        ttk.Label(sc, text="When:").pack(side="left")
        for key, spec in config.SCENARIOS.items():
            ttk.Radiobutton(sc, text=spec["title"], value=key, variable=self.scenario,
                            command=self._toggle_g1).pack(side="left", padx=4)

        self.inputs = {}
        for i, (field, label, choices) in enumerate(FORM_FIELDS, start=1):
            ttk.Label(left, text=label).grid(row=i, column=0, sticky="w", pady=2)
            var = tk.StringVar()
            widget = (ttk.Combobox(left, textvariable=var, values=choices, width=10, state="readonly")
                      if choices else ttk.Entry(left, textvariable=var, width=12))
            widget.grid(row=i, column=1, sticky="w", padx=6, pady=2)
            self.inputs[field] = (var, widget)

        buttons = ttk.Frame(left)
        buttons.grid(row=len(FORM_FIELDS) + 1, column=0, columnspan=2, pady=10, sticky="w")
        ttk.Button(buttons, text="Assess risk", command=self._assess).pack(side="left")
        ttk.Button(buttons, text="Clear", command=self._clear).pack(side="left", padx=6)
        ttk.Button(buttons, text="Predict CSV file...", command=self._predict_csv).pack(side="left")

        right = ttk.LabelFrame(frame, text="Result", padding=16)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.result_big = tk.Label(right, text="-", font=("Segoe UI", 28, "bold"))
        self.result_big.pack(anchor="w")
        self.result_text = ttk.Label(right, text="Fill in what you know and press 'Assess risk'.",
                                     wraplength=380, justify="left")
        self.result_text.pack(anchor="w", pady=8)
        self.model_text = ttk.Label(right, text="", wraplength=380, justify="left", foreground="#555")
        self.model_text.pack(anchor="w", side="bottom")
        ttk.Label(right, text=("This is decision support only. A tutor should review every "
                               "result together with the student's circumstances."),
                  wraplength=380, foreground="#555").pack(anchor="w", side="bottom", pady=6)
        return frame

    def _toggle_g1(self):
        var, widget = self.inputs["G1"]
        if self.scenario.get() == "early":
            var.set("")
            widget.state(["disabled"])
        else:
            widget.state(["!disabled"])

    def _clear(self):
        for var, _ in self.inputs.values():
            var.set("")
        self.result_big.configure(text="-", fg="black")
        self.result_text.configure(text="Fill in what you know and press 'Assess risk'.")

    def _assess(self):
        scenario = self.scenario.get()
        record = {f: v.get() for f, (v, _) in self.inputs.items()
                  if f in config.features_for(scenario)}
        try:
            predictor = self._predictor(scenario)
            r = predictor.predict_one(record)
        except (ValueError, FileNotFoundError) as exc:
            messagebox.showerror("Cannot assess", str(exc))
            return
        band = r["risk_band"]
        self.result_big.configure(text=f"{band} risk  {r['probability_at_risk']:.0%}",
                                  fg=BAND_COLOURS[band])
        n_imputed = len(r["imputed_fields"])
        self.result_text.configure(text=(
            f"Prediction: {r['prediction']}\n"
            f"Probability of failing (G3 < {config.PASS_MARK}): {r['probability_at_risk']:.1%}\n\n"
            f"{n_imputed} of {len(predictor.features)} fields were not given and were filled "
            f"with typical values from the training data."))
        m = predictor.meta
        self.model_text.configure(text=(
            f"Model: {m.get('model')} ({m.get('title')}). Test set: accuracy "
            f"{m.get('test_accuracy', 0):.2f}, precision {m.get('test_precision', 0):.2f}, "
            f"recall {m.get('test_recall', 0):.2f}."))

    def _predict_csv(self):
        path = filedialog.askopenfilename(title="Choose a CSV of students",
                                          filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8").splitlines()[0]
            df = pd.read_csv(path, sep=";" if ";" in text else ",")
            out = self._predictor(self.scenario.get()).predict_batch(df)
        except Exception as exc:  # show any file problem to the user instead of crashing
            messagebox.showerror("Cannot read file", str(exc))
            return
        save = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="predictions.csv")
        if save:
            out.to_csv(save, index=False)
        ok = out[out["error"] == ""]
        messagebox.showinfo("Done", f"{len(ok)} of {len(out)} students predicted.\n"
                                    f"{(ok['prediction'] == 'At risk').sum()} flagged at risk.")

    # ------------------------------------------------------------ results tab
    def _results_tab(self, parent):
        frame = ttk.Frame(parent, padding=8)
        metrics_file = config.RESULTS_DIR / "metrics.csv"
        cols = ["scenario", "model", "accuracy", "precision", "recall", "f1", "roc_auc"]
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=10)
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, width=150 if c == "model" else 90, anchor="center")
        if metrics_file.exists():
            for _, row in pd.read_csv(metrics_file)[cols].round(3).iterrows():
                tree.insert("", "end", values=list(row))
        tree.pack(fill="x")
        self._chart_selector(frame, ["confusion_matrix_term1", "confusion_matrix_early",
                                     "model_comparison", "roc_term1", "roc_early",
                                     "feature_importance_term1", "feature_importance_early", "swot"])
        return frame

    # ------------------------------------------------------------ data tab
    def _data_tab(self, parent):
        frame = ttk.Frame(parent, padding=8)
        names = sorted(p.stem for p in config.FIGURES_DIR.glob("eda_*.png")) or ["eda_grade_distribution"]
        self._chart_selector(frame, names)
        return frame

    def _chart_selector(self, frame, names):
        bar = ttk.Frame(frame)
        bar.pack(fill="x", pady=6)
        ttk.Label(bar, text="Chart:").pack(side="left")
        choice = tk.StringVar(value=names[0])
        area = ttk.Frame(frame)
        area.pack(fill="both", expand=True)
        canvas = tk.Canvas(area, highlightthickness=0)
        scroll = ttk.Scrollbar(area, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        canvas.bind("<MouseWheel>", lambda e: canvas.yview_scroll(-e.delta // 120, "units"))
        show = lambda *_: self._load_image(canvas, config.FIGURES_DIR / f"{choice.get()}.png")
        box = ttk.Combobox(bar, textvariable=choice, values=names, state="readonly", width=32)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", show)
        canvas.bind("<Configure>", show)      # redraw centred when the window is resized


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

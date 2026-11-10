"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Draws the design diagrams used in the report:
  - data flow diagram (level 1)
  - CRISP-DM lifecycle as followed in this project
Run:  python docs/diagrams.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Ellipse

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, fc, shape="process"):
    if shape == "store":            # data store: open-ended rectangle
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec="#333"))
        ax.plot([x + 0.18, x + 0.18], [y, y + h], color="#333", lw=1)
    elif shape == "entity":         # external entity: square box, bold
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=fc, ec="#333", lw=2))
    else:                           # process: rounded box
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc=fc, ec="#333"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, wrap=True)


def arrow(ax, x1, y1, x2, y2, label="", dy=0.12):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color="#333", lw=1))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", fontsize=7, color="#444",
                bbox=dict(fc="white", ec="none", pad=0.5))


def data_flow():
    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.5)
    ax.axis("off")
    P, S, E = "#DCEBFA", "#FFF3C4", "#E2E2E2"
    box(ax, 0.2, 4.8, 1.8, 1.0, "UCI repository\n(student-por.csv)", E, "entity")
    box(ax, 2.6, 4.8, 1.8, 1.0, "1. Load &\nclean data", P)
    box(ax, 5.0, 4.8, 2.0, 1.0, "D1 SQLite\nstudents.db", S, "store")
    box(ax, 7.6, 4.8, 1.8, 1.0, "2. Explore\n(EDA charts)", P)
    box(ax, 5.0, 2.9, 2.0, 1.0, "3. Train & tune\n5 classifiers\n(5-fold CV)", P)
    box(ax, 7.6, 2.9, 1.8, 1.0, "4. Evaluate on\ntest set", P)
    box(ax, 10.0, 2.9, 1.8, 1.0, "D2 results/\nmetrics, figures", S, "store")
    box(ax, 5.0, 0.9, 2.0, 1.0, "D3 models/\n.joblib + .json", S, "store")
    box(ax, 2.6, 0.9, 1.8, 1.0, "5. Predict\n(validate input)", P)
    box(ax, 0.2, 0.9, 1.8, 1.0, "Tutor / user\n(GUI or CLI)", E, "entity")
    box(ax, 10.0, 4.8, 1.8, 1.0, "Report /\nvideo", E, "entity")

    arrow(ax, 2.0, 5.3, 2.6, 5.3, "raw CSV")
    arrow(ax, 4.4, 5.3, 5.0, 5.3, "clean rows")
    arrow(ax, 7.0, 5.3, 7.6, 5.3, "clean rows")
    arrow(ax, 9.4, 5.3, 10.0, 5.3, "PNG charts")
    arrow(ax, 6.0, 4.8, 6.0, 3.9, "train 80 %", dy=0)
    arrow(ax, 7.0, 3.4, 7.6, 3.4, "fitted models")
    arrow(ax, 9.4, 3.4, 10.0, 3.4, "metrics")
    arrow(ax, 10.9, 3.9, 10.9, 4.8, "")
    arrow(ax, 6.6, 4.8, 8.2, 3.9, "test 20 %", dy=0.05)
    arrow(ax, 6.0, 2.9, 6.0, 1.9, "best model", dy=0)
    arrow(ax, 5.0, 1.4, 4.4, 1.4, "pipeline")
    arrow(ax, 2.0, 1.55, 2.6, 1.55, "student data", dy=0.1)
    arrow(ax, 2.6, 1.15, 2.0, 1.15, "risk %, band", dy=-0.3)
    ax.set_title("Level-1 data flow diagram - Student Risk Analyser", fontsize=12, weight="bold")
    legend = [("External entity", E), ("Process", P), ("Data store", S)]
    for i, (name, c) in enumerate(legend):
        ax.add_patch(FancyBboxPatch((8.0 + i * 1.35, 0.25), 0.25, 0.25, boxstyle="square,pad=0", fc=c, ec="#333"))
        ax.text(8.32 + i * 1.35, 0.37, name, fontsize=7.5, va="center")
    fig.tight_layout()
    fig.savefig(OUT / "data_flow_diagram.png", dpi=150)
    plt.close(fig)


def lifecycle():
    import math
    phases = ["1. Business\nunderstanding", "2. Data\nunderstanding", "3. Data\npreparation",
              "4. Modelling", "5. Evaluation", "6. Deployment"]
    notes = ["Goal: flag students\nlikely to fail (G3<10)", "EDA: 8 charts,\nsummary statistics",
             "cleaning.py, SQLite,\nimputation in pipeline", "5 classifiers,\ngrid search + CV",
             "accuracy, precision,\nconfusion matrix, fairness", "saved model,\nGUI + CLI predictor"]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.axis("off")
    ax.add_patch(Ellipse((0, 0), 2.6, 2.6, fc="#FFF3C4", ec="#333"))
    ax.text(0, 0, "Data\n(649 students)", ha="center", va="center", fontsize=10, weight="bold")
    n = len(phases)
    for i, (p, note) in enumerate(zip(phases, notes)):
        a = math.pi / 2 - 2 * math.pi * i / n
        x, y = 3.0 * math.cos(a), 3.0 * math.sin(a)
        ax.add_patch(Ellipse((x, y), 2.4, 1.5, fc="#DCEBFA", ec="#333"))
        ax.text(x, y + 0.2, p, ha="center", va="center", fontsize=9, weight="bold")
        ax.text(x, y - 0.4, note, ha="center", va="center", fontsize=6.8, color="#333")
        a2 = math.pi / 2 - 2 * math.pi * (i + 1) / n
        x2, y2 = 3.0 * math.cos(a2), 3.0 * math.sin(a2)
        ax.add_patch(FancyArrowPatch((x + (x2 - x) * 0.33, y + (y2 - y) * 0.33),
                                     (x + (x2 - x) * 0.67, y + (y2 - y) * 0.67),
                                     arrowstyle="-|>", mutation_scale=14, color="#555",
                                     connectionstyle="arc3,rad=-0.2"))
    ax.set_title("CRISP-DM lifecycle followed in this project", fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "crisp_dm.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    data_flow()
    lifecycle()
    print(f"Saved diagrams in {OUT}")

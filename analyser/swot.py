"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
SWOT analysis of the Student Risk Analyser, drawn with matplotlib using the
2x2 template from the module slides:
    Internal / External  x  Positive / Negative
    Strengths = light green, Weaknesses = amber, Opportunities = green, Threats = red
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from . import config

SWOT = {
    "Strengths": [
        "Full CRISP-DM pipeline in one command: clean, explore, train, evaluate, deploy",
        "After term 1 the model catches most failing students (high recall) with AUC near 0.9",
        "Validated input, saved models and fixed seed make results reproducible",
    ],
    "Weaknesses": [
        "Small data set (649 students, about 20 at-risk students in the test set)",
        "Low precision at the start of the year: many false alarms before grades exist",
        "Data come from two Portuguese schools in 2005-06, so they may not generalise",
    ],
    "Opportunities": [
        "Early-warning tool for tutors to offer support before final exams",
        "Retrain on a university's own (consented) data to fit its students",
        "Add explanations per student and a web dashboard for staff",
    ],
    "Threats": [
        "Bias or unfair labelling of groups of students if used without human review",
        "GDPR: real student records are personal data and need a lawful basis",
        "Over-reliance on scores; students' circumstances change during the year",
    ],
}

COLOURS = {
    "Strengths": "#B7E1A1",      # light green
    "Weaknesses": "#F6C26B",     # amber
    "Opportunities": "#5DB760",  # green
    "Threats": "#E76F6F",        # red
}


def draw(path: Path | None = None) -> Path:
    """Draw the SWOT grid and save it as PNG. Returns the file path."""
    path = path or config.FIGURES_DIR / "swot.png"
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    # column and row headers
    ax.text(3.35, 10.25, "POSITIVE", ha="center", fontsize=13, weight="bold", color="#2E7D32")
    ax.text(8.15, 10.25, "NEGATIVE", ha="center", fontsize=13, weight="bold", color="#C62828")
    ax.text(0.35, 7.35, "INTERNAL", rotation=90, va="center", fontsize=13, weight="bold", color="#B8860B")
    ax.text(0.35, 2.55, "EXTERNAL", rotation=90, va="center", fontsize=13, weight="bold", color="#1565C0")

    cells = {
        "Strengths": (0.95, 5.0), "Weaknesses": (5.75, 5.0),
        "Opportunities": (0.95, 0.2), "Threats": (5.75, 0.2),
    }
    w, h = 4.6, 4.6
    for name, (x, y) in cells.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=COLOURS[name], ec="white", lw=2))
        ax.text(x + 0.25, y + h - 0.45, name, fontsize=15, weight="bold", va="top")
        text = "\n\n".join(f"{i}. " + textwrap.fill(item, 46, subsequent_indent="    ")
                           for i, item in enumerate(SWOT[name], 1))
        ax.text(x + 0.25, y + h - 1.1, text, fontsize=10, va="top", linespacing=1.25)

    ax.set_title("SWOT analysis - Student Risk Analyser", fontsize=16, weight="bold", pad=4)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path

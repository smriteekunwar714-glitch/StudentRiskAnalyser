"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Exploratory data analysis and visualisation (CRISP-DM phase: Data Understanding).

Each chart answers one question about the data and is saved as a PNG for the
report and the GUI.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

RISK_COLOUR = "#E45756"
PASS_COLOUR = "#4C78A8"


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics of the numeric columns."""
    return df[list(config.NUMERIC_RANGES)].describe().T.round(2)


def grade_distribution(df, path):
    """How are final grades distributed, and where is the pass mark?"""
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.arange(-0.5, 21.5, 1)
    ax.hist(df.loc[df.G3 >= config.PASS_MARK, "G3"], bins=bins, color=PASS_COLOUR, label="Pass")
    ax.hist(df.loc[df.G3 < config.PASS_MARK, "G3"], bins=bins, color=RISK_COLOUR, label="At risk (fail)")
    ax.axvline(config.PASS_MARK - 0.5, color="black", ls="--", lw=1)
    ax.set_xlabel("Final grade G3 (0-20)")
    ax.set_ylabel("Number of students")
    ax.set_title(f"Final grades ({df[config.TARGET].mean():.1%} at risk)")
    ax.legend()
    _save(fig, path)


def risk_rate_by(df, column, path, xlabel):
    """Share of at-risk students for each value of one column."""
    rate = df.groupby(column)[config.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(rate.index.astype(str), rate["mean"], color=RISK_COLOUR)
    for bar, n in zip(bars, rate["size"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, f"n={n}",
                ha="center", fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Share of students at risk")
    ax.set_ylim(0, min(1, rate["mean"].max() + 0.15))
    ax.set_title(f"At-risk rate by {xlabel.lower()}")
    _save(fig, path)


def g1_vs_g3(df, path):
    """How strongly does the first-term grade predict the final grade?"""
    fig, ax = plt.subplots(figsize=(6, 4.5))
    rng = np.random.default_rng(config.RANDOM_STATE)
    jitter = lambda s: s + rng.uniform(-0.25, 0.25, len(s))
    colours = np.where(df[config.TARGET] == 1, RISK_COLOUR, PASS_COLOUR)
    ax.scatter(jitter(df.G1), jitter(df.G3), c=colours, s=10, alpha=0.6)
    ax.axhline(config.PASS_MARK - 0.5, color="black", ls="--", lw=1)
    ax.set_xlabel("First-term grade G1")
    ax.set_ylabel("Final grade G3")
    r = df[["G1", "G3"]].corr().iloc[0, 1]
    ax.set_title(f"First-term vs final grade (r = {r:.2f})")
    _save(fig, path)


def correlation_heatmap(df, path):
    """Correlation between numeric variables and the target."""
    cols = list(config.NUMERIC_RANGES) + [config.TARGET]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=8)
    ax.set_yticks(range(len(cols)), cols, fontsize=8)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix (numeric variables)")
    _save(fig, path)


def absences_boxplot(df, path):
    """Do students at risk miss more classes?"""
    fig, ax = plt.subplots(figsize=(6, 4))
    data = [df.loc[df[config.TARGET] == 0, "absences"], df.loc[df[config.TARGET] == 1, "absences"]]
    ax.boxplot(data, tick_labels=[config.NEGATIVE_LABEL, config.POSITIVE_LABEL])
    ax.set_ylabel("Absences")
    ax.set_title("School absences by outcome")
    _save(fig, path)


def run_all(df: pd.DataFrame, out_dir: Path = config.FIGURES_DIR) -> list[Path]:
    """Create every EDA chart. Returns the list of files written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("eda_grade_distribution.png", lambda p: grade_distribution(df, p)),
        ("eda_risk_by_failures.png", lambda p: risk_rate_by(df, "failures", p, "Past class failures")),
        ("eda_risk_by_studytime.png", lambda p: risk_rate_by(df, "studytime", p, "Weekly study time (1=<2h, 4=>10h)")),
        ("eda_risk_by_higher.png", lambda p: risk_rate_by(df, "higher", p, "Wants higher education")),
        ("eda_risk_by_school.png", lambda p: risk_rate_by(df, "school", p, "School")),
        ("eda_g1_vs_g3.png", lambda p: g1_vs_g3(df, p)),
        ("eda_absences.png", lambda p: absences_boxplot(df, p)),
        ("eda_correlation.png", lambda p: correlation_heatmap(df, p)),
    ]
    written = []
    for name, job in jobs:
        path = out_dir / name
        job(path)
        written.append(path)
    return written

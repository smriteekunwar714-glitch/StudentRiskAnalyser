"""
COMP09118_CW_CAMPUSxx_LastName_BannerID
Student Risk Analyser - command-line entry point.

Usage
  python main.py pipeline                 clean data, draw charts, train, evaluate, save models
  python main.py predict --csv FILE       predict every student in a CSV file
  python main.py predict --scenario early --csv FILE
  python main.py gui                      open the desktop interface
  python main.py web                      start the web interface at http://127.0.0.1:5000
  python main.py swot                     draw the SWOT analysis figure
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def cmd_pipeline(_args) -> int:
    from analyser import pipeline
    metrics = pipeline.run()
    print()
    print(metrics[["scenario", "model", "accuracy", "precision", "recall", "f1", "roc_auc"]]
          .round(3).to_string(index=False))
    return 0


def cmd_predict(args) -> int:
    from analyser.predictor import RiskPredictor
    path = Path(args.csv)
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        return 1
    sep = ";" if ";" in path.read_text(encoding="utf-8").splitlines()[0] else ","
    df = pd.read_csv(path, sep=sep)
    out = RiskPredictor(args.scenario).predict_batch(df)
    out_path = Path(args.out) if args.out else path.with_name(path.stem + f"_predictions_{args.scenario}.csv")
    out.to_csv(out_path, index=False)
    ok = out[out["error"] == ""]
    print(f"{len(ok)} of {len(out)} students predicted, {(ok['prediction'] == 'At risk').sum()} at risk.")
    if len(ok) < len(out):
        print(f"{len(out) - len(ok)} rows had invalid data (see the 'error' column).")
    print(f"Saved: {out_path}")
    return 0


def cmd_gui(_args) -> int:
    from analyser import gui
    gui.main()
    return 0


def cmd_web(args) -> int:
    from analyser import web
    web.main(port=args.port)
    return 0


def cmd_swot(_args) -> int:
    from analyser import swot
    print(f"Saved: {swot.draw()}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Student Risk Analyser")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("pipeline", help="run the full data science pipeline").set_defaults(func=cmd_pipeline)
    p = sub.add_parser("predict", help="predict students from a CSV file")
    p.add_argument("--csv", required=True, help="CSV file with student data")
    p.add_argument("--scenario", choices=["early", "term1"], default="term1")
    p.add_argument("--out", help="output CSV (default: <input>_predictions_<scenario>.csv)")
    p.set_defaults(func=cmd_predict)
    sub.add_parser("gui", help="open the desktop interface").set_defaults(func=cmd_gui)
    w = sub.add_parser("web", help="start the web interface")
    w.add_argument("--port", type=int, default=5000)
    w.set_defaults(func=cmd_web)
    sub.add_parser("swot", help="draw the SWOT figure").set_defaults(func=cmd_swot)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

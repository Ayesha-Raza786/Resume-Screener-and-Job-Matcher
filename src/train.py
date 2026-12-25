
"""Train on all accepted data plus new batches, then apply the quality gate."""
import json
import sys
from datetime import datetime, timezone

import joblib
import pandas as pd

from src.common import (DATA, METRICS_PATH, MODEL_PATH, ROOT, evaluate,
                        make_pipeline, read_csv, text_key)

MIN_F1 = 0.64       # minimum required score
TOLERANCE = 0.005   # allowed drop compared with the live model
LOG_PATH = ROOT / "reports" / "runs.csv"


def build_training_data(new_files, test):
    base = read_csv(DATA / "base" / "train.csv")
    old = [read_csv(p) for p in sorted((DATA / "accepted").glob("*.csv"))]
    new = [read_csv(p) for p in new_files]

    for frame in new:
        frame["Category"] = frame["Category"].astype(str).str.strip().str.upper()
        unknown = set(frame["Category"]) - set(base["Category"])
        if unknown:
            raise ValueError(f"unknown categories: {sorted(unknown)}")
        if frame["Resume_str"].isna().any():
            raise ValueError("empty resume text found")

    df = pd.concat([base, *old, *new], ignore_index=True)
    key = text_key(df["Resume_str"])
    # newest label wins; anything also in the test set is removed (no leakage)
    keep = ~key.duplicated(keep="last") & ~key.isin(set(text_key(test["Resume_str"])))
    return df[keep]


def move(files, folder):
    (DATA / folder).mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    for path in files:
        path.rename(DATA / folder / f"{stamp}_{path.name}")


def log(row):
    LOG_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", index=False,
                               header=not LOG_PATH.exists())


def main():
    test = read_csv(DATA / "base" / "test.csv")
    new_files = sorted((DATA / "new").glob("*.csv"))
    run = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "new_files": ";".join(p.name for p in new_files)}
    live = evaluate(joblib.load(MODEL_PATH), test) if MODEL_PATH.exists() else None

    try:
        train = build_training_data(new_files, test)
        model = make_pipeline().fit(train["Resume_str"], train["Category"])
        scores = evaluate(model, test)
        required = max(MIN_F1, live["macro_f1"] - TOLERANCE if live else 0)
        accepted = scores["macro_f1"] >= required
        reason = f"macro F1 {scores['macro_f1']} (required {required:.4f})"
    except ValueError as error:
        train, scores, accepted, reason = [], {}, False, str(error)

    log({**run, "rows": len(train), "accuracy": scores.get("accuracy"),
         "macro_f1": scores.get("macro_f1"),
         "status": "accepted" if accepted else "rejected", "reason": reason})
    print("ACCEPTED" if accepted else "REJECTED", "-", reason)

    if not accepted:
        move(new_files, "rejected")
        sys.exit(1)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(
        {**scores, "rows": len(train), "trained_at": run["time"]}, indent=2))
    move(new_files, "accepted")


if __name__ == "__main__":
    main()
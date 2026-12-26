"""Shared paths, text cleaning, model and evaluation code."""
import html
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
COLUMNS = ["Resume_str", "Category"]
TOKEN = r"(?u)[a-z][a-z0-9+#]*(?:\.[a-z0-9+#]+)*"  # keeps c++, c#, r


def clean_resume(text):
    text = html.unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>|https?://\S+|www\.\S+|\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#./-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_key(series):
    """Used to detect duplicate resumes."""
    return series.map(clean_resume)


def read_csv(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}")
    return df[COLUMNS]


def make_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_resume, token_pattern=TOKEN,
                                  stop_words="english", ngram_range=(1, 2),
                                  max_features=10000, min_df=2, max_df=0.95,
                                  sublinear_tf=True)),
        ("svm", LinearSVC(C=8, class_weight="balanced", random_state=42, max_iter=5000)),
    ])


def evaluate(model, test):
    pred = model.predict(test["Resume_str"])
    return {
        "accuracy": round(float(accuracy_score(test["Category"], pred)), 4),
        "macro_f1": round(float(f1_score(test["Category"], pred, average="macro",
                                         zero_division=0)), 4),
    }
import joblib

from src.common import MODEL_PATH, clean_resume
from src.matcher import find_skills, match


def test_cleaning_removes_email_and_keeps_symbols():
    text = clean_resume("C++ and C# developer, a@b.com")
    assert "c++" in text and "c#" in text and "@" not in text


def test_skills():
    assert find_skills("Java and SQL") == {"java", "sql"}


def test_model_predicts():
    result = match(joblib.load(MODEL_PATH), "python developer sql git", "python sql")
    assert result["category"] and result["missing_skills"] == []
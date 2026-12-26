# Resume Screener and Job Matcher

An MLOps project by Ayesha Raza , COMSATS University Islamabad, Sahiwal Campus.

**Live app:** https://resume-screener-and-job-matcher-n2jzauzvwmtpt64tdamqqg.streamlit.app/

Upload a resume and paste a job description to get a match score, predicted job category, matched skills and missing skills.

## Pipeline

Data → cleaning → TF-IDF + Linear SVM → quality gate → saved model → app and API

GitHub Actions retrains when a CSV is pushed to `data/new/`, when `src/` changes, or when started by hand.

## Quality gate

A new model is accepted only if its macro F1 is at least 0.64 and no more than 0.005 below the live model. A rejected model is not saved.

## Results (497 test resumes, 24 categories)

Live model: **72.0% accuracy, 0.689 macro F1**, trained on 1,984 resumes.

| Retraining run | Macro F1 | Required | Result |
|---|---|---|---|
| Good batch (200 held-back resumes) | 0.689 | 0.671 | Accepted |
| Bad batch (800, shuffled labels) | 0.668 | 0.684 | Rejected |

## Folders

| Folder | Contents |
|---|---|
| `src/` | Data preparation, training, gate and matching |
| `app/` | Streamlit app |
| `api/` | FastAPI endpoint `/match` |
| `tests/` | Automated tests |
| `notebooks/` | Data exploration and model comparison |
| `data/` | Training, test, demo, accepted and rejected data |
| `models/` | Live model and its scores |
| `reports/` | Model comparison and run log |

## Run locally (Python 3.12 or newer)

```
pip install -r requirements.txt pytest
python -m pytest
python -m streamlit run app/streamlit_app.py
python -m uvicorn api.main:app
```

The trained model and prepared data are included in the repository.

## Limitations

- Accuracy is moderate.
- A small number of wrong labels could pass the gate.
- The same test set is used for every decision.
- Skills come from a hand-written list.
- No live monitoring or data drift detection yet.
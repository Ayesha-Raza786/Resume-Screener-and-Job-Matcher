import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.common import MODEL_PATH
from src.matcher import match

app = FastAPI(title="Resume Screener API")
model = joblib.load(MODEL_PATH)


class Request(BaseModel):
    resume: str = Field(min_length=1)
    job_description: str = Field(min_length=1)


@app.post("/match")
def match_resume(request: Request):
    return match(model, request.resume, request.job_description)
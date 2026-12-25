"""Resume and job description matching with skill gap."""
import re

from sklearn.metrics.pairwise import cosine_similarity

from src.common import clean_resume

SKILLS = """python|java|javascript|c++|c#|sql|git|docker|kubernetes|aws|azure|linux
machine learning|deep learning|data analysis|data structures|object-oriented|rest api
html|css|react|excel|power bi|tableau|accounting|budgeting|forecasting|auditing
financial reporting|financial modeling|risk assessment|recruitment|onboarding|payroll
employee relations|performance management|talent acquisition|communication|leadership
project management|customer service|sales|marketing|seo|social media|content creation
market research|photoshop|illustrator|typography|branding|autocad|teaching""".replace("\n", "|").split("|")


def find_skills(text):
    text = clean_resume(text)
    text = re.sub(r"\b(mysql|postgresql|sqlite)\b", "sql", text)
    return {s for s in SKILLS
            if re.search(rf"(?<![a-z0-9]){re.escape(s)}s?(?![a-z0-9+#])", text)}


def match(model, resume, job):
    vectors = model.named_steps["tfidf"].transform([resume, job])
    wanted, have = find_skills(job), find_skills(resume)
    similarity = float(cosine_similarity(vectors[0], vectors[1])[0, 0])
    coverage = len(wanted & have) / len(wanted) if wanted else None
    score = similarity if coverage is None else 0.4 * similarity + 0.6 * coverage
    return {"category": str(model.predict([resume])[0]),
            "match_score": round(score * 100, 1),
            "matched_skills": sorted(wanted & have),
            "missing_skills": sorted(wanted - have)}
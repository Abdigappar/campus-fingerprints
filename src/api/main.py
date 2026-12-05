"""Campus Fingerprints API - GROUP-level results only, never individual.

POST /predict  takes a group of at least 10 students' activity summaries and
               returns how many fall into each behaviour profile and what share
               of the group the early-warning model would flag.
               Cells with fewer than 5 students are suppressed ("<5").
GET  /health   says whether the models are loaded.

Run locally:  uvicorn src.api.main:app --reload    then open http://127.0.0.1:8000/docs
"""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, model_validator

from src.config import ACTIVITY_FEATURES, MODELS_DIR
from src.features import to_model_frame

MIN_GROUP = 10      # refuse smaller groups: too close to individual results
MIN_CELL = 5        # suppress any reported cell smaller than this
DISCLAIMER = ("Group-level statistics for planning support services. Not a judgement "
              "about any individual student. Do not use for grading or admission.")


class StudentActivity(BaseModel):
    """Activity of one student in the first 60 days. No names, no IDs."""
    clicks: Annotated[int, Field(ge=0, le=100_000)]
    active_days: Annotated[int, Field(ge=0, le=60)]
    first_active_day: Annotated[int, Field(ge=0, le=60, description="60 = never logged in")]
    forum_share: Annotated[float, Field(ge=0, le=1)]
    quiz_share: Annotated[float, Field(ge=0, le=1)]
    content_share: Annotated[float, Field(ge=0, le=1)]
    early_score: Annotated[float, Field(ge=0, le=100)]
    n_early_submissions: Annotated[int, Field(ge=0, le=50)]
    num_of_prev_attempts: Annotated[int, Field(ge=0, le=10)]
    studied_credits: Annotated[int, Field(ge=0, le=700)]

    @model_validator(mode="after")
    def consistent(self):
        if self.forum_share + self.quiz_share + self.content_share > 1.0001:
            raise ValueError("forum_share + quiz_share + content_share must be <= 1")
        if self.clicks > 0 and self.active_days == 0:
            raise ValueError("clicks > 0 needs active_days >= 1")
        if self.clicks == 0 and self.active_days > 0:
            raise ValueError("active_days > 0 needs clicks > 0")
        return self


class GroupRequest(BaseModel):
    students: Annotated[list[StudentActivity], Field(min_length=MIN_GROUP, max_length=10_000)]


class ProfileStat(BaseModel):
    profile: str
    n_students: int | str
    share_of_group: float | None
    share_flagged_at_risk: float | None


class GroupResponse(BaseModel):
    model_version: str
    n_students: int
    share_flagged_at_risk: float
    profiles: list[ProfileStat]
    disclaimer: str


def load_models(models_dir: Path = MODELS_DIR) -> dict:
    risk = joblib.load(models_dir / "at_risk_model.joblib")
    clus = joblib.load(models_dir / "clusterer.joblib")
    return {"risk": risk, "clus": clus}


MODELS: dict = {}


@asynccontextmanager
async def lifespan(_app):
    MODELS.update(load_models())   # load once when the server starts
    yield


app = FastAPI(title="Campus Fingerprints", version="1.0.0", lifespan=lifespan,
              description="Group-level student activity profiles (OULAD).")


def _models() -> dict:
    if not MODELS:
        MODELS.update(load_models())
    return MODELS


@app.get("/health")
def health():
    try:
        m = _models()
        return {"status": "ok", "model_version": m["risk"]["version"], "models_loaded": True}
    except Exception as exc:  # pragma: no cover - only when files are missing
        return {"status": "error", "models_loaded": False, "detail": str(exc)}


@app.post("/predict", response_model=GroupResponse)
def predict(req: GroupRequest) -> GroupResponse:
    m = _models()
    risk, clus = m["risk"], m["clus"]
    X = to_model_frame([s.model_dump() for s in req.students])

    flagged = risk["model"].predict_proba(X[risk["features"]])[:, 1] >= risk["threshold"]
    labels = clus["kmeans"].predict(clus["scaler"].transform(X[ACTIVITY_FEATURES]))
    n = len(X)

    profiles = []
    for c, name in sorted(clus["names"].items()):
        mask = labels == c
        k = int(mask.sum())
        if k == 0:
            profiles.append(ProfileStat(profile=name, n_students=0, share_of_group=0.0,
                                        share_flagged_at_risk=None))
        elif k < MIN_CELL:
            profiles.append(ProfileStat(profile=name, n_students=f"<{MIN_CELL}",
                                        share_of_group=None, share_flagged_at_risk=None))
        else:
            profiles.append(ProfileStat(profile=name, n_students=k,
                                        share_of_group=round(k / n, 3),
                                        share_flagged_at_risk=round(float(flagged[mask].mean()), 3)))
    return GroupResponse(model_version=risk["version"], n_students=n,
                         share_flagged_at_risk=round(float(flagged.mean()), 3),
                         profiles=profiles, disclaimer=DISCLAIMER)

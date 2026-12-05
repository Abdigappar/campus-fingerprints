"""API tests: health, validation, and the group-level privacy rules."""
import random

import pytest
from fastapi.testclient import TestClient

from src.api.main import MIN_CELL, MIN_GROUP, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def student(**over):
    s = {"clicks": 400, "active_days": 25, "first_active_day": 1, "forum_share": 0.2,
         "quiz_share": 0.1, "content_share": 0.5, "early_score": 75.0,
         "n_early_submissions": 2, "num_of_prev_attempts": 0, "studied_credits": 60}
    s.update(over)
    return s


def random_group(n, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        days = rng.randint(0, 60)
        clicks = 0 if days == 0 else rng.randint(days, days * 40)
        f, q = rng.uniform(0, 0.4), rng.uniform(0, 0.3)
        out.append(student(clicks=clicks, active_days=days,
                           first_active_day=60 if days == 0 else rng.randint(0, 60 - days),
                           forum_share=0 if days == 0 else f, quiz_share=0 if days == 0 else q,
                           content_share=0 if days == 0 else rng.uniform(0, 1 - f - q),
                           early_score=rng.uniform(0, 100)))
    return out


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["models_loaded"] is True


def test_predict_returns_group_level_only(client):
    r = client.post("/predict", json={"students": random_group(200)})
    assert r.status_code == 200
    body = r.json()
    assert body["n_students"] == 200
    assert 0 <= body["share_flagged_at_risk"] <= 1
    # no per-student output anywhere in the response
    assert set(body) == {"model_version", "n_students", "share_flagged_at_risk",
                         "profiles", "disclaimer"}
    assert len(body["profiles"]) == 5
    counted = sum(p["n_students"] for p in body["profiles"] if isinstance(p["n_students"], int))
    assert counted <= 200


def test_group_too_small_is_rejected(client):
    r = client.post("/predict", json={"students": [student()] * (MIN_GROUP - 1)})
    assert r.status_code == 422


def test_share_out_of_range_is_rejected(client):
    group = [student()] * MIN_GROUP
    group[3] = student(forum_share=1.5)
    assert client.post("/predict", json={"students": group}).status_code == 422


def test_inconsistent_record_is_rejected(client):
    group = [student()] * MIN_GROUP
    group[0] = student(clicks=100, active_days=0)
    assert client.post("/predict", json={"students": group}).status_code == 422


def test_shares_must_sum_to_at_most_one(client):
    group = [student()] * MIN_GROUP
    group[0] = student(forum_share=0.6, quiz_share=0.3, content_share=0.3)
    assert client.post("/predict", json={"students": group}).status_code == 422


def test_small_cells_are_suppressed(client):
    # 10 identical active students + 2 who never logged in -> the "ghost" cell has 2 < 5
    ghosts = [student(clicks=0, active_days=0, first_active_day=60, forum_share=0,
                      quiz_share=0, content_share=0, early_score=0, n_early_submissions=0)] * 2
    body = client.post("/predict", json={"students": [student()] * 10 + ghosts}).json()
    ghost = [p for p in body["profiles"] if p["profile"].startswith("Ghost")][0]
    assert ghost["n_students"] == f"<{MIN_CELL}"
    assert ghost["share_flagged_at_risk"] is None

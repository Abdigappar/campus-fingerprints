---
title: Campus Fingerprints API
emoji: 🎓
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 8000
base_path: /docs
pinned: false
short_description: Group-level student activity profiles (OULAD), never individual
---

# Campus Fingerprints API

ML II final project (RK2), variant 8. FastAPI service that takes a group of **at least 10 students**
(first-60-days activity, public anonymised OULAD features) and returns **group-level** behaviour profiles
and the share flagged at-risk. Profiles with fewer than 5 students are suppressed. No individual results.

- `GET /health`: service status
- `POST /predict`: group report; try it in the `/docs` page with the example request from the repository
  (`docs/example_request.json`)

Code, report, Model Card and tests: https://github.com/Abdigappar/campus-fingerprints

Not for grading, admission or any decision about an individual student.

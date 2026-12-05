"""Step 0: get OULAD and turn it into one row per student-course.

Data source
-----------
Open University Learning Analytics Dataset (Kuzilek et al., 2017, CC-BY 4.0).
* Official download: https://analyse.kmi.open.ac.uk/open-dataset
  -> unzip the CSV files into data/raw/ and this script will use them.
* If the CSVs are not there, the script downloads an exact copy of the same
  tables (saved as .RData) from a pinned commit of github.com/ehoward1/oulad_data.

Run:  python -m src.data
"""
import urllib.request

import numpy as np
import pandas as pd

from src.config import FEATURES_CSV, RAW_DIR, WINDOW_DAYS

MIRROR = ("https://raw.githubusercontent.com/ehoward1/oulad_data/"
          "d451a05599dfa66223197a917f4ca84d1849b3a2/{name}.RData")
TABLES = ["studentInfo", "studentRegistration", "studentVle", "vle",
          "studentAssessment", "assessments"]

FORUM = {"forumng"}
QUIZ = {"quiz", "externalquiz", "questionnaire"}
HOMEPAGE = {"homepage"}  # everything else counts as "content"


def load_table(name: str) -> pd.DataFrame:
    """Read one OULAD table: official CSV if present, otherwise the mirror."""
    csv = RAW_DIR / f"{name}.csv"
    if csv.exists():
        return pd.read_csv(csv, na_values=["?", ""])
    rdata = RAW_DIR / f"{name}.RData"
    if not rdata.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(MIRROR.format(name=name), rdata)
    import pyreadr  # only needed for the mirror
    df = next(iter(pyreadr.read_r(str(rdata)).values()))
    df = df.replace("?", np.nan)
    for col in df.columns:  # numbers stored as text in some tables
        if df[col].dtype == object:
            conv = pd.to_numeric(df[col], errors="coerce")
            if conv.notna().sum() >= 0.9 * df[col].notna().sum():
                df[col] = conv
    return df


def build_features() -> pd.DataFrame:
    keys = ["code_module", "code_presentation", "id_student"]
    info = load_table("studentInfo")
    reg = load_table("studentRegistration")
    sv = load_table("studentVle")
    vle = load_table("vle")
    sa = load_table("studentAssessment")
    ass = load_table("assessments")

    # Keep students who were still registered when the course started.
    reg["date_unregistration"] = pd.to_numeric(reg["date_unregistration"], errors="coerce")
    started = reg[~(reg["date_unregistration"] <= 0)][keys]
    df = info.merge(started, on=keys)

    # ---- clicks in the first WINDOW_DAYS days -------------------------------
    sv = sv[(sv["date"] >= 0) & (sv["date"] < WINDOW_DAYS)]
    sv = sv.merge(vle[["id_site", "activity_type"]], on="id_site", how="left")
    at = sv["activity_type"].astype(str)
    sv["kind"] = np.select([at.isin(FORUM), at.isin(QUIZ), at.isin(HOMEPAGE)],
                           ["forum", "quiz", "homepage"], "content")

    g = sv.groupby(keys)
    act = pd.DataFrame({
        "clicks": g["sum_click"].sum(),
        "active_days": g["date"].nunique(),
        "first_active_day": g["date"].min(),
    })
    by_kind = sv.pivot_table(index=keys, columns="kind", values="sum_click",
                             aggfunc="sum", fill_value=0)
    act = act.join(by_kind).reset_index()
    df = df.merge(act, on=keys, how="left")

    df["clicks"] = df["clicks"].fillna(0)
    df["active_days"] = df["active_days"].fillna(0)
    df["first_active_day"] = df["first_active_day"].fillna(WINDOW_DAYS)
    for k in ["forum", "quiz", "content", "homepage"]:
        df[k] = df.get(k, 0)
        df[k] = df[k].fillna(0)
    safe = df["clicks"].replace(0, np.nan)
    df["forum_share"] = (df["forum"] / safe).fillna(0)
    df["quiz_share"] = (df["quiz"] / safe).fillna(0)
    df["content_share"] = (df["content"] / safe).fillna(0)
    df["log_clicks"] = np.log1p(df["clicks"])
    per_day = df["clicks"] / df["active_days"].replace(0, np.nan)
    df["log_clicks_per_day"] = np.log1p(per_day.fillna(0))

    # ---- assessments handed in before WINDOW_DAYS ---------------------------
    sa = sa.merge(ass[["id_assessment", "code_module", "code_presentation",
                       "assessment_type"]], on="id_assessment")
    sa = sa[(sa["assessment_type"] != "Exam") & (sa["date_submitted"] < WINDOW_DAYS)]
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    early = sa.groupby(keys).agg(early_score=("score", "mean"),
                                 n_early_submissions=("id_assessment", "count")).reset_index()
    df = df.merge(early, on=keys, how="left")
    df["early_score"] = df["early_score"].fillna(0)
    df["n_early_submissions"] = df["n_early_submissions"].fillna(0)

    # ---- target and sensitive helpers --------------------------------------
    df["at_risk"] = df["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    df["imd_band"] = df["imd_band"].fillna("unknown").replace({"10-20": "10-20%"})
    df["deprived"] = df["imd_band"].isin(["0-10%", "10-20%", "20-30%"]).map(
        {True: "most deprived 30%", False: "other"})
    df.loc[df["imd_band"] == "unknown", "deprived"] = "unknown"
    df["year"] = df["code_presentation"].str[:4].astype(int)

    cols = (keys + ["year", "gender", "region", "highest_education", "imd_band",
                    "deprived", "age_band", "disability", "num_of_prev_attempts",
                    "studied_credits", "final_result", "at_risk", "clicks",
                    "log_clicks", "active_days", "log_clicks_per_day",
                    "first_active_day", "forum_share", "quiz_share", "content_share",
                    "early_score", "n_early_submissions"])
    return df[cols]


if __name__ == "__main__":
    feats = build_features()
    feats.to_csv(FEATURES_CSV, index=False)
    print(feats.shape)
    print(feats.describe().T.round(2))
    print(feats["at_risk"].mean().round(3), "share at risk")

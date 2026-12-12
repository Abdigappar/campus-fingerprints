"""Campus Fingerprints dashboard: group-level results only, never individual.

The group report calls the same `predict` function as the FastAPI service, so the privacy
rules are identical: at least 10 students per request, profiles with fewer than 5 students
are suppressed, nothing is reported per student.

Run locally:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api.main import MIN_CELL, MIN_GROUP, GroupRequest, StudentActivity, predict  # noqa: E402

FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
COLUMNS = list(StudentActivity.model_fields)

st.set_page_config(page_title="Campus Fingerprints", page_icon="🎓", layout="wide")
st.title("Campus Fingerprints")
st.caption("ML II final project (RK2), variant 8 · public anonymised OULAD data · "
           "[code, report and Model Card on GitHub](https://github.com/Abdigappar/campus-fingerprints)")
st.info("**Thesis:** labelling a student as at-risk can create the risk it predicts. "
        "This dashboard therefore reports **groups only**: never a single student.")


def show_group_report(group: pd.DataFrame) -> None:
    """Validate the group like the API does and show the group-level report.

    Returns early instead of calling st.stop(), which would also blank the other tabs.
    """
    try:
        req = GroupRequest(students=group.to_dict(orient="records"))
    except ValidationError as exc:
        st.error(f"Request refused ({exc.error_count()} problem(s)). The same request to the API "
                 "would get HTTP 422.")
        st.json([{"where": e["loc"], "problem": e["msg"]} for e in exc.errors()][:10])
        return
    res = predict(req)
    c1, c2 = st.columns(2)
    c1.metric("Students in the group", res.n_students)
    c2.metric("Share flagged at-risk by the early-warning model", f"{res.share_flagged_at_risk:.1%}")
    table = pd.DataFrame([p.model_dump() for p in res.profiles]).rename(columns={
        "profile": "Profile", "n_students": "Students", "share_of_group": "Share of group",
        "share_flagged_at_risk": "Share flagged at-risk"})
    table["Students"] = table["Students"].astype(str)
    st.dataframe(table, hide_index=True, width="stretch")
    shown = table.dropna(subset=["Share of group"]).set_index("Profile")["Share of group"]
    if len(shown):
        st.bar_chart(shown, horizontal=True)
    st.caption(f"Profiles with fewer than {MIN_CELL} students are shown as \"<{MIN_CELL}\". "
               f"Model version {res.model_version}. {res.disclaimer}")


tab_report, tab_findings, tab_about = st.tabs(["Group report", "Project findings", "Privacy rules"])

# ---------------------------------------------------------------- group report
with tab_report:
    st.subheader("Behaviour profiles of a group")
    st.write(f"Give activity summaries (first 60 days) for **at least {MIN_GROUP} students**: no names, "
             "no IDs. Start from the example group of 30 real OULAD students, edit it, or upload a CSV "
             f"with the columns `{', '.join(COLUMNS)}`.")

    example = pd.DataFrame(json.loads((ROOT / "docs" / "example_request.json").read_text())["students"])
    upload = st.file_uploader("CSV with one row per student (optional)", type="csv")
    group = pd.read_csv(upload) if upload else example
    missing = [c for c in COLUMNS if c not in group.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
    else:
        group = st.data_editor(group[COLUMNS], num_rows="dynamic", width="stretch", height=260)
        if st.button("Build group report", type="primary"):
            show_group_report(group)

# ---------------------------------------------------------------- findings
with tab_findings:
    s1 = json.loads((RES / "stage1.json").read_text())
    st.subheader("Stage 1: five behaviour profiles")
    st.write(f"K-Means with k = {s1['k']} (chosen by silhouette, Davies-Bouldin and Calinski-Harabasz). "
             f"Silhouette {s1['silhouette_real']:.2f} on real data vs {s1['null_silhouette']}"
             " on a structure-free null model: good-looking clusters alone prove nothing.")
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "s1_cluster_profiles.png"), caption="What each profile does")
    c2.image(str(FIG / "s1_atrisk_by_cluster.png"), caption="Fail / withdraw rate per profile")
    c1.image(str(FIG / "s1_null_model.png"), caption="The trap: a null model also gives 'clusters'")
    c2.image(str(FIG / "s1_pca_tsne.png"), caption="PCA and t-SNE views")

    st.subheader("Stage 2: synthetic students (VAE and WGAN-GP)")
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "s2_real_vs_synthetic.png"), caption="Real vs synthetic distributions")
    c2.image(str(FIG / "s2_mode_collapse.png"), caption="Mode-collapse test")

    st.subheader("Stage 3: who gets the at-risk label?")
    c1, c2 = st.columns(2)
    c1.image(str(FIG / "s3_fairness_metrics.png"), caption="Fairness metrics with 95% bootstrap CI")
    c2.image(str(FIG / "s3_tradeoff_curve.png"), caption="Accuracy vs fairness trade-off")
    c1.image(str(FIG / "s3_feedback_loop.png"), caption="Simulated feedback loop (the thesis)")
    c2.image(str(FIG / "s4_drift_psi.png"), caption="Stage 4: drift monitoring with PSI")

# ---------------------------------------------------------------- privacy
with tab_about:
    st.markdown(f"""
* A request must contain **at least {MIN_GROUP} students**; smaller groups are refused.
* There is **no per-student output**: only counts and shares per profile.
* Any profile with **fewer than {MIN_CELL} students is suppressed** (`"<{MIN_CELL}"`).
* No names or IDs are accepted; every field is range-checked (same Pydantic rules as the API).
* Nothing you enter is stored.
* Not for grading, admission or any decision about an individual student.
""")

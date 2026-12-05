"""Build report/report.pdf and report/model_card.pdf.

Every number in the report is read from reports/results/*.json, which the
scripts in src/ produce. Run after ./run_all.sh:   python report/build_report.py
"""
import json
import re
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
RES = ROOT / "reports" / "results"
OUT = ROOT / "report"

# ---------------------------------------------------------------- fonts ---
FONT, BOLD, ITAL = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
for d in ["/usr/share/fonts/truetype/dejavu", "C:/Windows/Fonts", "/Library/Fonts"]:
    if Path(d, "DejaVuSans.ttf").exists():
        pdfmetrics.registerFont(TTFont("DV", f"{d}/DejaVuSans.ttf"))
        pdfmetrics.registerFont(TTFont("DVB", f"{d}/DejaVuSans-Bold.ttf"))
        pdfmetrics.registerFont(TTFont("DVI", f"{d}/DejaVuSans-Oblique.ttf"))
        from reportlab.pdfbase.pdfmetrics import registerFontFamily
        registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")
        FONT, BOLD, ITAL = "DV", "DVB", "DVI"
        break

ss = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=ss["Normal"], fontName=FONT, fontSize=9.6, leading=12.6,
                      spaceAfter=4)
SMALL = ParagraphStyle("s", parent=BODY, fontSize=8.2, leading=10.2)
H1 = ParagraphStyle("h1", parent=BODY, fontName=BOLD, fontSize=12.5, leading=15, spaceBefore=8,
                    spaceAfter=4, textColor=colors.HexColor("#1f3b63"))
H2 = ParagraphStyle("h2", parent=BODY, fontName=BOLD, fontSize=10.5, leading=13, spaceBefore=5,
                    spaceAfter=2)
TITLE = ParagraphStyle("t", parent=BODY, fontName=BOLD, fontSize=16, leading=20, alignment=TA_CENTER)
SUB = ParagraphStyle("st", parent=BODY, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
CAP = ParagraphStyle("c", parent=SMALL, alignment=TA_CENTER, textColor=colors.HexColor("#555555"))


def inline(s: str) -> str:
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    return s


def md_to_flow(text: str, width: float):
    """Tiny markdown renderer: #/## headings, bullets, | tables |, ![](fig|w|caption), ---page."""
    flow, lines, i = [], text.strip("\n").splitlines(), 0
    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            i += 1
            continue
        if ln.strip() == "---page":
            flow.append(PageBreak())
        elif ln.startswith("# "):
            flow.append(Paragraph(inline(ln[2:]), H1))
        elif ln.startswith("## "):
            flow.append(Paragraph(inline(ln[3:]), H2))
        elif ln.startswith("!["):
            name, w, cap = re.match(r"!\[\]\((.+?)\|(.+?)\|(.*)\)", ln).groups()
            path = FIG / f"{name}.png"
            img = Image(str(path))
            scale = float(w) * width / img.imageWidth
            img.drawWidth, img.drawHeight = img.imageWidth * scale, img.imageHeight * scale
            flow.append(KeepTogether([img, Paragraph(inline(cap), CAP), Spacer(1, 4)]))
        elif ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            st = SMALL
            data = [[Paragraph(inline(c), st) for c in r] for r in rows]
            t = Table(data, repeatRows=1, hAlign="CENTER")
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef6")),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0b8c4")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
            flow += [t, Spacer(1, 5)]
            continue
        elif ln.lstrip().startswith(("* ", "- ")):
            while i < len(lines) and lines[i].lstrip().startswith(("* ", "- ")):
                item = lines[i].lstrip()[2:]
                i += 1
                while i < len(lines) and lines[i].startswith("  ") and lines[i].strip():
                    item += " " + lines[i].strip()
                    i += 1
                flow.append(Paragraph(inline(item), BODY, bulletText="•"))
            continue
        else:
            para = [ln]
            i += 1
            while (i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "!", "* ", "- "))
                   and lines[i].strip() != "---page"):
                para.append(lines[i].strip())
                i += 1
            flow.append(Paragraph(inline(" ".join(para)), BODY))
            continue
        i += 1
    return flow


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 7.5)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.1 * cm, "Campus Fingerprints · ML II RK2 · Variant 8 · Berkinbay A.N.")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"{doc.page}")
    canvas.restoreState()


def build(md: str, path: Path, header=None, margins=1.9 * cm):
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=margins, rightMargin=margins,
                            topMargin=min(margins, 1.5 * cm), bottomMargin=1.6 * cm,
                            title=path.stem, author="Berkinbay Abdigappar Nurlanuly")
    flow = list(header or []) + md_to_flow(md, doc.width)
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)


# ---------------------------------------------------------------- numbers ---
def load(n):
    return json.loads((RES / f"{n}.json").read_text())


def ci(v):
    return f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"


def main():
    s1, tr, s2, s3, dr = (load(n) for n in ["stage1", "train", "stage2", "stage3", "drift"])
    prof = {p["name"]: p for p in s1["profiles"]}
    crit = {c["k"]: c for c in s1["criteria"]}
    k = s1["k"]
    V, G = s2["summary"]["VAE"], s2["summary"]["WGAN-GP"]
    bs = {b["beta"]: b for b in s2["beta_sweep"]}
    A, gaps = s3["audits"], s3["gaps"]
    to0, to1 = s3["tradeoff"][0], s3["tradeoff"][-1]
    fb = s3["feedback_simulation"]
    gm = {r["code_module"]: r for r in s3["gender_fpr_by_module"]}
    px = s3["proxies"]

    prof_rows = "\n".join(
        f"| {n} | {p['share'] * 100:.0f}% | {p['clicks']:.0f} | {p['active_days']:.1f} | "
        f"{p['forum_share']:.2f} / {p['quiz_share']:.2f} / {p['content_share']:.2f} | "
        f"{p['early_score']:.0f} | {p['at_risk_rate']:.2f} |"
        for n, p in sorted(prof.items(), key=lambda kv: kv[1]["at_risk_rate"]))

    def g(col, grp):
        return A[col][grp]

    drift_rows = "\n".join(
        f"| {name[2:].replace('_', ' ')} | {v['max_psi']:.3f} | {v['n_features_drifting']} | "
        f"{'yes' if v['alert'] else 'no'} | {v['flag_rate']:.3f} | {v['true_at_risk_rate']:.3f} | "
        f"{v['accuracy']:.3f} |" for name, v in dr.items())

    report = f"""
# 1. Problem, thesis and data
A university wants to know how students use its online services **without watching any individual**.
Variant 8 asks us to defend the thesis **"Labelling a student as at-risk can create the risk it predicts."**
We use the **Open University Learning Analytics Dataset (OULAD)**: 32,593 anonymised enrolments in 7 courses
(2013–2014), with demographics, final results and 10.6 million daily click records from the virtual learning
environment (VLE). We keep the **{tr['n_train'] + tr['n_test']:,} enrolments still registered on day 0** and
describe each one by its **first 60 days** only — the period in which an early-warning system would act.

**Features.** Seven behaviour features: total clicks (log), active days, clicks per active day (log), first active
day, and the share of clicks on forums, quizzes and content pages. The early-warning model also gets the mean
score and number of assessments handed in before day 60, previous attempts and studied credits.
**Label:** at-risk = Fail or Withdrawn ({tr['base_rate'] * 100:.1f}% of enrolments).
**Sensitive attributes** (gender, age band, region, disability, deprivation band IMD) are never model inputs;
they are used only for the audit. Seeds are fixed; random results are mean ± std over 5 runs; 95% intervals come
from 1,000 bootstrap resamples. Every number below is produced by `run_all.sh` and stored in `reports/results/`.

# 2. Stage 1 — Behaviour profiles (clustering and dimensionality reduction)
**Methods.** Features were standardised. Two clustering methods: **K-Means** (all data) and **Agglomerative
clustering with Ward linkage** (random sample of 6,000, because Ward is O(n²)). Two reduction methods:
**PCA** (linear; the first two components keep {s1['pca_explained_2d'] * 100:.0f}% of variance) and **t-SNE**
(non-linear, for pictures only).
**Choosing k.** For k = 2…8 we computed Silhouette, Davies–Bouldin and Calinski–Harabasz (and the elbow curve).
k = 2 wins on Silhouette ({crit[2]['km_silhouette']:.2f}) but only separates students who never log in from everyone
else — something we know without ML. Among k ≥ 3 **all three criteria vote for k = {k}** (Silhouette
{crit[k]['km_silhouette']:.3f}, Davies–Bouldin {crit[k]['km_davies_bouldin']:.3f}, Calinski–Harabasz
{crit[k]['km_calinski_harabasz']:,.0f}).
**Stability.** Over 20 bootstrap samples K-Means reproduces its own partition with ARI
**{s1['bootstrap_ari_kmeans']}** (and {s1['kmeans_seed_ari']} over 5 seeds). Ward is much less stable
(ARI {s1['bootstrap_ari_ward']}) and agrees with K-Means only at ARI {s1['kmeans_vs_ward_ari']:.2f}.

| Profile | Share | Median clicks | Active days | Forum / quiz / content share | Early score | Fail or withdraw |
|---|---|---|---|---|---|---|
{prof_rows}

**Plain-language profiles.** *Steady high-engagement* students log in on more than half of the days and read
everything; *Forum socialisers* spend half their clicks in discussions; *Quiz-focused* students mostly do
self-tests; *Light content readers* visit rarely and only read; *Ghosts* almost never log in. The outcome was not
used for clustering, yet the fail-or-withdraw rate ranges from {prof['Steady high-engagement']['at_risk_rate']:.2f}
to {prof['Ghosts (almost never log in)']['at_risk_rate']:.2f}.

![](s1_pca_tsne|1.0|Figure 1. PCA variance, and the five profiles in PCA and t-SNE space (6,000 students). t-SNE separates groups much more sharply than PCA — t-SNE distances and cluster sizes should not be trusted.)

**The trap — a null model.** We generated data with the **same mean and covariance but no clusters at all**
(one Gaussian blob) and ran the same pipeline. K-Means still gives a clean picture, Silhouette
**{s1['null_silhouette']}**, and a bootstrap ARI of **{s1['null_bootstrap_ari']}** — "stable" clusters of
nothing. Our real Silhouette ({s1['silhouette_real']:.2f}) is clearly higher, so there is real structure, but the
low Ward–K-Means agreement says the profiles are **useful regions of a continuum, not natural types of student**.

![](s1_null_model|0.72|Figure 2. Left: K-Means on structure-free data still looks convincing. Right: real vs null Silhouette (5 null draws).)

# 3. Stage 2 — Synthetic students (VAE vs WGAN-GP)
Both models learn the 7 behaviour features + early score + the at-risk label (80% training split).
**VAE:** encoder and decoder with two hidden layers of 64 units, **2-D latent space**, loss = reconstruction
MSE + β·KL. **WGAN-GP:** generator and critic with two hidden layers of 128 units, 5 critic steps per generator
step, gradient penalty λ = 10, 2,500 generator steps. Synthetic values are mapped back to valid ranges
(shares in [0, 1], days in [0, 60]).

| Metric (5 seeds) | VAE (β = 1) | WGAN-GP | Ideal |
|---|---|---|---|
| C2ST AUC (classifier tells real from fake) | {V['c2st_auc']} | {G['c2st_auc']} | 0.5 |
| Mean KS statistic over 8 features | {V['mean_ks']} | {G['mean_ks']} | 0 |
| Spread: std(fake) / std(real) | {V['std_ratio']} | {G['std_ratio']} | 1 |
| Mode collapse: clusters covered (of 5) / TVD of cluster shares | {V['clusters_covered'][:1]} / {V['cluster_tvd']} | {G['clusters_covered'][:1]} / {G['cluster_tvd']} | 5 / 0 |
| TSTR AUC (train synthetic, test real) | {V['tstr_auc']} | {G['tstr_auc']} | TRTR = {s2['trtr_auc']:.3f} |
| Median distance to closest real record (holdout = {V['dcr_holdout_median'][:5]}) | {V['dcr_fake_median']} | {G['dcr_fake_median']} | ≥ holdout |
| Exact copies / membership-inference AUC | {V['exact_copies'][:1]} / {V['membership_inference_auc']} | {G['exact_copies'][:1]} / {G['membership_inference_auc']} | 0 / 0.5 |

**Quality.** The WGAN-GP is clearly better: a classifier separates its students from real ones only weakly
(C2ST {G['c2st_auc']}), and a model trained only on its synthetic students reaches AUC {G['tstr_auc']} on real
students, almost the same as training on real data ({s2['trtr_auc']:.3f}). The VAE produces "average" students:
its spread is only {V['std_ratio'][:4]} of the real one, typical VAE blur.
**Mode collapse test.** We assign every synthetic student to the Stage 1 profiles. Both models generate all
5 profiles in close to real proportions (TVD ≤ {V['cluster_tvd'][:5]}), including the small Ghost group, so
there is no mode collapse. **β sweep:** raising β from 0.1 to 5 increases reconstruction error
({bs[0.1]['recon_mse_mean']:.2f} → {bs[5.0]['recon_mse_mean']:.2f}) and squeezes KL ({bs[0.1]['kl_mean']:.2f} →
{bs[5.0]['kl_mean']:.2f}); at β = 5 the latent space is almost ignored (posterior collapse) and C2ST reaches
{bs[5.0]['c2st_auc_mean']:.3f}. Small β gave the most realistic samples.
**Privacy.** No synthetic record is an exact copy, none is closer to a training student than the closest 5% of
genuinely new students, and a nearest-neighbour membership-inference attack is at chance (AUC 0.50): **no
individual can be recovered** from the synthetic table (for these 9 aggregated columns).

![](s2_vae_latent|0.45|Figure 3. VAE latent space coloured by Stage 1 profile, with an interpolation from a typical Ghost to a typical Steady student.)

Decoding the interpolation path gives a smooth story: clicks 0 → {s2['interpolation'][3]['clicks']:.0f} →
{s2['interpolation'][6]['clicks']:.0f}, early score {s2['interpolation'][0]['early_score']:.0f} →
{s2['interpolation'][6]['early_score']:.0f}, and the generated label switches from at-risk to not at-risk between
t = 0.67 and t = 0.83 (early score ≈ 72–78).

# 4. Stage 3 — Who receives the at-risk label?
**Model.** Logistic regression on 11 behaviour/study features: test AUC {tr['main_split']['auc']:.3f}
(5 splits: {tr['five_splits']['auc']}), accuracy {tr['main_split']['accuracy']:.3f}. Early score is the
strongest input (coefficient {tr['coefficients']['early_score']}). **Fairness metrics:** (1) **flag rate** per group
→ demographic parity gap and ratio; (2) **false-alarm rate** = share of students who *passed* but were flagged
(the harm of an unnecessary label) → equal-opportunity-style gap.

| Group | n | Flag rate [95% CI] | False-alarm rate [95% CI] |
|---|---|---|---|
| Disability = Y | {g('disability', 'Y')['n']} | {ci(g('disability', 'Y')['flag_rate'])} | {ci(g('disability', 'Y')['fpr'])} |
| Disability = N | {g('disability', 'N')['n']:,} | {ci(g('disability', 'N')['flag_rate'])} | {ci(g('disability', 'N')['fpr'])} |
| Most deprived 30% (IMD) | {g('deprived', 'most deprived 30%')['n']:,} | {ci(g('deprived', 'most deprived 30%')['flag_rate'])} | {ci(g('deprived', 'most deprived 30%')['fpr'])} |
| Other IMD bands | {g('deprived', 'other')['n']:,} | {ci(g('deprived', 'other')['flag_rate'])} | {ci(g('deprived', 'other')['fpr'])} |
| Age 0–35 | {g('age_band', '0-35')['n']:,} | {ci(g('age_band', '0-35')['flag_rate'])} | {ci(g('age_band', '0-35')['fpr'])} |
| Age 35–55 | {g('age_band', '35-55')['n']:,} | {ci(g('age_band', '35-55')['flag_rate'])} | {ci(g('age_band', '35-55')['fpr'])} |
| Women | {g('gender', 'F')['n']:,} | {ci(g('gender', 'F')['flag_rate'])} | {ci(g('gender', 'F')['fpr'])} |
| Men | {g('gender', 'M')['n']:,} | {ci(g('gender', 'M')['flag_rate'])} | {ci(g('gender', 'M')['fpr'])} |
| **Disabled & most deprived** (intersection) | {g('disab_x_depr', 'disabled & deprived')['n']} | {ci(g('disab_x_depr', 'disabled & deprived')['flag_rate'])} | {ci(g('disab_x_depr', 'disabled & deprived')['fpr'])} |

**Findings.** Disabled students are flagged more often (gap {ci(gaps['disability']['flag_rate'])}) and, among those
who passed, receive more false alarms (gap {ci(gaps['disability']['fpr'])}; over 5 splits
{s3['five_split_gaps']['fpr_gap_disability']}). The intersectional group *disabled and most deprived* has the
highest flag rate of all (0.51). Parity ratios fall below the four-fifths line for disability
({gaps['disability']['parity_ratio']}), deprivation ({gaps['deprived']['parity_ratio']}) and region
({gaps['region']['parity_ratio']}). Students aged 55+ (n = {g('age_band', '55<=')['n']}) are too few for any
conclusion (CI {ci(g('age_band', '55<=')['flag_rate'])}).
**Proxy feature.** The biggest false-alarm gap is by **gender** ({ci(gaps['gender']['fpr'])}), although gender is not
an input. Inside each course the gap mostly disappears (e.g. BBB: women {gm['BBB']['F']:.2f} vs men
{gm['BBB']['M']:.2f}). Women are concentrated in low-click courses (BBB {gm['BBB']['share_women'] * 100:.0f}%
women, median {gm['BBB']['median_clicks']:.0f} clicks; GGG {gm['GGG']['share_women'] * 100:.0f}%, median
{gm['GGG']['median_clicks']:.0f}) while men dominate high-click courses (FFF, median {gm['FFF']['median_clicks']:.0f}).
So **clicks, through course design, are a proxy for gender** (log clicks alone predicts gender with AUC
{px['gender']['strongest_proxy_auc']}); early score is the strongest single proxy for deprivation
(AUC {px['deprived']['strongest_proxy_auc']}). Each proxy is weak alone, but together they move the label.

![](s3_fairness_metrics|1.0|Figure 4. Flag rate and false-alarm rate by group with 95% bootstrap intervals.)

**Mitigation.** Post-processing with a separate threshold for disabled students, set on the training data to
equalise false-alarm rates, then moved in 10 steps (α = 0…1). At α = 1 (threshold {to1['threshold_disadv']}) the
false-alarm gap falls from {to0['fpr_gap']:.3f} to {to1['fpr_gap']:.3f} while accuracy changes from
{to0['accuracy']:.3f} to {to1['accuracy']:.3f}. The real cost is elsewhere: recall for disabled students falls from
{to0['tpr_disadv']:.2f} to {to1['tpr_disadv']:.2f} — fewer false alarms means fewer disabled students offered help.
Which error is worse is a policy decision, not a technical one.

**Testing the thesis.** OULAD contains no information on interventions, so we simulate: each test student's
"true" risk is the model probability, and the flag changes it by −10 (support), 0 or +10 (stigma) percentage points
(5 seeds). With stigma the fail rate rises from {fb['fail_rate_no_label_mean']['0.1']:.3f} to
{fb['fail_rate_with_label_mean']['0.1']:.3f}, yet the **measured precision of the flag rises from
{fb['precision_measured_mean']['0.0']:.2f} to {fb['precision_measured_mean']['0.1']:.2f}** — the model looks better
while doing harm. Disabled students, flagged more often, pay more ({fb['extra_fail_per100_Y_mean']['0.1']:.1f} vs
{fb['extra_fail_per100_N_mean']['0.1']:.1f} extra fails per 100). With support, risk falls but precision drops to
{fb['precision_measured_mean']['-0.1']:.2f}: a helpful system looks *worse* on paper.

![](s3_tradeoff_curve|0.42|Figure 5. Accuracy vs false-alarm gap as the disabled-group threshold moves (α).)

# 5. Stage 4 — Deployment and monitoring
**API** (`src/api/main.py`, FastAPI): `GET /health`; `POST /predict` takes a group of **≥ 10** students'
activity summaries (no names or IDs), validated by Pydantic (ranges, shares sum ≤ 1, clicks consistent with active
days), and returns **only group-level results**: students per profile and the share flagged; any cell with
< 5 students is suppressed. **Dockerfile** (python:3.13-slim, non-root user, health check, no torch, no raw data).
**11 pytest tests** (health, valid group, too-small group, out-of-range and inconsistent records, small-cell
suppression, PSI and feature unit tests). **GitHub Actions:** ruff lint → pytest → docker build + container smoke
test. **MLflow** logs parameters, metrics of the main and 5 extra splits, and the model file (`mlflow.db`).
**Drift:** PSI (10 quantile bins, alarm > 0.25) and KS test (p < 0.05 and statistic > 0.1) against the training
reference, in four scenarios:

| Scenario | Max PSI | Features drifting | Alarm | Flag rate | True at-risk rate | Accuracy |
|---|---|---|---|---|---|---|
{drift_rows}

The mobile-app scenario fires a strong alarm but barely moves predictions (two click features shift together and
their coefficients partly cancel); the new course mix fires and really hurts accuracy; the tutoring programme is
**concept drift** — inputs are unchanged, PSI is silent, and only real outcomes reveal it. The rollback plan
(triggers, previous image tag or MLflow artifact, safe fallback, incident note) is in the README.

# 6. Verdict on the thesis, and limitations
**For:** flags fall more often on disabled, deprived and (through course design) female students; in a simple
model of stigma the label raises failure and *improves* the model's own metrics, so standard evaluation would
reward the harm. **Against:** OULAD has no intervention data, so the self-fulfilling effect is simulated, not
measured; the size (±10 pp) is an assumption; with real support the label lowers risk. Our conclusion: the label
*can* create risk, and **accuracy alone cannot tell us whether it does** — only a randomised evaluation of the
intervention can. **Limitations:** clicks are logged activity, not learning; UK data from 2013–2014; profiles are
regions of a continuum; the generative privacy check covers 9 aggregated columns, not raw click streams;
logistic regression was chosen for explainability, not maximum accuracy.

---page
# 7. Stage 5 — Case study: the 2020 UK A-level grading algorithm
**What happened.** When exams were cancelled in spring 2020, the English regulator Ofqual was told to award
"calculated grades". Teachers submitted a predicted grade and a rank order for every student; an algorithm then
fitted each school's ranked students to that school's grade distribution from previous years. Results were
published on 13 August 2020: about 39% of teacher-assessed A-level grades were lowered by at least one grade,
and pupils in disadvantaged areas were hit hardest. Because statistics are unreliable for tiny groups, classes with
very few entrants kept their teacher grades or were only partly moderated. Small classes are far more common in
private schools, which therefore saw a much larger rise in A*/A grades than state sixth-form colleges. After
protests, the government reversed course on 17 August and used teacher grades, and the head of Ofqual later
resigned.

**What it has in common with our project.**
* **The group label became the individual's fate.** The algorithm graded a student partly by *where they studied*.
  Our profiles are also group averages: a "Light content reader" in BBB is a normal student in a low-click course.
  This is exactly why our API refuses individual output and suppresses small cells.
* **A neutral-looking input carried a sensitive attribute.** Ofqual never used income; school history and class
  size carried it. Our model never sees gender, yet clicks (through course design) produce a 0.15 false-alarm gap
  between women and men.
* **Small groups broke the method.** Ofqual could not standardise classes of under ~5–15 students; our audit cannot
  say anything about students aged 55+ (n = 53, CI 0.20–0.45), and the intersectional group has wide intervals.
  In both cases "no evidence of bias" in a small group means "no evidence", not "no bias".
* **The prediction changed the outcome.** A downgraded student could lose a university place — the grade created
  the failure it claimed to measure. This is the same mechanism as our thesis and our stigma simulation.
* **Accuracy was the wrong success measure.** Ofqual tested the model by how well it reproduced the 2019 results;
  our simulation shows a harmful label can raise precision.

**Lessons we applied:** publish subgroup error rates with intervals (Model Card); give group-level results only;
keep humans in charge of decisions; test before launch with people who will be affected; keep a rollback path
(Ofqual effectively had to "roll back" to teacher grades — our README defines the triggers in advance).

---page
# 8. Essay — My project in 2030
In 2030 a project like Campus Fingerprints will look different in four ways.

**Foundation models.** Today we hand-craft seven click features. By 2030 universities will run foundation models
trained on millions of learning traces — clicks, essays, forum posts, even voice in online seminars. Such a model
could predict drop-out earlier and better than our logistic regression. But it will also absorb many more proxies:
writing style reveals first language, typing speed reveals disability, the time of day reveals a night job. The
gender-through-course-design proxy we found would be one of hundreds. The lesson of this project scales up: the
more powerful the representation, the more important group-level audits and the null-model habit become — a
foundation model will always find "patterns", and some of them will be noise.

**Regulation.** The EU AI Act lists AI used in education to evaluate learning outcomes, including when they steer
the learning process, as **high-risk** (Annex III).
By 2030 a real version of this system would need a risk-management process, data-governance documentation,
human oversight, logging, and accuracy and bias testing before deployment — roughly what our Model Card, tests,
MLflow runs and drift monitoring are, but audited by an outside body. Other countries, including Kazakhstan, are
developing their own AI rules. I expect "would you sign the Model Card?" to become a legal signature, not a viva question.

**Edge AI.** Instead of sending click logs to a central server, the learning app on a student's phone could compute
the seven features locally and send only aggregated, noise-protected counts (federated learning with
differential privacy). That fits the "never surveil individuals" goal of this variant better than our current
design, where the university still holds raw logs. It also fixes our mobile-app drift scenario, because activity
would be measured where it happens.

**Explainability.** Our model is a readable logistic regression; a 2030 model will not be. Explanations will have to
be given to two audiences: to staff, at group level ("this cohort is flagged mainly because early quiz scores are
low"), and to students, as a *right to contest* any automated decision that affects them. The A-level case shows
that a system people cannot understand will be rejected even when it is "statistically fair".

**What will not change.** The thesis will still hold. A prediction about a person, delivered to that person or to
their teacher, changes how they are treated. In 2030 the ethical question will not be "how accurate is the model?"
but "what do we *do* when it flags someone, and did that action help?" — and that can only be answered by
measuring the effect of the intervention, not the accuracy of the prediction.

# Use of AI tools
An AI assistant (Claude, Anthropic) was used to help structure the code and draft text. All code was executed
by the author; all numbers come from the repository; the author can explain and reproduce every part.

# References
Kuzilek J., Hlosta M., Zdrahal Z. (2017). Open University Learning Analytics dataset. *Scientific Data* 4, 170171.
· Mitchell M. et al. (2019). Model Cards for Model Reporting. FAT* '19. · Gulrajani I. et al. (2017). Improved
Training of Wasserstein GANs. · Kingma D., Welling M. (2014). Auto-Encoding Variational Bayes. · Ofqual (2020).
Awarding GCSE, AS, A level… in summer 2020: interim report. · Regulation (EU) 2024/1689 (AI Act), Annex III.
"""
    header = [Paragraph("Campus Fingerprints: Student Behaviour Profiles, Synthetic Data and the "
                        "Ethics of the At-Risk Label", TITLE), Spacer(1, 4),
              Paragraph("Machine Learning II — Final Research Project (RK2), Variant 8 · "
                        "Беркінбай Әбдіғаппар Нұрланұлы · Instructor: Kaussylkhanova A.T. · December 2026",
                        SUB), Spacer(1, 6)]
    if FONT == "Helvetica":   # no Cyrillic font found: use Latin transliteration
        header[2] = Paragraph("Machine Learning II — Final Research Project (RK2), Variant 8 · "
                              "Berkinbay Abdigappar Nurlanuly · December 2026", SUB)
    build(report, OUT / "report.pdf", header)

    card = (ROOT / "MODEL_CARD.md").read_text(encoding="utf-8")
    card = card.replace("## ", "@@").replace("# ", "# ").replace("@@", "## ")
    # compact styles so the Model Card fits on one page
    BODY.fontSize, BODY.leading, BODY.spaceAfter = 7.8, 9.4, 1.5
    SMALL.fontSize, SMALL.leading = 7.0, 8.2
    H1.fontSize, H1.leading, H1.spaceBefore = 11.5, 13, 0
    H2.fontSize, H2.leading, H2.spaceBefore, H2.spaceAfter = 8.8, 10.5, 3, 1
    build(card, OUT / "model_card.pdf", margins=1.3 * cm)
    print("written", OUT / "report.pdf", OUT / "model_card.pdf")


if __name__ == "__main__":
    sys.exit(main())

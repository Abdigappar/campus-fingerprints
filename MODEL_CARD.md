# Model Card — Campus Fingerprints early-warning model v1.0.0

**Owner:** Беркінбай Әбдіғаппар Нұрланұлы (ML II, RK2, variant 8) · **Date:** December 2026 · **Status:** course project, not deployed to real students

## What it is
A logistic regression (with standard scaling) that estimates the probability that a student will **fail or
withdraw** from a course, using only their **first 60 days** of online activity and early assessment results.
It is packaged with a K-Means model (k = 5) that assigns students to one of five **behaviour profiles**:
Ghosts, Light content readers, Quiz-focused, Forum socialisers, Steady high-engagement.

**Inputs (11):** clicks (log), active days, clicks per active day (log), first active day, forum / quiz / content
share of clicks, mean early assessment score, number of early submissions, previous attempts, studied credits.
**Not used as inputs:** gender, age, region, disability, deprivation (IMD) — used only for the audit.
**Threshold:** 0.5 → "flagged at-risk".

## Intended use
* **Yes:** planning support services at **group level** — e.g. "this cohort has many Light content readers;
  schedule extra tutor sessions in week 3". The API only returns counts and shares for groups of ≥ 10 students,
  and hides any cell with < 5 students.
* **No:** decisions about an individual student (grading, admission, funding, disciplinary action, contacting a
  named student as "at risk"); use outside the Open University population without re-validation.

## Data
OULAD (Open University, 2013–2014, 7 modules, 22 presentations), public and anonymised, CC-BY 4.0.
29,496 student-course records still registered on day 0; 47.8% failed or withdrew. Split 80/20, stratified, seed 42.

## Performance (test set, n = 5,900)
| Metric | Value |
|---|---|
| ROC AUC | 0.806 (5 random splits: 0.804 ± 0.007) |
| Accuracy at 0.5 | 0.731 (5 splits: 0.725 ± 0.004) |
| F1 | 0.690 (5 splits: 0.684 ± 0.005) |

Strongest signal: early assessment score (coefficient −0.91 on z-scored input), then active days and clicks.

## Fairness audit (95% bootstrap intervals, 1,000 resamples)
| Group | Flag rate | False-alarm rate (passed but flagged) |
|---|---|---|
| Disability = Y (n = 593) | 0.484 [0.444, 0.524] | 0.250 [0.194, 0.301] |
| Disability = N (n = 5,307) | 0.379 [0.366, 0.392] | 0.166 [0.152, 0.179] |
| Most deprived 30% (n = 1,862) | 0.461 [0.438, 0.483] | 0.195 [0.166, 0.223] |
| Other (n = 4,038) | 0.357 [0.341, 0.372] | 0.165 [0.148, 0.180] |
| Women (n = 2,624) | 0.432 [0.413, 0.451] | 0.252 [0.228, 0.276] |
| Men (n = 3,276) | 0.355 [0.340, 0.372] | 0.106 [0.092, 0.120] |
| Disabled **and** most deprived (n = 234) | 0.513 [0.452, 0.578] | 0.259 [0.165, 0.358] |

* Parity ratio (lowest / highest flag rate) is below the 0.8 "four-fifths" line for disability (0.78),
  deprivation (0.77) and region (0.72).
* **Proxy:** the women/men false-alarm gap mostly disappears inside each course: women are concentrated in
  low-click courses (BBB 88% women, GGG 81%), so *clicks + course design* stand in for gender.
* **Mitigation tested:** a separate, higher threshold for disabled students (0.537) cuts their false-alarm
  gap from 0.084 to 0.048 at a cost of 0.001 accuracy, but also lowers how many truly at-risk disabled
  students are found (recall 0.66 → 0.61). Not switched on by default: it is a policy choice for the university.

## Risks and limitations
* **Self-fulfilling label.** A simulation shows that if a flag discourages students (+10 pp risk), the model's
  measured precision rises from 0.77 to 0.85 while the fail rate rises from 0.48 to 0.51 — the model looks
  better while doing harm, and disabled students pay most (+5.2 vs +3.1 extra fails per 100). Evaluation
  numbers cannot detect this; only a controlled study can.
* Clicks measure **logged** activity, not learning: offline study, mobile apps or shared devices are invisible.
* Data is 2013–2014 and UK-only; behaviour norms differ between courses (median clicks 60 in GGG vs 669 in FFF).
* The behaviour profiles are regions of a continuum, not natural types (Stage 1 null-model test).
* Concept drift (e.g. a new tutoring programme) does not show up in input-drift (PSI) monitoring.

## Monitoring and maintenance
PSI + KS on all inputs for every new cohort (alarm at PSI > 0.25); false-alarm gaps by disability, deprivation
and gender re-computed when outcomes arrive; rollback plan in `README.md`.

## Would I sign it?
Yes — **for group-level planning only**, with the fairness numbers above published next to every report and with
humans deciding what support to offer. I would **not** sign it for any use that labels an individual student.

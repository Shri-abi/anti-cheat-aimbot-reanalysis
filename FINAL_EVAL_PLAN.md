# FINAL_EVAL_PLAN.md — evaluation choices, written before the held-out data is opened

Status: **proposed, awaiting your approval; held-out not run.** Once approved, hash this file and do not change it. Scope: released lab recordings of a 1993 game; no claim about commercial games, PUBG or real cheaters.

## Data roles
- Split (`make_split.py` rule, fixed): 21 train / 10 calibration / 10 held-out device groups (device groups are MAC-address proxies, not verified participants). Held-out: 13 sessions; 26 bona fide, 12 GAN-0/1 episodes (coll 2: 3+3; coll 3: 6 GAN-0).
- Fit on train only (normalisation, network). GAN data never used in fitting. Thresholds from calibration bona fide data only.

## Which games count
- **Collection 3 test games (episodes 2–5, 2.5 min): order randomised** within session — primary set for the automation-advantage comparison (paired within session) and the primary detector evaluation.
- **Collection 3 practice games (episodes 0–1, 10 min): fixed order** (none, then light) — excluded from the advantage comparison; reported separately for the detector.
- **Collections 1–2: fixed order** (none, none, aimbot) — condition is confounded with order/learning; reported as a secondary stratum, never pooled into the primary estimate.
- GAN-0 (coll 2 and 3) and GAN-1 (coll 2) are reported separately; GAN-1 has 3 held-out episodes, so it is descriptive only.

## Model and decision rules
- 50 epochs, seeds 0, 1, 2; each seed trained and thresholded independently; report every seed and the range (no ensembling, no seed selection).
- Shot level: score per shot window; τ_shot = 1% FPR on calibration bona fide shots (reported, secondary).
- **Episode level (primary): mean shot score; τ_ep = smallest threshold with at most 1 of the 30 calibration bona fide episodes at or above it** (nominal 5%, realised 3.3%). No "1% episode FPR" is claimed: 30 calibration and 26 held-out bona fide episodes cannot resolve it. The realised held-out bona fide episode FPR is reported with a Clopper–Pearson interval.
- Secondary rule for comparison only: top-25% mean. Not used to choose anything.

## Uncertainty
Device-group cluster bootstrap (resample device groups, 2000 reps, seed 0) for TPR, FPR, AUC and the paired advantage; Clopper–Pearson intervals shown alongside as a conservative check. Intervals are always shown; with 10 groups, wide intervals are expected and reported as such.

## Pre-stated reading of outcomes
- Advantage reproduced: paired accuracy gain in randomised collection-3 test games ≥ 5 points with the bootstrap lower bound > 0.
- Detector limitation supported: GAN-0 episode TPR < 50% with the bootstrap upper bound < 50%, for all three seeds. Point estimate below 50% but upper bound ≥ 50%: **indeterminate**, not a finding.
- Detector catches GAN-0 (TPR ≥ 50%, lower bound > 50%): stop that line.
- Bona fide held-out episode FPR well above the calibration value (Clopper–Pearson lower bound above 10%): detector not transferring; stop.

## Not decided here
Whether to run the held-out evaluation, and when. The run is a single execution of one script that loads held-out device groups once, after approval of this file.

## Secondary-data review status
Undetermined. No determination from UT Dallas OHSP or the IRB has been obtained or assumed (`SECONDARY_DATA_REVIEW.md`). Recommendation: do not run the held-out evaluation until it is answered.

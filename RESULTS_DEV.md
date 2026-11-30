# RESULTS_DEV.md — development-only experiments (held-out NEVER opened)

Data: released GAN-Aimbots recordings (lab players, Doom 1993), train+calibration device groups only (31 groups; 4-fold grouped CV inside the 21 train groups; thresholds from the 10 calibration groups' bona fide data). All numbers are **development estimates, not final results**; no confidence intervals beyond those stated; small N. Raw outputs: `dev_opt1_output.txt`, `dev_opt3_output.txt`, `dev_opt4_output.txt`.

| Option | Result (development) | Reading |
|---|---|---|
| 1. Full training (50 epochs, seeds 0–2) | grouped-CV shot AUC 0.899 (0.898–0.900) | seed spread tiny; 5-epoch smoke test (0.896) was not far off |
| 2. Episode rules (mean / flagged-fraction / top-25%) | light & strong: AUC 1.00, TPR 100% (19/19, 14/14) for all rules. GAN-0 episode AUC: mean 0.85, top-25% 0.81, flagged-fraction 0.61; TPR at the 5% episode-FPR target: 0.28 / 0.22 / 0.00 (6 calibration GAN-0 episodes; realised calibration FPR 1/30 for all) | the aggregation rule matters mostly for GAN data; mean-score is best here. GAN-1 has 1 calibration episode: uninformative |
| 3. Collection-3-only training (10 train groups) | light 10/10, strong 5/5 flagged; GAN-0 2/5 flagged (AUC 0.86); bona fide FPR 0/10 | removing the fixed-order collections 1–2 did not change the picture (tiny samples) |
| 4. Leakage check, dev groups only | shot AUC 0.895 (device-group CV) vs 0.899 (session-level CV); GAN-0 episode AUC 0.78 vs 0.82 | session-level split is mildly optimistic, in the predicted direction; effect is small and has no interval. Only 9 of 41 groups have >1 session, which limits how much leakage can occur |

## What this says (and doesn't)
- Observed: a shot-window DNN separates the heuristic aimbots from human play almost perfectly **per game** on development groups, while GAN-aimbot games are only partly separable (episode AUC ≈0.78–0.86; at a ≈5% bona fide episode FPR only ~22–40% of GAN-0 games flagged, from 5–6 episodes).
- This is consistent in direction with the paper's thesis, but it is **not** the pre-registered test: the criteria (GAN episode TPR < 50% on the locked held-out set, advantage reproduced with CI above the minimum, interval width) are unevaluated. Intervals are far too wide to claim a limitation.
- The "FPR ≤ 1%" criterion cannot be verified at episode level (one bona fide episode = 3.3% in calibration; 26 held-out). Restate before freezing.
- Fixed-order confound in collections 1–2 is not removed by option 3's small sample; the detector could partly learn session-order effects. Unresolved.
- Not evidence about any commercial game, real cheaters, or PUBG.

## Deployment (offline analysis tool only)
`train_final.py` (train groups only) → `model/` ; `score_episode.py file.json` scores your own recorded episodes of the same schema. Tested on four renamed calibration-group recordings: light and strong flagged, GAN-0 and bona fide not flagged (episode scores 0.280 vs 0.280 — different files, coincidentally equal to 3 digits). No game integration or production deployment; the model is a development model.

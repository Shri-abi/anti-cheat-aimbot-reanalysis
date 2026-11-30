# AUDIT.md — GAN-Aimbots offline reanalysis: data audit and development-only smoke test

Scope: analysis of the released recordings only. **No aimbot, GAN, recording or mouse-emulation code was run; no evasive model trained; held-out device groups were never opened for any outcome or feature.** Stopped before final held-out evaluation. Not a reproduction, not a contribution claim, no PUBG or commercial-game claim. Evidence class: lab recordings of a 1993 game (real humans, released CC-BY), not real cheaters.
Reproduce: `.venv/bin/python -E -s build_index.py; make_split.py; audit_dev.py; smoke_test.py` (outputs: `*_output.txt`). Archives/provenance: `SOURCES.md`.

## 1. Archives
Both archives re-downloaded and matched Zenodo MD5 (`SOURCES.md`). The earlier scratchpad copies had been deleted by the environment (found empty) — now stored in `archives/`.

## 2. Structural audit (all 53 sessions; no outcomes) — `build_index_output.txt`
| | collection 1 | collection 2 | collection 3 |
|---|---|---|---|
| sessions / device groups | 23 / 18 | 8 / 8 | 22 / 21 |
| episodes per session | 4 (all) | 4 (all) | 6 (all) |
| scripted order | none, none, light, strong | none, none, GAN0, GAN1 | none(10 min), light(10 min), then 4×2.5 min random order of {none, light, strong, GAN0} |
| observed vs scripted condition | 0 deviations | 0 | 0; all 22 sessions have each test condition exactly once |
- **Verified:** condition labels are script-assigned and match the scripts; no missing episodes; all per-frame fields equal length in 276/276 files; 11-dim actions throughout.
- **Missing/odd:** `data_collection_4` emptied; no authors' split file; `frames` key is an empty list; `enemy_vels` not `enemy_velocities`. Episode lengths vary (coll 1/2: ~9.6k–10.5k frames vs nominal 10,500; coll 3 test games 4.8k–5.25k vs 5,250; practice games 19.5k–22.8k vs 21,000) — consistent with wall-clock timeouts; cause not verified.
- **Discrepancy:** one collection-3 session (all 6 files) has a file-name ID that differs from the JSON `hwid` (13 vs 12 digits). Neither value matches any other session, so grouping is unaffected whichever is correct; unresolved.
- **Condition order — confound:** collections 1 and 2 use a **fixed** order, so aimbot episodes always follow two no-aimbot games (practice/fatigue/learning is perfectly confounded with condition within those sessions; detector and advantage estimates from them cannot separate the two). Collection 3's test games are randomised, so it supports within-session pairing; observed test-position counts deviate from uniform but not significantly (p=0.11–0.65, n=22). Its first two (practice) games are fixed none→light.
- **Device groups (not verified participants):** 41 distinct; 6 span >1 collection; 9 have >1 session (one has 5, 8 have 2). `hwid` is a MAC address; one person may have several, or one machine several people.

## 3. Performance measurements available (per episode, no per-frame "aimbot active" flag)
shots, hits (authors' ammo-drop rule), final frags/deaths/cumulative damage, collection-3 self-reported FPS familiarity. Shot-level cheating labels are therefore **episode labels propagated to shots (noisy)**.
Dev-only paired result (collection 3 test games, 16 sessions/15 groups, device-group bootstrap; descriptive, `audit_dev_output.txt`): accuracy gain vs none +10.2 pp (light), +26.8 pp (strong), +12.2 pp (GAN-0), CIs excluding 0; frags and damage consistent. The held-out set decides E1; these dev numbers set no thresholds.
Disclosure: the earlier feasibility survey (before this protocol) printed pooled hit-rates over all data including future held-out groups; no model or choice was made from them, but held-out hit-rates were not blind at the pooled level.

## 4. Split (frozen before features/models) — `make_split.py`, `device_split.csv`
Device groups (all collections together), stratified by "has GAN episodes", hash-ordered, 50% train / 25% calibration / remainder held-out (rule in file header; no re-draw). Result: 21 train, 10 calibration, 10 held-out groups; 25/15/13 sessions; 0 sessions straddle splits. Held-out contains 26 bona fide and 12 GAN episodes; calibration 30 bona fide, 7 GAN.
Roles: TRAIN fits normalisation + DNN (GAN never in fitting); CALIBRATION sets thresholds from bona fide rows only; HELDOUT locked.

## 5. Decision units (`detector.py`)
- **Shot level:** score per shot window (25+25 yaw/pitch deltas + hit flag); threshold at 1% FPR on calibration bona fide *shots* (8,473 shots, correlated within players).
- **Episode level:** one score per game (mean shot score); threshold from calibration bona fide *episodes* (30 → one episode = 3.3%). **A 1% episode FPR cannot be calibrated or verified at this N**; the feasibility doc's "FPR ≤1%" must be restated per level. Smoke test uses a 5% episode target purely for pipeline testing.
- Observed in the smoke test: a 1%-shot-FPR threshold with an "any shot flagged" rule flags **14/30 (47%)** bona fide calibration episodes — shot and episode rates differ by ~2 orders of magnitude.

## 6. Smoke test (development only, 5 epochs, seed 0) — `smoke_output.txt`
Pipeline runs end-to-end on modern stack (59 s CPU). Train-group 4-fold grouped CV: shot AUC (light/strong vs none) 0.896; episode AUC 1.00/1.00 (light/strong), 0.87 (GAN-0, n=15) and 0.96 (GAN-1, n=4) vs none (GAN unseen). Calibration groups, thresholds from bona fide: episode mean-score ≥ τ flags 19/19 light, 14/14 strong, 2/6 GAN-0, 0/1 GAN-1, 1/30 bona fide. **These are plumbing checks on small dev sets with an under-trained model; they are not evidence about the detector's limits.** Dev AUCs and the GAN rates are from episodes the final protocol may re-use for fitting; no analysis choice below was tuned on them.

## 7. Choices to review before freezing (proposals; nothing frozen except the split)
1. Epochs / early stopping rule and seeds (several seeds, report spread).
2. Episode aggregation rule (mean score vs flagged-fraction) and the episode-level operating point; with ~30 calibration / 26 held-out bona fide episodes, state the achievable FPR resolution (Clopper–Pearson) rather than "1%".
3. Whether to drop/stratify collection 1–2 fixed-order confound (e.g. report collection-3-only detector results as a sensitivity analysis).
4. Whether practice (10 min) games are in train/eval; whether GAN-1 (collection 2) counts as a separate arm (n tiny).
5. Held-out is small (10 groups); pre-state that wide intervals ⇒ "indeterminate", per the stop rule.
6. Do not run held-out until the secondary-data determination (`SECONDARY_DATA_REVIEW.md`) is answered.

## 8. Not done / not verified
Held-out evaluation; session-level split leakage comparison; eligible-shot restriction (needs enemy-box logic); authors' `plot`/EER code; full 50-epoch training; whether any identifier maps to one person; secondary-data determination; GitHub HEAD vs Zenodo `code.zip` diff.

# Offline reanalysis of the GAN-Aimbots recordings

## Research question
Aim-assist cheats are hard to detect when they imitate human mouse movement. Where does a shot-window detector separate assisted play from human play, and where does it miss? This project asks that question offline, on recordings someone else already published, with a held-out evaluation kept locked. It is defensive work in a 1993 shooter; it makes no claim about commercial games.

## Original research and data
The recordings and aimbots come from the GAN-Aimbots study by Anssi Kanervisto, Tomi Kinnunen and Ville Hautamäki (arXiv 2205.07060; IEEE Transactions on Games, DOI 10.1109/TG.2022.3173450). Data: Zenodo 10.5281/zenodo.6345323 (CC-BY-4.0); their code is MIT-licensed (github.com/Miffyli/gan-aimbots). Provenance and checksums: `SOURCES.md`. The detector follows their VACNet-style shot-window design, which they reimplemented from a public talk; it is not Valve's system.

## The recordings
ViZDoom deathmatch games at 35 frames per second: three collections, 53 sessions, 41 device groups (machine identifiers, not verified participants). Conditions are no aimbot, a light and a strong heuristic aimbot, and a GAN-based aimbot. The condition is assigned per game by the study software; there is no flag for when the aimbot actually acted. In collections 1 and 2 the order is fixed (no aimbot first), so condition is confounded with learning; only the four 2.5-minute test games in collection 3 are randomised (`AUDIT.md`).

## How the detector works
For every shot, the features are 25 frames of aim-angle change around it (yaw and pitch, 0.5 s before to 0.25 s after) plus a hit flag. A small neural network (two 512-unit layers) scores each shot. Two decisions are kept separate: a shot-level threshold set at 1% false positives on calibration shots, and a game-level score (mean shot score) with its own threshold from calibration human games. A 1% shot rate is not a 1% game rate; in the smoke test the same threshold flagged 14 of 30 human games under an "any shot flagged" rule. Training uses only no-aimbot versus light/strong games; GAN games are never used to fit.
Splits are by device group across all collections: 21 train, 10 calibration, 10 held-out, fixed before any model was fitted.

## Development results (train and calibration groups only)
- Heuristic aimbots: flagged in 19 of 19 (light) and 14 of 14 (strong) calibration games, with 1 of 30 human games flagged.
- GAN aimbot: only partly caught, about a quarter to two fifths of a handful of games, depending on seed and scoring rule. The samples are far too small to call this a limitation.
- Splitting by session instead of device is slightly optimistic (shot AUC 0.899 vs 0.895).
Details: `RESULTS_DEV.md`, `dev_opt*_output.txt`.

## Limitations
One old game, mouse-only features, lab participants, a prototype GAN aimbot. Labels are per game, so shot-level labels are noisy. Only 30 calibration and 26 held-out human games exist, so a 1% game-level false-positive rate cannot be calibrated or verified. Device groups are proxies for people. Held-out evaluation is **not run**: it waits on approval of `FINAL_EVAL_PLAN.md` and on the secondary-data determination (`SECONDARY_DATA_REVIEW.md`, undetermined).

## Project direction
The author set the scope and constraints: defensive use only, nothing run against live services, analysis on released data, device-group splits, a locked held-out set, and no claims beyond the evidence. The author also decided to stop an earlier fog-of-war direction after its pilot was negative (the pilot files are not in this repository).

## Running the demo
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python make_synthetic_recordings.py synthetic_recordings
.venv/bin/python score_episode.py synthetic_recordings/*.json
```
This needs a checkpoint. Create one: download the Zenodo data, extract to `extracted/data/`, then run `build_index.py`, `make_split.py` and `train_final.py` with `python -E -s`. A new salt (generated in `private/`) gives a different split from the reported one. `score_episode.py` works from any directory and accepts `--model-dir`. Synthetic files only test that the scripts run; their scores mean nothing.

## Acknowledgment
Claude Code assisted with implementation and analysis scripts.

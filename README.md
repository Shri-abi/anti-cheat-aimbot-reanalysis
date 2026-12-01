# GAN-Aimbots offline reanalysis (defense research, development stage)

Offline analysis of the released GAN-Aimbots recordings (Kanervisto et al.; Zenodo 10.5281/zenodo.6345323; data CC-BY-4.0, authors' code MIT). Analysis of saved ViZDoom recordings only: no aimbot code is run here and nothing connects to a game. Not validated for any commercial game.
Status: audit and development-only experiments done; **held-out evaluation not run** (`FINAL_EVAL_PLAN.md`). Results: `RESULTS_DEV.md`. Audit: `AUDIT.md`. Sources and credits: `SOURCES.md`. AI assistance: this project was developed with Claude Code (see commit trailers).

## Offline demo
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python make_synthetic_recordings.py synthetic_recordings
.venv/bin/python score_episode.py synthetic_recordings/*.json
```
`score_episode.py` works from any directory (`--model-dir DIR` overrides the default `model/`). It needs a checkpoint (below). The synthetic recordings test plumbing only; their scores mean nothing.

## Checkpoint
The development checkpoint is not in the repository (a model derived from participant data; secondary-data review pending). Create it:
1. Download `data.zip` and `code.zip` from the Zenodo record, verify MD5 (`SOURCES.md`), extract data to `extracted/data/`.
2. `build_index.py` (creates `private/salt.key`, `episode_index.csv`, `private/episode_outcomes.csv`), then `make_split.py`.
3. `train_final.py [epochs=50] [seed=0]` writes `model/detector_dev.pt` and `model/thresholds.json`.
Caveat: pseudonyms, and therefore the split, depend on the random salt generated in step 2. A fresh salt gives a different split from the one used for the reported results; to reproduce those exactly the original salt is needed.
Run scripts with `python -E -s`; keep `extracted/` and `private/` local (raw device identifiers).

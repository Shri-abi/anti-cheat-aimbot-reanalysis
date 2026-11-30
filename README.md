# aimbot_reanalysis/
Offline reanalysis of the released GAN-Aimbots recordings. Start with `AUDIT.md`. `SOURCES.md` (provenance), `COMPAT.md`, `SECONDARY_DATA_REVIEW.md`.
Code: `common.py`, `build_index.py`, `make_split.py`, `audit_dev.py`, `detector.py`, `smoke_test.py`. Run with `.venv/bin/python -E -s <script>`.
**Local only, never publish:** `extracted/` (raw hwids), `private/` (salt, outcomes), `archives/` may be redistributed only under CC-BY attribution. Pseudonymous outputs (`episode_index.csv`, `device_split.csv`, `*_output.txt`) contain no raw IDs (checked).
No aimbot code run. Held-out device groups unopened.

## Results and use
`RESULTS_DEV.md` (development-only experiments), `dev_experiments.py` (options 1–4), `train_final.py` + `score_episode.py` (offline scorer).
Reproduction caveat: pseudonyms (hence the split) depend on a secret local salt (`private/salt.key`). Without it the split cannot be regenerated; share the salt privately with a reviewer, or re-pseudonymise and re-freeze a new split before any held-out run.
Held-out evaluation: **not run**; blocked on frozen analysis choices and the secondary-data determination.

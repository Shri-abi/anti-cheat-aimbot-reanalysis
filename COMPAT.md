# COMPAT.md — changes from the authors' pipeline (analysis components only)

Only `feature_extraction.py` (vacnet) and the `dnn` path of `classification.py` were re-implemented (`detector.py`). The aimbot, ViZDoom recording, `utils/` mouse emulation and GAN code were **not** imported or run.

| Authors' code | Here | Why / effect |
|---|---|---|
| Python 3.6, torch 1.8.1, numpy 1.18.1 (pinned) | Python 3.14.4, torch 2.15.0, numpy 2.5.5, scikit-learn 1.9.1 (`requirements_used.txt`) | pinned wheels do not exist for this arm64 machine |
| `np.int` in `feature_extraction.py` | not used (removed in numpy ≥1.24) | would crash on modern numpy |
| `.cuda()` in `train_dnn` | CPU | no GPU; model is tiny |
| 50 epochs | **5 epochs (smoke test only)**; final epoch count to be fixed in the frozen analysis | runtime; smoke-test scores are not performance estimates |
| 10% internal validation split (not used for stopping) | omitted | no early stopping existed |
| `range(shots_per_feature, len(features))` drops the **first** shot of each episode when 1 shot/feature | **all shots kept** | authors' loop looks like an off-by-one; changes shot counts slightly |
| `ease_*` labels inherited per shot; GAN unseen in training ("worst case") | same | unchanged |
| feature normalisation (file) | z-score fitted on TRAIN shots only | no leakage from calibration/held-out |
| authors' train/test split (per session `timestamp_hwid`, unseeded) | device-group split (`make_split.py`) | session split can share a machine across train/test |
| JSON key `enemy_velocities` (README) | actual key `enemy_vels`; extra key `frames` (empty list) | README/data mismatch; not used by detector |
| README: filename `{hwid}_{timestamp}_...` | actual `{x}_{hwid}_...`; `x` is not the JSON `timestamp` | one collection-3 session has a file-name id differing from the JSON `hwid`; JSON value used (see AUDIT.md) |

Not checked: `sidekit`/EER/DET code (`plot*.py`), `auto-sklearn` classifiers.

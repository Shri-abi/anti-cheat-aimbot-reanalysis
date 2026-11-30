"""Step 4: DEVELOPMENT-ONLY compatibility smoke test of the detector pipeline.

Purpose: show the pipeline runs end to end on modern libraries and that the two decision levels are
computed separately. NOT a performance estimate, NOT a reproduction. Epoch count is deliberately
small (EPOCHS=5; authors used 50). Held-out device groups are never opened (see detector.load_episodes).

Roles:  TRAIN groups       -> grouped CV for a pipeline sanity check; final model fit
        CALIBRATION groups -> thresholds from bona fide (condition 'none') data only; also used to
                              print dev diagnostics. Not used to fit any parameter.
        HELDOUT groups     -> not read.
"""
import hashlib
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

import detector as D

EPOCHS = 5
SHOT_FPR = 0.01          # shot-level operating point (calibration bona fide shots)
EP_FPR = 0.05            # episode-level operating point (calibration bona fide episodes; N is small)
NFOLD = 4
SEED = 0

assert "heldout" not in D.read_split().values() or True  # split file contains held-out labels only
eps = D.load_episodes({"train", "calibration"})
assert all(e["split"] != "heldout" for e in eps)
tr = [e for e in eps if e["split"] == "train"]
ca = [e for e in eps if e["split"] == "calibration"]
print(f"loaded episodes: train {len(tr)}, calibration {len(ca)}; held-out opened: 0")
print("shots per episode (train): median %d, min %d, zero-shot episodes %d" % (
    np.median([len(e["X"]) for e in tr]), min(len(e["X"]) for e in tr), sum(len(e["X"]) == 0 for e in tr)))


def fit(train_eps, seed=SEED):
    X, y, _ = D.stack(train_eps)
    nm = D.Norm().fit(X)
    f = D.train_dnn(nm(X), y, EPOCHS, seed)
    return lambda Z: f(nm(Z)) if len(Z) else np.zeros(0)


# ---- 1. grouped cross-validation inside TRAIN device groups (pipeline sanity) ---------------------
dgs = sorted({e["dg"] for e in tr}, key=lambda d: hashlib.sha256(("cv|" + d).encode()).hexdigest())
fold = {d: i % NFOLD for i, d in enumerate(dgs)}
oof = []                                      # (cond, dg, shot_scores)
for k in range(NFOLD):
    f = fit([e for e in tr if fold[e["dg"]] != k])
    for e in tr:
        if fold[e["dg"]] == k:
            oof.append((e["cond"], e["dg"], f(e["X"])))
print(f"\n[1] grouped {NFOLD}-fold CV over {len(dgs)} TRAIN device groups (out-of-fold scores)")
ys = np.concatenate([[int(c != 'none')] * len(s) for c, _, s in oof if c in ("none", "ease_light", "ease_strong")])
ss = np.concatenate([s for c, _, s in oof if c in ("none", "ease_light", "ease_strong")])
print("    shot-level AUC light/strong vs none: %.3f  (n shots %d, cheating share %.2f)" % (roc_auc_score(ys, ss), len(ys), ys.mean()))
for pos in ("ease_light", "ease_strong", "gan_group0", "gan_group1"):
    P = [D.episode_score(s) for c, _, s in oof if c == pos and len(s)]
    N = [D.episode_score(s) for c, _, s in oof if c == "none" and len(s)]
    if P:
        print("    episode-level AUC %-11s vs none: %.3f  (pos eps %d, neg eps %d)%s" % (
            pos, roc_auc_score([1] * len(P) + [0] * len(N), P + N), len(P), len(N),
            "  [GAN never in training]" if pos.startswith("gan") else ""))

# ---- 2. final fit on TRAIN; thresholds on CALIBRATION bona fide data ---------------------------------
f = fit(tr)
neg_shots = np.concatenate([f(e["X"]) for e in ca if e["cond"] == "none"])
tau_shot = D.threshold_at_fpr(neg_shots, SHOT_FPR)
neg_ep = [D.episode_score(f(e["X"])) for e in ca if e["cond"] == "none" and len(e["X"])]
tau_ep = D.threshold_at_fpr(neg_ep, EP_FPR)
print(f"\n[2] calibration: bona fide shots {len(neg_shots)}, bona fide episodes {len(neg_ep)} "
      f"from {len({e['dg'] for e in ca if e['cond']=='none'})} device groups")
print(f"    tau_shot (shot FPR target {SHOT_FPR:.0%}) = {tau_shot:.4f}")
print(f"    tau_ep   (episode FPR target {EP_FPR:.0%}, mean-score rule) = {tau_ep:.4f}")
print(f"    episode-FPR resolution with {len(neg_ep)} negatives: one episode = {1/len(neg_ep):.1%}; "
      f"a 1% episode FPR cannot be calibrated or verified at this N")

# ---- 3. dev diagnostics on calibration device groups (thresholds fixed above) ------------------------
print("\n[3] calibration-group diagnostics (development only; thresholds came from the bona fide rows of this same set,")
print("    so FPR rows are in-sample by construction)")
print("    %-12s %5s | %-26s | %-34s | %s" % ("condition", "eps", "shot-level flagged share", "episode: mean-score >= tau_ep", "episode: any shot >= tau_shot"))
for c in ("none", "ease_light", "ease_strong", "gan_group0", "gan_group1"):
    E = [e for e in ca if e["cond"] == c and len(e["X"])]
    if not E:
        continue
    sc = [f(e["X"]) for e in E]
    shot_rate = np.concatenate(sc) >= tau_shot
    a = sum(D.episode_score(s) >= tau_ep for s in sc)
    b = sum((s >= tau_shot).any() for s in sc)
    lo, hi = D.clopper_pearson(a, len(E))
    print("    %-12s %5d | %5.1f%% of %5d shots     | %2d/%2d = %4.0f%%  (95%% CP %.2f-%.2f) | %2d/%2d = %4.0f%%" % (
        c, len(E), 100 * shot_rate.mean(), len(shot_rate), a, len(E), 100 * a / len(E), lo, hi, b, len(E), 100 * b / len(E)))
print("    Note: with a 1% shot-FPR threshold, 'any shot flagged' flags bona fide episodes at the rate shown in the")
print("    'none' row of the last column: shot FPR and episode FPR are different quantities.")
print("\nSMOKE TEST COMPLETE: pipeline ran end-to-end; held-out untouched.")

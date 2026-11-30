"""Step 5: DEVELOPMENT-ONLY experiments (train+calibration device groups; held-out never opened).
  opt1  full 50-epoch training, 3 seeds, spread reported
  opt2  episode aggregation rules (mean / flagged-fraction / top-25% mean), computed from the opt1 models
  opt3  collection-3-only training (removes the fixed-order confound of collections 1-2)
  opt4  leakage check: device-group-grouped CV vs authors-style session-level CV (dev groups only)
usage: dev_experiments.py {opt1|opt3|opt4}
All thresholds come from bona fide ('none') rows only. Numbers are development estimates, not final results.
"""
import hashlib, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import detector as D
torch.set_num_threads(2)
EPOCHS, NFOLD, SHOT_FPR, EP_FPR = 50, 4, 0.01, 0.05
SEEDS = [0, 1, 2]
mode = sys.argv[1]
eps = D.load_episodes({"train", "calibration"}); assert all(e["split"] != "heldout" for e in eps)
tr = [e for e in eps if e["split"] == "train"]; ca = [e for e in eps if e["split"] == "calibration"]

def fit(E, seed):
    X, y, _ = D.stack(E); nm = D.Norm().fit(X); f = D.train_dnn(nm(X), y, EPOCHS, seed)
    return lambda Z: f(nm(Z)) if len(Z) else np.zeros(0)
def rules(s, tau_shot):
    return dict(mean=D.episode_score(s), frac=float((s >= tau_shot).mean()),
                top25=float(np.sort(s)[::-1][:max(1, len(s) // 4)].mean()))
def auc(P, N): return roc_auc_score([1]*len(P)+[0]*len(N), P+N) if P and N else float("nan")
def fold_of(dgs, tag): 
    o = sorted(dgs, key=lambda d: hashlib.sha256((tag+d).encode()).hexdigest()); return {d: i % NFOLD for i, d in enumerate(o)}
POS = ("ease_light", "ease_strong", "gan_group0", "gan_group1")

if mode == "opt1":
    res = {r: {} for r in ("mean", "frac", "top25")}; shot_auc = []; cvres = []
    for seed in SEEDS:
        fo = fold_of({e["dg"] for e in tr}, "cv|"); oof = []
        for k in range(NFOLD):
            f = fit([e for e in tr if fo[e["dg"]] != k], seed)
            oof += [(e["cond"], f(e["X"])) for e in tr if fo[e["dg"]] == k]
        lab = [(c, s) for c, s in oof if c in ("none", "ease_light", "ease_strong")]
        shot_auc.append(roc_auc_score(np.concatenate([[int(c != "none")]*len(s) for c, s in lab]), np.concatenate([s for _, s in lab])))
        tsh = D.threshold_at_fpr(np.concatenate([s for c, s in oof if c == "none"]), SHOT_FPR)
        cv = {c: [rules(s, tsh) for cc, s in oof if cc == c and len(s)] for c in ("none",) + POS}
        f = fit(tr, seed)
        tau_shot = D.threshold_at_fpr(np.concatenate([f(e["X"]) for e in ca if e["cond"] == "none"]), SHOT_FPR)
        cal = {c: [rules(f(e["X"]), tau_shot) for e in ca if e["cond"] == c and len(e["X"])] for c in ("none",) + POS}
        for r in ("mean", "frac", "top25"):
            tau = D.threshold_at_fpr([x[r] for x in cal["none"]], EP_FPR)
            for c in POS:
                a = auc([x[r] for x in cv[c]], [x[r] for x in cv["none"]])
                tp = np.mean([x[r] >= tau for x in cal[c]]) if cal[c] else float("nan")
                res[r].setdefault(c, []).append((a, tp, len(cal[c])))
            res[r].setdefault("FPR", []).append((np.mean([x[r] >= tau for x in cal["none"]]),))
        print(f"seed {seed} done; shot AUC (CV) {shot_auc[-1]:.3f}", flush=True)
    print(f"\nOPT1  {EPOCHS} epochs, seeds {SEEDS}: grouped-CV shot AUC mean {np.mean(shot_auc):.3f} (range {min(shot_auc):.3f}-{max(shot_auc):.3f})")
    print("OPT2  episode rules; AUC = grouped-CV over train groups; TPR = calibration groups at ep-FPR target 5% (30 negatives)")
    for r in res:
        print(f" rule {r}:  realised calibration episode FPR per seed {[round(x[0],3) for x in res[r]['FPR']]}")
        for c in POS:
            A = [x[0] for x in res[r][c]]; T = [x[1] for x in res[r][c]]
            print(f"   {c:11s} episode AUC {np.nanmean(A):.3f} [{np.nanmin(A):.3f}-{np.nanmax(A):.3f}]   TPR {np.nanmean(T):.2f} [{np.nanmin(T):.2f}-{np.nanmax(T):.2f}]  (cal n={res[r][c][0][2]})")
elif mode == "opt3":
    t3 = [e for e in tr if e["coll"] == 3]; c3 = [e for e in ca if e["coll"] == 3]
    print(f"OPT3 collection-3-only: train eps {len(t3)} ({len({e['dg'] for e in t3})} groups), calibration eps {len(c3)}")
    for seed in SEEDS[:2]:
        f = fit(t3, seed)
        ts = D.threshold_at_fpr(np.concatenate([f(e["X"]) for e in c3 if e["cond"] == "none"]), SHOT_FPR)
        negs = [D.episode_score(f(e["X"])) for e in c3 if e["cond"] == "none"]; tau = D.threshold_at_fpr(negs, EP_FPR)
        print(f" seed {seed}: calibration bona fide episodes {len(negs)}, episode FPR {np.mean([x>=tau for x in negs]):.2f}")
        for c in POS:
            E = [e for e in c3 if e["cond"] == c and len(e["X"])]
            if E:
                sc = [f(e["X"]) for e in E]
                print(f"   {c:11s} n={len(E):2d} episode TPR {np.mean([D.episode_score(s)>=tau for s in sc]):.2f}  episode AUC vs none {auc([D.episode_score(s) for s in sc], negs):.3f}  shot flagged {np.mean(np.concatenate(sc)>=ts):.2f}")
elif mode == "opt4":
    dev = eps; dgs = {e["dg"] for e in dev}; sess = sorted({e["sess"] for e in dev})
    for name, key, fo in (("device-group CV", "dg", fold_of(dgs, "l|")), ("session-level CV (authors-style)", "sess", fold_of(set(sess), "s|"))):
        oof = []
        for k in range(NFOLD):
            f = fit([e for e in dev if fo[e[key]] != k], 0)
            oof += [(e["cond"], f(e["X"])) for e in dev if fo[e[key]] == k]
        lab = [(c, s) for c, s in oof if c in ("none", "ease_light", "ease_strong")]
        sa = roc_auc_score(np.concatenate([[int(c != "none")]*len(s) for c, s in lab]), np.concatenate([s for _, s in lab]))
        N = [D.episode_score(s) for c, s in oof if c == "none" and len(s)]
        ea = {p: auc([D.episode_score(s) for c, s in oof if c == p and len(s)], N) for p in ("ease_light", "ease_strong", "gan_group0")}
        print(f"OPT4 {name:34s} shot AUC {sa:.3f} | episode AUC light {ea['ease_light']:.3f} strong {ea['ease_strong']:.3f} GAN0 {ea['gan_group0']:.3f}", flush=True)

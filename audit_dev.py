"""Step 3: development-only audit of performance measurements and within-session pairing (collection 3).

Uses train+calibration device groups ONLY for any outcome value; held-out rows are dropped before any
outcome is touched. Condition-order balance uses structure only (all sessions).
Performance fields available per episode: shots, hits (instant-hit accuracy = hits/shots by the
authors' ammo-drop rule), final frags, final deaths, final cumulative damage. No per-frame
'aimbot-actually-active' flag exists, so these are episode-level condition effects.
"""
import collections, csv, os
import numpy as np
from common import HERE, PRIVATE
from detector import read_split

split = read_split()
rows = list(csv.DictReader(open(os.path.join(PRIVATE, "episode_outcomes.csv"))))
# ---- structure only: order balance over ALL collection-3 test games (no outcomes) --------------
by = collections.defaultdict(list)
for r in rows:
    if r["coll"] == "3": by[r["sess"]].append(r)
pos = collections.defaultdict(collections.Counter)
for s, v in by.items():
    for r in sorted(v, key=lambda r: int(r["ep"])):
        if int(r["ep"]) >= 2: pos[r["cond"]][int(r["ep"]) - 2] += 1
print("== condition position among the 4 randomised test games (all 22 sessions; structure only) ==")
from scipy.stats import chi2
for c in ("none", "ease_light", "ease_strong", "gan_group0"):
    o = np.array([pos[c][i] for i in range(4)], float); e = o.sum() / 4
    x = ((o - e) ** 2 / e).sum()
    print(f"  {c:11s} counts by position {o.astype(int).tolist()}  chi2={x:.2f} (df 3) p={chi2.sf(x,3):.2f}")
print("  (4 conditions x 22 sessions; a random.shuffle design predicts uniform positions; deviations here are small-sample")
print("   noise or not cannot be told apart -> analyses should adjust for position or use order-stratified comparisons)")

# ---- outcomes: development groups only ---------------------------------------------------------
dev = [r for r in rows if r["coll"] == "3" and int(r["ep"]) >= 2 and split[r["dg"]] in ("train", "calibration")]
print(f"\n== development-only paired outcomes, collection 3 test games: {len({r['sess'] for r in dev})} sessions, "
      f"{len({r['dg'] for r in dev})} device groups, {len(dev)} episodes ==")
S = collections.defaultdict(dict)
for r in dev:
    sh, hi = int(r["n_shots"]), int(r["n_hits"])
    S[r["sess"]][r["cond"]] = dict(dg=r["dg"], shots=sh, acc=hi / sh if sh else np.nan,
                                   frags=float(r["frags_final"]), dmg=float(r["damage_final"]))
complete = {s: v for s, v in S.items() if len(v) == 4}
print("  sessions with all 4 conditions:", len(complete), "of", len(S), "| episodes with zero shots:", sum(1 for r in dev if int(r['n_shots']) == 0))
print("  paired difference vs 'none' within session (mean; 95% cluster bootstrap over device groups, 2000 reps):")
rng = np.random.RandomState(0)
dgs = sorted({v["none"]["dg"] for v in complete.values()})
def pdiff(sess, c, k):
    return np.array([v[c][k] - v["none"][k] for v in sess if not (np.isnan(v[c][k]) or np.isnan(v["none"][k]))])
for k, lab in (("acc", "instant-hit accuracy (pp)"), ("frags", "frags"), ("dmg", "damage")):
    for c in ("ease_light", "ease_strong", "gan_group0"):
        d = pdiff(complete.values(), c, k) * (100 if k == "acc" else 1)
        if not len(d): continue
        bs = []
        for _ in range(2000):
            pick = rng.choice(len(dgs), len(dgs))
            sel = [v for g in pick for v in complete.values() if v["none"]["dg"] == dgs[g]]
            x = pdiff(sel, c, k) * (100 if k == "acc" else 1)
            if len(x): bs.append(x.mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"   {lab:26s} {c:11s} mean {d.mean():7.2f}  CI [{lo:7.2f}, {hi:7.2f}]  n={len(d)}")
print("  (descriptive; the minimum-advantage criterion in AIMBOT_STUDY_FEASIBILITY.md is evaluated on the locked set only)")

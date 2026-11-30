"""Step 2: deterministic device-group split, frozen BEFORE any feature is computed or model fitted.

Unit of splitting = device group (pseudonymous hwid) across ALL collections 1-3: every session of a
device group, in any collection, goes to the same split. A device group is NOT a verified participant
(one person may use several machines; one machine may be used by several people).

Rule (declared before looking at the resulting coverage; NO re-draw, NO seed search):
  strata   : S_gan  = device groups that have >=1 GAN episode (collections 2/3)
             S_other = all remaining device groups
  within each stratum: sort by SHA-256("gan-aimbots-reanalysis-split-v1|" + dg_pseudonym) ascending
  allocate : first ceil(0.50 n) -> TRAIN (fit features/model),
             next floor(0.25 n) -> CALIBRATION (choose decision thresholds only; never used to fit),
             remainder          -> HELDOUT (locked; not read by smoke test)
Only the pseudonym and a structural attribute (has GAN episodes) are used; no outcome.

Output: device_split.csv (dg pseudonym, stratum, split).  Pseudonyms only.
"""
import collections
import csv
import hashlib
import math
import os

from common import HERE


def main():
    with open(os.path.join(HERE, "episode_index.csv")) as f:
        rows = list(csv.DictReader(f))
    has_gan = collections.defaultdict(bool)
    for r in rows:
        has_gan[r["dg"]] |= r["cond"].startswith("gan")
    strata = {"S_gan": [], "S_other": []}
    for dg, g in has_gan.items():
        strata["S_gan" if g else "S_other"].append(dg)
    out = []
    for name, dgs in strata.items():
        dgs.sort(key=lambda d: hashlib.sha256(("gan-aimbots-reanalysis-split-v1|" + d).encode()).hexdigest())
        n = len(dgs)
        n_tr = math.ceil(0.50 * n)
        n_ca = math.floor(0.25 * n)
        for i, dg in enumerate(dgs):
            s = "train" if i < n_tr else ("calibration" if i < n_tr + n_ca else "heldout")
            out.append(dict(dg=dg, stratum=name, split=s))
    with open(os.path.join(HERE, "device_split.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dg", "stratum", "split"]); w.writeheader(); w.writerows(out)
    sp = {o["dg"]: o["split"] for o in out}
    print("device groups per split and stratum:")
    c = collections.Counter((o["stratum"], o["split"]) for o in out)
    for k in sorted(c):
        print("  ", k, c[k])
    print("\nepisode coverage per split (structure only: collection x condition):")
    cov = collections.Counter((sp[r["dg"]], r["coll"], r["cond"]) for r in rows)
    for k in sorted(cov):
        print("  ", k, cov[k])
    sess = collections.defaultdict(set)
    for r in rows:
        sess[sp[r["dg"]]].add(r["sess"])
    print("\nsessions per split:", {k: len(v) for k, v in sess.items()})
    # integrity: no device group in two splits (by construction) and sessions never straddle
    s2sp = collections.defaultdict(set)
    for r in rows:
        s2sp[r["sess"]].add(sp[r["dg"]])
    print("sessions assigned to >1 split:", sum(len(v) > 1 for v in s2sp.values()))


if __name__ == "__main__":
    main()

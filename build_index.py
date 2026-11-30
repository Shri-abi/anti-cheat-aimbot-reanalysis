"""Step 1: structural index + integrity audit of the released recordings (collections 1-3).

Writes (all pseudonymised, no raw hwid / file names):
  episode_index.csv          structure only: coll, device group, session, episode idx, condition, frames
  private/episode_outcomes.csv   per-episode behaviour/performance fields (shots, hits, frags, ...)
                                 -> read ONLY for development groups by later steps
  build_index_output.txt     integrity audit printed to stdout (tee'd by the runner)
No outcome statistic is printed here.
"""
import collections
import csv
import os
import sys

from common import (COLLECTIONS, EXPECTED, FEATURE_KEYS, HERE, PRIVATE, cond, episode_meta,
                    episode_paths, load_episode, parse_name)

AMMO = {1: 1, 2: 1, 3: 2, 4: 1}   # authors' feature_extraction.py (weapons 5,6 are skipped)
SKIP = {5, 6}


def shots_hits(d):
    shots = hits = 0
    for i in range(1, len(d["ammos"])):
        w = int(d["weapons"][i])
        if w in SKIP or w not in AMMO:
            continue
        if d["ammos"][i - 1] - d["ammos"][i] == AMMO[w]:
            shots += 1
            hits += int(d["damages"][i] != d["damages"][i - 1])
    return shots, hits


def main():
    rows, outs, problems = [], [], collections.Counter()
    key_sets = collections.Counter()
    for coll in COLLECTIONS:
        for p in episode_paths(coll):
            d = load_episode(p)
            m = episode_meta(coll, p, d)
            n = len(d["actions"])
            key_sets[tuple(sorted(d.keys()))] += 1
            missing = [k for k in FEATURE_KEYS if k not in d]
            lens_ok = all(len(d[k]) == n for k in FEATURE_KEYS if k in d)
            hw_name_match = parse_name(p)[0].split("_")[1] == str(d["hwid"])
            act_dim = collections.Counter(len(a) for a in d["actions"])
            shots, hits = shots_hits(d)
            m.update(n_frames=n, frames_key=d.get("frames"), missing_keys=len(missing),
                     lens_ok=int(lens_ok), hwid_matches_filename=int(hw_name_match),
                     action_dims=",".join(map(str, sorted(act_dim))))
            rows.append(m)
            outs.append(dict(coll=coll, sess=m["sess"], ep=m["ep"], cond=m["cond"], dg=m["dg"],
                             n_shots=shots, n_hits=hits,
                             frags_final=d["frags"][-1] if d["frags"] else "",
                             deaths_final=d["deaths"][-1] if d["deaths"] else "",
                             damage_final=d["damages"][-1] if d["damages"] else "",
                             familiarity=d.get("player-fps-familiarity", "")))
    with open(os.path.join(HERE, "episode_index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    os.makedirs(PRIVATE, exist_ok=True)
    with open(os.path.join(PRIVATE, "episode_outcomes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(outs[0].keys())); w.writeheader(); w.writerows(outs)

    print("== key sets across all episode files ==")
    for ks, c in key_sets.items():
        print(c, "files; keys:", list(ks))
    print("\n== per-collection integrity ==")
    for coll in COLLECTIONS:
        R = [r for r in rows if r["coll"] == coll]
        S = collections.defaultdict(list)
        for r in R:
            S[r["sess"]].append(r)
        exp = EXPECTED[coll]
        print(f"\ncollection {coll}: files {len(R)}, sessions {len(S)}, device groups {len({r['dg'] for r in R})}")
        print("  episodes per session:", dict(collections.Counter(len(v) for v in S.values())),
              "(expected", exp["n_files"], ")")
        print("  frames_key == len(actions):", sum(r["frames_key"] == r["n_frames"] for r in R), "of", len(R))
        print("  all per-frame fields same length:", sum(r["lens_ok"] for r in R), "of", len(R),
              "| files missing a required key:", sum(r["missing_keys"] > 0 for r in R),
              "| hwid in JSON == hwid in file name:", sum(r["hwid_matches_filename"] for r in R), "of", len(R))
        print("  action vector sizes:", dict(collections.Counter(r["action_dims"] for r in R)))
        lens = collections.Counter()
        for r in R:
            lens[(r["ep"], r["n_frames"])] += 1
        print("  (episode idx, frames) counts:", dict(sorted(lens.items())))
        # condition order
        order_bad = 0
        pos_counts = collections.defaultdict(collections.Counter)
        incomplete = 0
        sess_conds = []
        for s, v in S.items():
            v = sorted(v, key=lambda r: r["ep"])
            idx = [r["ep"] for r in v]
            if idx != list(range(exp["n_files"])):
                incomplete += 1
            seq = [r["cond"] for r in v]
            sess_conds.append(seq)
            for i, c in enumerate(seq):
                pos_counts[i][c] += 1
            for i, c in enumerate(seq[:len(exp["order"])]):
                if exp["order"][i] != "*" and exp["order"][i] != c:
                    order_bad += 1
        print("  sessions with missing/extra episode indices:", incomplete,
              "| episodes whose condition differs from the scripted order:", order_bad)
        print("  condition by episode position:", {i: dict(c) for i, c in sorted(pos_counts.items())})
        if coll == 3:
            tests = [seq[2:] for seq in sess_conds if len(seq) == 6]
            ok = sum(sorted(t) == sorted(["none", "ease_light", "ease_strong", "gan_group0"]) for t in tests)
            print("  test games: sessions with exactly one of each of the 4 conditions:", ok, "of", len(tests))
            print("  distinct test-order permutations observed:", len({tuple(t) for t in tests}), "of 24 possible")
        # session timestamps are not printed.
    # device groups across collections
    dgs = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows:
        dgs[r["dg"]][r["coll"]].add(r["sess"])
    print("\n== device groups (pseudonymous; NOT verified participants) ==")
    print("distinct device groups overall:", len(dgs))
    print("groups present in >1 collection:", sum(len(v) > 1 for v in dgs.values()))
    print("groups with >1 session (any collection):",
          sum(sum(len(s) for s in v.values()) > 1 for v in dgs.values()))
    print("distribution of sessions per device group:",
          dict(sorted(collections.Counter(sum(len(s) for s in v.values()) for v in dgs.values()).items())))
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            if a < b:
                print(f"  groups in both collection {a} and {b}:",
                      sum(1 for v in dgs.values() if a in v and b in v))


if __name__ == "__main__":
    main()

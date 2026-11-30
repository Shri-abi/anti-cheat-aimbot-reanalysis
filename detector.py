"""Detector components (analysis only): VACNet-style shot-window features + small DNN + decisions.

Re-implementation of the authors' feature_extraction.py / classification.py `dnn` path (itself a
reimplementation from a public talk, NOT Valve's system). No aimbot code is used or run.
See COMPAT.md for every deliberate difference from the authors' code.

Two decision levels are kept separate:
  shot level    : each shot window gets a score; threshold tau_shot chosen on CALIBRATION bona fide shots.
  episode level : an episode (one game) gets one score from its shots; threshold tau_ep chosen on
                  CALIBRATION bona fide EPISODES. Shot-level FPR does not equal episode-level FPR.
"""
import csv
import os

import numpy as np

from common import HERE, cond, episode_paths, load_episode, parse_name, pseudonym

BEFORE, AFTER = int(0.5 * 35), int(0.25 * 35)      # 17 + 8 = 25 frames (authors' defaults)
YAW, PITCH = 4, 5                                   # action indices of aim-angle deltas
AMMO = {1: 1, 2: 1, 3: 2, 4: 1}
SKIP = {5, 6}
GAN = ("gan_group0", "gan_group1")


def read_split():
    with open(os.path.join(HERE, "device_split.csv")) as f:
        return {r["dg"]: r["split"] for r in csv.DictReader(f)}


def read_index():
    with open(os.path.join(HERE, "episode_index.csv")) as f:
        return list(csv.DictReader(f))


def shot_features(d):
    """All shots of an episode -> (X [n,51], shot_frame_idx). Features: yaw deltas, pitch deltas, is_hit.
    Unlike the authors' loop (which drops the first shot when shots_per_feature=1) every shot is kept."""
    am, wp, dm = d["ammos"], d["weapons"], d["damages"]
    yaw = [a[YAW] for a in d["actions"]]
    pit = [a[PITCH] for a in d["actions"]]
    X, idx = [], []
    for i in range(1, len(am)):
        w = int(wp[i])
        if w in SKIP or w not in AMMO:
            continue
        if am[i - 1] - am[i] == AMMO[w]:
            lo, hi = i - BEFORE, i + AFTER
            if lo < 0 or hi > len(yaw):
                continue
            X.append(yaw[lo:hi] + pit[lo:hi] + [int(dm[i] != dm[i - 1])])
            idx.append(i)
    return np.asarray(X, dtype=np.float32).reshape(-1, 2 * (BEFORE + AFTER) + 1), idx


def load_episodes(allowed_splits):
    """Load shot features for episodes whose device group is in `allowed_splits`.
    GUARD: a file is opened only if the index assigns its session to an allowed split, so
    locked held-out recordings are never read by development steps."""
    split = read_split()
    index = read_index()
    sess2dg = {r["sess"]: r["dg"] for r in index}
    out = []
    for coll in (1, 2, 3):
        for p in episode_paths(coll):
            s_raw, ep = parse_name(p)
            ss = pseudonym(f"{coll}:{s_raw}", "ss")
            dg = sess2dg[ss]
            if split[dg] not in allowed_splits:
                continue
            d = load_episode(p)
            assert pseudonym(d["hwid"]) == dg
            X, idx = shot_features(d)
            out.append(dict(coll=coll, sess=ss, dg=dg, ep=ep, cond=cond(d["aimbot"]), split=split[dg],
                            n_frames=len(d["actions"]), X=X,
                            # practice games in collection 3 are long (10 min); flag for later use
                            long_game=len(d["actions"]) > 8000))
    return out


def stack(eps, labels_from=("none", "ease_light", "ease_strong")):
    """Shot matrix for model fitting: bona fide = none, cheating = light/strong. GAN never included."""
    Xs, ys, gs = [], [], []
    for e in eps:
        if e["cond"] not in labels_from or len(e["X"]) == 0:
            continue
        Xs.append(e["X"]); ys += [int(e["cond"] != "none")] * len(e["X"]); gs += [e["dg"]] * len(e["X"])
    return np.vstack(Xs), np.asarray(ys), np.asarray(gs)


class Norm:
    def fit(self, X):
        self.m, self.s = X.mean(0), X.std(0) + 1e-6
        return self

    def __call__(self, X):
        return (X - self.m) / self.s


def train_dnn(X, y, epochs, seed=0, batch=64):
    """Authors' architecture: Linear(512)-ReLU-Linear(512)-ReLU-Linear(2), Adam(weight_decay=1e-2),
    class-weighted CE; CPU instead of CUDA; epochs configurable (authors: 50)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    Xt = torch.from_numpy(X).float()
    yt = torch.from_numpy(y).long()
    w = torch.tensor([y.mean(), (1 - y).mean()], dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 512), torch.nn.ReLU(),
                              torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 2))
    opt = torch.optim.Adam(net.parameters(), weight_decay=1e-2)
    loss = torch.nn.CrossEntropyLoss(weight=w)
    n = len(Xt)
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n - batch + 1, batch):
            b = torch.from_numpy(perm[i:i + batch])
            opt.zero_grad()
            loss(net(Xt[b]), yt[b]).backward()
            opt.step()
    net.eval()

    def score(Xn):
        with torch.no_grad():
            return torch.softmax(net(torch.from_numpy(Xn).float()), 1)[:, 1].numpy()
    return score


def episode_score(shot_scores):
    """Episode score = mean shot score (declared aggregation; one of two rules reported)."""
    return float(np.mean(shot_scores)) if len(shot_scores) else float("nan")


def threshold_at_fpr(neg_scores, fpr):
    """Smallest threshold t such that the fraction of negatives with score >= t is <= fpr."""
    s = np.sort(np.asarray(neg_scores))[::-1]
    k = int(np.floor(fpr * len(s)))          # number of negatives allowed above threshold
    return float(np.nextafter(s[k], np.inf)) if k < len(s) else float(s[-1])


def clopper_pearson(k, n, alpha=0.05):
    from scipy.stats import beta  # noqa  (scipy ships with scikit-learn's requirements)
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)

"""Offline scorer: apply the saved development detector to recorded ViZDoom episode JSON files you own
(same schema as the released data). Analysis only; no game integration, no aimbot code.
usage: score_episode.py episode.json [...]"""
import json, sys, numpy as np, torch
import detector as D
ck = torch.load("model/detector_dev.pt", weights_only=False); th = json.load(open("model/thresholds.json"))
net = torch.nn.Sequential(torch.nn.Linear(51, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 2))
net.load_state_dict(ck["state"]); net.eval()
for p in sys.argv[1:]:
    d = json.load(open(p)); X, _ = D.shot_features(d)
    if not len(X): print(p, "no usable shots"); continue
    with torch.no_grad(): s = torch.softmax(net(torch.from_numpy((X - ck["mean"]) / ck["std"]).float()), 1)[:, 1].numpy()
    m = float(s.mean())
    print(f"{p}: shots {len(s)}  shot-flag share {(s >= th['tau_shot']).mean():.2f}  episode score {m:.3f}  "
          f"{'FLAG' if m >= th['tau_episode_mean'] else 'no flag'} (threshold {th['tau_episode_mean']:.3f}; "
          f"calibrated on {th['n_cal_negative_episodes']} bona fide episodes — coarse)")

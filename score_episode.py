import argparse
import json
import os

import numpy as np
import torch

import detector as D

HERE = os.path.dirname(os.path.abspath(__file__))


def load(model_dir):
    ck = torch.load(os.path.join(model_dir, 'detector_dev.pt'), weights_only=False)
    th = json.load(open(os.path.join(model_dir, 'thresholds.json')))
    net = torch.nn.Sequential(torch.nn.Linear(51, 512), torch.nn.ReLU(), torch.nn.Linear(512, 512), torch.nn.ReLU(), torch.nn.Linear(512, 2))
    net.load_state_dict(ck['state'])
    net.eval()
    return net, ck, th


def score(path, net, ck, th):
    X, _ = D.shot_features(json.load(open(path)))
    if not len(X):
        return f'{path}: no usable shots'
    with torch.no_grad():
        s = torch.softmax(net(torch.from_numpy((X - ck['mean']) / ck['std']).float()), 1)[:, 1].numpy()
    m = float(s.mean())
    verdict = 'FLAG' if m >= th['tau_episode_mean'] else 'no flag'
    return f"{path}: shots {len(s)}  shot-flag share {(s >= th['tau_shot']).mean():.2f}  episode score {m:.3f}  {verdict} (threshold {th['tau_episode_mean']:.3f}; calibrated on {th['n_cal_negative_episodes']} bona fide episodes, coarse)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default=os.path.join(HERE, 'model'))
    ap.add_argument('recordings', nargs='+')
    a = ap.parse_args()
    if not os.path.exists(os.path.join(a.model_dir, 'detector_dev.pt')):
        raise SystemExit(f'no checkpoint in {a.model_dir}; see README (Checkpoint)')
    net, ck, th = load(a.model_dir)
    for p in a.recordings:
        print(score(p, net, ck, th))


if __name__ == '__main__':
    main()

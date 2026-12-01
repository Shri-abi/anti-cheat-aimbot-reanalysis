import json
import os
import sys

import numpy as np


def episode(n_frames, shot_frames, seed=0):
    rng = np.random.RandomState(seed)
    actions = [[0, 0, 0, 0, float(rng.normal(0, 2)), float(rng.normal(0, 1)), 0, 0, 0, 0, 0] for _ in range(n_frames)]
    ammos = [50] * n_frames
    for f in shot_frames:
        for i in range(f, n_frames):
            ammos[i] -= 1
    return dict(timestamp=0, hwid=0, aimbot=None, actions=actions, ammos=ammos, damages=[0] * n_frames,
                weapons=[2] * n_frames, frags=[0] * n_frames, deaths=[0] * n_frames,
                velocities=[[0, 0, 0]] * n_frames, enemy_bbs=[[]] * n_frames, enemy_vels=[[]] * n_frames, frames=[])


def main(out):
    os.makedirs(out, exist_ok=True)
    json.dump(episode(300, [100]), open(os.path.join(out, 'synthetic_one_shot.json'), 'w'))
    json.dump(episode(300, []), open(os.path.join(out, 'synthetic_zero_shot.json'), 'w'))
    json.dump(episode(1200, list(range(60, 1100, 40))), open(os.path.join(out, 'synthetic_many_shots.json'), 'w'))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'synthetic_recordings')

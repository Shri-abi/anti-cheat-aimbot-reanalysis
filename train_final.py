import json, os, sys, numpy as np, torch
import detector as D
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
eps = D.load_episodes({'train', 'calibration'})
assert all((e['split'] != 'heldout' for e in eps))
tr = [e for e in eps if e['split'] == 'train']
ca = [e for e in eps if e['split'] == 'calibration']
X, y, _ = D.stack(tr)
nm = D.Norm().fit(X)
torch.manual_seed(seed)
f = D.train_dnn(nm(X), y, epochs, seed)
net = [c.cell_contents for c in f.__closure__ if hasattr(c.cell_contents, 'state_dict')][0]
neg = np.concatenate([f(nm(e['X'])) for e in ca if e['cond'] == 'none'])
neg_ep = [D.episode_score(f(nm(e['X']))) for e in ca if e['cond'] == 'none' and len(e['X'])]
th = dict(tau_shot=D.threshold_at_fpr(neg, 0.01), tau_episode_mean=D.threshold_at_fpr(neg_ep, 0.05), shot_fpr_target=0.01, episode_fpr_target=0.05, n_cal_negative_episodes=len(neg_ep), epochs=epochs, seed=seed, trained_on='TRAIN device groups, none vs light/strong, no GAN', caveat='development model; episode FPR resolution = 1/%d; lab data from a 1993 game; not validated on held-out' % len(neg_ep))
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
os.makedirs(MODEL, exist_ok=True)
torch.save(dict(state=net.state_dict(), mean=nm.m, std=nm.s), os.path.join(MODEL, 'detector_dev.pt'))
json.dump(th, open(os.path.join(MODEL, 'thresholds.json'), 'w'), indent=1)
print(json.dumps(th, indent=1))

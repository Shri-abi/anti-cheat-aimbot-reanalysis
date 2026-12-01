import collections
import csv
import hashlib
import math
import os
from common import HERE

def main():
    with open(os.path.join(HERE, 'episode_index.csv')) as f:
        rows = list(csv.DictReader(f))
    has_gan = collections.defaultdict(bool)
    for r in rows:
        has_gan[r['dg']] |= r['cond'].startswith('gan')
    strata = {'S_gan': [], 'S_other': []}
    for dg, g in has_gan.items():
        strata['S_gan' if g else 'S_other'].append(dg)
    out = []
    for name, dgs in strata.items():
        dgs.sort(key=lambda d: hashlib.sha256(('gan-aimbots-reanalysis-split-v1|' + d).encode()).hexdigest())
        n = len(dgs)
        n_tr = math.ceil(0.5 * n)
        n_ca = math.floor(0.25 * n)
        for i, dg in enumerate(dgs):
            s = 'train' if i < n_tr else 'calibration' if i < n_tr + n_ca else 'heldout'
            out.append(dict(dg=dg, stratum=name, split=s))
    with open(os.path.join(HERE, 'device_split.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['dg', 'stratum', 'split'])
        w.writeheader()
        w.writerows(out)
    sp = {o['dg']: o['split'] for o in out}
    print('device groups per split and stratum:')
    c = collections.Counter(((o['stratum'], o['split']) for o in out))
    for k in sorted(c):
        print('  ', k, c[k])
    print('\nepisode coverage per split (structure only: collection x condition):')
    cov = collections.Counter(((sp[r['dg']], r['coll'], r['cond']) for r in rows))
    for k in sorted(cov):
        print('  ', k, cov[k])
    sess = collections.defaultdict(set)
    for r in rows:
        sess[sp[r['dg']]].add(r['sess'])
    print('\nsessions per split:', {k: len(v) for k, v in sess.items()})
    s2sp = collections.defaultdict(set)
    for r in rows:
        s2sp[r['sess']].add(sp[r['dg']])
    print('sessions assigned to >1 split:', sum((len(v) > 1 for v in s2sp.values())))
if __name__ == '__main__':
    main()

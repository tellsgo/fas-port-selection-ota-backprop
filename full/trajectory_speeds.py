"""Speed distribution of the trajectories of the Chicago scene (Section on the simulation setup: "about 9 m/s").

Reads the velocity field of every step of every trajectory in xyz_paths.json, overall and per base station.
usage: CHICAGO_DIR=... python full/trajectory_speeds.py [out.json]
"""
import json, os, sys
import numpy as np

S = os.environ['CHICAGO_DIR']
paths = json.load(open(os.path.join(S, 'xyz_paths.json')))['paths']
def stats(v):
    v = np.asarray(v, float)
    return {'n_steps': int(v.size), 'median_mps': float(np.median(v)), 'p10_mps': float(np.quantile(v, .1)), 'p90_mps': float(np.quantile(v, .9))}
sp = {}
for p in paths:
    sp.setdefault(p['bs_id'], []).extend(float(np.linalg.norm(s['velocity'])) for s in p['steps'])
out = {'all': stats(sum(sp.values(), [])), **{f'bs{b}': stats(v) for b, v in sorted(sp.items())}}
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], 'w'), indent=1)

"""Median number of traced paths per forward position (Section on unsurveyed positions, scattering case).

Reads the field NP written by full/gen_real3_data.py (number of paths with nonzero power at the forward position).
usage: python full/path_counts.py out.json data/bs2_scat0.npz data/bs2_scat03.npz [data/bs1_scat0.npz ...]
"""
import json, os, sys
import numpy as np

out = {}
for p in sys.argv[2:]:
    NP = np.load(p)['NP']
    out[os.path.basename(p).replace('.npz', '')] = {'n_queries': int(NP.size), 'median_paths': float(np.median(NP))}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], 'w'), indent=1)

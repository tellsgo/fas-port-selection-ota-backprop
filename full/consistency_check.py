"""Spatial-consistency check of the ray-traced channels (Section "Consistency Checks of the Ray-Traced Channels").

50 random trajectory positions of the high site; each receiver is displaced by 0.01, 0.05 and 0.25 wavelengths in a
random horizontal direction, all traced in one solver call. Reports the median over positions of
s = Re(h_x' conj(h_x)) / |h_x|^2 with the carrier phase included, for specular (diffuse=False) and diffuse tracing.
The ray tracer is not bit-reproducible, so a rerun matches the reference statistically.

usage: CHICAGO_DIR=... python full/consistency_check.py [out.json]
"""
import os, sys, json, time
import numpy as np
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import mitsuba as mi; mi.set_variant("llvm_ad_mono_polarized")
from sionna.rt import load_scene, PlanarArray, Transmitter, Receiver, PathSolver

S = os.environ["CHICAGO_DIR"].rstrip("/") + "/"
fc = 3.5e9; lam = 3e8 / fc
cfg = json.load(open(S + "scene_config.json"))
traj = [p for p in json.load(open(S + "xyz_paths.json"))["paths"] if p["bs_id"] == 1]
rng = np.random.default_rng(1)
scene = load_scene(S + "01chicago.xml"); scene.frequency = fc
for arr in ("tx_array", "rx_array"):
    setattr(scene, arr, PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V"))
bs = cfg["base_stations"][0]; scene.add(Transmitter("tx", position=bs["position"]))
X = []
for _ in range(50):
    p = traj[rng.integers(len(traj))]; X.append(np.array(p["steps"][rng.integers(16)]["xyz"]))
offs = [0.0, 0.01, 0.05, 0.25]
pts = []
for x in X:
    a = rng.uniform(0, 2 * np.pi); e = np.array([np.cos(a), np.sin(a), 0.0])
    for o in offs:
        pts.append(x + o * lam * e)
for i, q in enumerate(pts):
    scene.add(Receiver(f"rx{i}", position=q.tolist()))
out = {"offsets_lambda": offs[1:], "n_positions": 50}
for diffuse in [False, True]:
    t0 = time.time()
    P = PathSolver()(scene, max_depth=5, diffuse_reflection=diffuse, diffraction=True, edge_diffraction=True, seed=7)
    ar, ai = P.a; A = (np.array(ar) + 1j * np.array(ai)).reshape(len(pts), -1); T = np.array(P.tau).reshape(len(pts), -1)
    h = (A * np.exp(-2j * np.pi * fc * T)).sum(1).reshape(50, len(offs))
    rho = np.real(h[:, 1:] * np.conj(h[:, :1])) / np.abs(h[:, :1]) ** 2
    out[f"diffuse_{diffuse}"] = {"median_s": np.median(rho, 0).tolist(), "min_s": rho.min(0).tolist(),
                                 "median_paths": float(np.median((np.abs(A) > 0).sum(1))), "solve_s": round(time.time() - t0, 1)}
    print("diffuse", diffuse, "median s at", offs[1:], np.round(np.median(rho, 0), 3), flush=True)
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)

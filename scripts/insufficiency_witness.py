"""Counterexample of the section "The Second Moment Does Not Rank Ports in General".

Two planar angular spectra with the same second moment C = I/2: four equal plane waves
along the axes (+-x, +-y) and the same four rotated by 45 degrees. For a residual
displacement r (in wavelengths) the mean correlation is c(r) = sum_i w_i cos(2 pi r . u_i).
The forward position is fixed; the four candidate ports have the residuals below.
Both spectra share every second-order statistic, yet they rank the candidates differently.

usage: python scripts/insufficiency_witness.py [out.json] [reference.json]
"""
import json, sys
import numpy as np

RESIDUALS = np.array([[0.25, 0.0], [-0.95, 0.0],
                      [-0.35, 0.6 * np.sqrt(3)], [-0.35, -0.6 * np.sqrt(3)]])


def spectrum(rot_deg):
    a = np.deg2rad(rot_deg + np.array([0.0, 90.0, 180.0, 270.0]))
    return np.c_[np.cos(a), np.sin(a)], np.full(4, 0.25)


def mean_corr(u, w, r):
    return (w[None, :] * np.cos(2 * np.pi * r @ u.T)).sum(1)


def main():
    ua, wa = spectrum(0.0); ur, wr = spectrum(45.0)
    Ca = (wa[:, None, None] * np.einsum('ni,nj->nij', ua, ua)).sum(0)
    Cr = (wr[:, None, None] * np.einsum('ni,nj->nij', ur, ur)).sum(0)
    assert np.allclose(Ca, np.eye(2) / 2) and np.allclose(Cr, np.eye(2) / 2)
    out = {"D": RESIDUALS[0].tolist(), "residuals": RESIDUALS.tolist(),
           "c_axes": mean_corr(ua, wa, RESIDUALS).tolist(),
           "c_rot45": mean_corr(ur, wr, RESIDUALS).tolist(), "C_both": "I/2"}
    print("mu_1 (axes):  ", np.round(out["c_axes"], 3))
    print("mu_2 (rot45): ", np.round(out["c_rot45"], 3))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    if len(sys.argv) > 2:
        ref = json.load(open(sys.argv[2])); ok = True
        for k in ("c_axes", "c_rot45"):
            for i, (a, b) in enumerate(zip(out[k], ref[k])):
                p = abs(a - b) < 1e-12; ok &= p
                print(f"  [{'PASS' if p else 'FAIL'}] {k}[{i}]: rerun {a:.6f}, reference {b:.6f}")
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()

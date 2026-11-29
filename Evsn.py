"""
Plot magnetic-energy spectrum E_n vs radial (Chebyshev) mode number n at several times.

Reads the 'Bc' task (coefficient layout) written by your Dedalus script:
    snapshots.add_task(B, scales=dealias, name='Bc', layout='c')

E_n = sum over vector components and spherical-harmonic degrees l of |coefficient|^2.

How to read it:
  * A well-resolved radial direction shows coefficients falling steadily with n
    (roughly a straight line on this semilog plot) down to a floor near machine precision.
  * If the tail at the highest n is flat or RISING in time, the radial direction is
    under-resolved or something is amplifying radial noise (e.g. the wrong-signed or
    unconstrained fourth-order term, or missing boundary conditions).
Compare with plot_E_vs_l.py at the same times to see whether the problem is radial or angular.
"""
import glob
import re
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

# ---- settings -------------------------------------------------------------
PATTERN = "snapshots/*.h5"
NUM_CURVES = 6
SAVE_AS = "E_vs_n.png"
# ---------------------------------------------------------------------------


def set_number(fn):
    m = re.search(r"_s(\d+)", fn)
    return int(m.group(1)) if m else 0


files = sorted(glob.glob(PATTERN), key=set_number)
if any(re.search(r"_p\d+\.h5$", f) for f in files):
    sys.exit("Per-process files found. Merge first:\n"
             "    python3 -m dedalus merge_procs snapshots\n"
             "then rerun this script.")
if not files:
    sys.exit(f"No files match {PATTERN}")

times, blocks = [], []
for fn in files:
    with h5py.File(fn, "r") as f:
        times.append(f["scales/sim_time"][:])
        blocks.append(f["tasks/Bc"][:])
t = np.concatenate(times)
bc = np.concatenate(blocks)          # (nt, ncomp, nphi, nl, nr)
print("Bc shape (time, comp, phi, l, n):", bc.shape)

# Energy per radial mode: sum over components (1), phi (2), l (3)
E_n = np.sum(np.abs(bc) ** 2, axis=(1, 2, 3))   # (nt, nr)

ok = np.all(np.isfinite(E_n), axis=1)
if not ok.all():
    print(f"Dropping {np.sum(~ok)} non-finite snapshots (run probably blew up).")
t, E_n = t[ok], E_n[ok]

nt, nr = E_n.shape
n = np.arange(nr)
idx = np.unique(np.linspace(0, nt - 1, NUM_CURVES).astype(int))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(idx)))

fig, ax = plt.subplots(figsize=(7, 5))
for c, i in zip(colors, idx):
    y = np.where(E_n[i] > 0, E_n[i], np.nan)
    ax.semilogy(n, y, color=c, label=f"t = {t[i]:.2e}")

ax.set_xlabel("radial (Chebyshev) mode number $n$")
ax.set_ylabel(r"$E_n$ (coefficient-space, arb. units)")
ax.set_title("Magnetic energy spectrum vs radial mode $n$")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(SAVE_AS, dpi=200)
print(f"Saved {SAVE_AS}")

# Quick diagnostic: how much energy sits in the top 1/8 of radial modes?
last = E_n[-1]
tail = last[-max(nr // 8, 1):].max() / last.max()
first_tail = E_n[0][-max(nr // 8, 1):].max() / E_n[0].max()
print(f"High-n tail / peak: first time {first_tail:.2e}, last time {tail:.2e}  "
      "(a tail that grows in time points to radial noise)")
plt.show()
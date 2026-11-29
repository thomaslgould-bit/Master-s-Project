"""
Plot magnetic-energy spectrum E_l vs spherical-harmonic degree l at several times.

Reads the 'Bc' task (coefficient layout) written by your Dedalus script:
    snapshots.add_task(B, scales=dealias, name='Bc', layout='c')

E_l = sum over vector components and radial modes n of |coefficient|^2.
This is a coefficient-space proxy for the energy, not the exact r^2 dr-weighted
poloidal + toroidal E_l from the plan, but it is the right shape to show
where energy sits in l and whether the high-l tail is blowing up.
"""
import glob
import re
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

# ---- settings -------------------------------------------------------------
PATTERN = "snapshots/*.h5"   # where Dedalus wrote the files
NUM_CURVES = 6               # how many times to draw
SHOW_REFERENCE_SLOPE = False  # dashed l^-2 guide line (a reference, not a fit)
SAVE_AS = "E_vs_l.png"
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

# Energy per l: sum over components (axis 1), phi (axis 2), radial modes (axis 4)
E_l = np.sum(np.abs(bc) ** 2, axis=(1, 2, 4))   # (nt, nl)

ok = np.all(np.isfinite(E_l), axis=1)
if not ok.all():
    print(f"Dropping {np.sum(~ok)} non-finite snapshots (run probably blew up).")
t, E_l = t[ok], E_l[ok]

nt, nl = E_l.shape
l = np.arange(nl)
idx = np.unique(np.linspace(0, nt - 1, NUM_CURVES).astype(int))
colors = plt.cm.viridis(np.linspace(0, 0.9, len(idx)))

fig, ax = plt.subplots(figsize=(7, 5))
for c, i in zip(colors, idx):
    y = E_l[i, 1:]                       # skip l = 0 (zero for div-free B, breaks log axis)
    y = np.where(y > 0, y, np.nan)
    ax.loglog(l[1:], y, color=c, label=f"t = {t[i]:.2e}")

if SHOW_REFERENCE_SLOPE and nl > 3:
    ref = E_l[idx[-1], 2] * (l[1:] / 2.0) ** -2.0
    ax.loglog(l[1:], ref, "k--", lw=1, label=r"reference $l^{-2}$")

ax.set_xlabel("spherical harmonic degree $l$")
ax.set_ylabel(r"$E_l$ (coefficient-space, arb. units)")
ax.set_title("Magnetic energy spectrum vs $l$")
ax.legend(fontsize=8)
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(SAVE_AS, dpi=200)
print(f"Saved {SAVE_AS}")

# Quick diagnostic: is the high-l tail rising at the last time?
last = E_l[-1]
tail = last[-max(nl // 8, 1):].max() / last[1:].max()
print(f"High-l tail / peak at last time: {tail:.2e}  "
      "(close to 1, or growing in time, means angular noise)")
plt.show()
"""
ln_control_region.py - Logarithmic plot used to choose the control region (Fig. results2).

Plots ln(N) of the decay-time histogram, fits a straight line to the early,
decay-dominated part (t < 6 us) and marks the start of the control region
with a vertical dotted line. Bins with N = 0 (ln undefined) are marked separately.

Outputs:  <output>_ln.png   - the ln(N) plot used in the report
          <output>_scan.png - mean counts per bin vs. control-region start
                              (exploratory, not used in the final report)
          <output>.png      - both panels combined

Usage:  CTRL=13200 python3 ln_control_region.py data1 data2 ... output.png
        CTRL = start of the control region in ns (default 13200)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

files = sys.argv[1:-1]
out = sys.argv[-1]

# --- read data (values >= 40000 are timeouts) ---
t = []
for f in files:
    with open(f) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 2 and int(p[0]) < 40000:
                t.append(int(p[0]))
t = np.array(t)

import os
tmin, tmax, bw = 300, 20000, 300
CTRL = int(os.environ.get("CTRL", "13200"))
edges = np.arange(tmin, tmax + bw, bw)
N, _ = np.histogram(t[(t > tmin) & (t < tmax)], bins=edges)
c = 0.5 * (edges[1:] + edges[:-1])

# --- ln(N) with error 1/sqrt(N); empty bins cannot be shown ---
nz = N > 0
lnN = np.log(N[nz])
lnN_err = 1 / np.sqrt(N[nz])

# --- straight-line fit to the early, clearly exponential part ---
early = nz & (c < 6000)
def line(x, a, b):
    return a - x / b
p, cov = curve_fit(line, c[early], np.log(N[early]), sigma=1 / np.sqrt(N[early]),
                   absolute_sigma=True, p0=[6, 2000])
lnA, tau = p

# --- background level vs. start of the control region ---
starts = np.arange(6000, 18001, 300)
B_vals, B_errs = [], []
for s in starts:
    m = c > s
    B_vals.append(N[m].mean())
    B_errs.append(np.sqrt(N[m].sum()) / m.sum())
B_vals, B_errs = np.array(B_vals), np.array(B_errs)


print(f"early-region line: tau = {tau/1000:.3f} us, ln(A) = {lnA:.2f}")
for s, b, e in zip(starts[::5], B_vals[::5], B_errs[::5]):
    print(f"  control region from {s:5d} ns: B = {b:.2f} +- {e:.2f}")

# --- plot ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

ax1.errorbar(c[nz], lnN, yerr=lnN_err, fmt="o", ms=3, color="#1B3550",
             elinewidth=0.8, capsize=1.5, label=r"$\ln N$ (data, error $1/\sqrt{N}$)")
xx = np.linspace(tmin, tmax, 400)
ax1.plot(xx, line(xx, *p), color="#D9480F", lw=1.8,
         label=rf"Exponential from early fit ($\tau$ = {tau/1000:.2f} $\mu$s)")
ax1.axvline(CTRL, color="gray", ls=":", lw=1.2,
            label=f"Start of control region: {CTRL/1000:.1f} $\\mu$s")
for x in c[~nz]:
    ax1.plot(x, -0.35, marker="|", color="#C92A2A", ms=6)
ax1.plot([], [], marker="|", ls="none", color="#C92A2A", label="Empty bins (ln 0 undefined)")
ax1.set_xlim(0, tmax); ax1.set_ylim(-0.6, 6.5)
ax1.set_xlabel("Decay time [ns]"); ax1.set_ylabel(r"$\ln(N)$")
ax1.set_title(r"Logarithm of the decay-time histogram")
ax1.grid(alpha=0.3, lw=0.5); ax1.legend(fontsize=8.5, loc="upper right")

ax2.errorbar(starts, B_vals, yerr=B_errs, fmt="o", ms=3, color="#1B3550",
             elinewidth=0.8, capsize=1.5)
ax2.axvline(CTRL, color="gray", ls=":", lw=1.2,
            label=f"Chosen start: {CTRL/1000:.1f} $\\mu$s")
ax2.set_xlabel("Start of control region [ns]")
ax2.set_ylabel("Mean counts per bin in control region")
ax2.set_title("Background estimate vs. start of control region")
ax2.grid(alpha=0.3, lw=0.5); ax2.legend(fontsize=9)

fig.tight_layout()
fig.savefig(out)

# --- separate figures: ln plot and background scan ---
base = out.rsplit(".", 1)[0]
f1, a = plt.subplots(figsize=(8, 5), dpi=200)
a.errorbar(c[nz], lnN, yerr=lnN_err, fmt="o", ms=3, color="#1B3550",
           elinewidth=0.8, capsize=1.5, label=r"$\ln N$ (data, error $1/\sqrt{N}$)")
a.plot(xx, line(xx, *p), color="#D9480F", lw=1.8,
       label=rf"Exponential from early fit ($\tau$ = {tau/1000:.2f} $\mu$s)")
a.axvline(CTRL, color="gray", ls=":", lw=1.2, label=f"Start of control region: {CTRL/1000:.1f} $\\mu$s")
for xe in c[~nz]:
    a.plot(xe, -0.35, marker="|", color="#C92A2A", ms=6)
a.plot([], [], marker="|", ls="none", color="#C92A2A", label="Empty bins (ln 0 undefined)")
a.set_xlim(0, tmax); a.set_ylim(-0.6, 6.5)
a.set_xlabel("Decay time [ns]"); a.set_ylabel(r"$\ln(N)$")
a.set_title("Logarithm of the decay-time histogram")
a.grid(alpha=0.3, lw=0.5); a.legend(fontsize=8.5, loc="upper right")
f1.tight_layout(); f1.savefig(base + "_ln.png")

f2, a = plt.subplots(figsize=(8, 5), dpi=200)
a.errorbar(starts, B_vals, yerr=B_errs, fmt="o", ms=3, color="#1B3550", elinewidth=0.8, capsize=1.5)
a.axvline(CTRL, color="gray", ls=":", lw=1.2, label=f"Chosen start: {CTRL/1000:.1f} $\\mu$s")
a.set_xlabel("Start of control region [ns]"); a.set_ylabel("Mean counts per bin in control region")
a.set_title("Background estimate vs. start of control region")
a.grid(alpha=0.3, lw=0.5); a.legend(fontsize=9)
f2.tight_layout(); f2.savefig(base + "_scan.png")

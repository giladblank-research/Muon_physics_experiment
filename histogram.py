"""
histogram.py - Decay-time histogram (Fig. results1).

Reads the raw data files, discards timeouts (values >= 40000), keeps decay
candidates with 300 ns < t < 20000 ns, and plots them in 300 ns bins with
Poisson error bars sqrt(N).

Usage:  python3 histogram.py data1 data2 ... output.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

files = sys.argv[1:-1]
out = sys.argv[-1]

t = []
for f in files:
    with open(f) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 2:
                continue
            v = int(parts[0])
            if v < 40000:          # values >= 40000 encode timeouts
                t.append(v)
t = np.array(t)

tmin, tmax, bw = 300, 20000, 300
sel = t[(t > tmin) & (t < tmax)]
edges = np.arange(tmin, tmax + bw, bw)
counts, _ = np.histogram(sel, bins=edges)
centers = 0.5 * (edges[1:] + edges[:-1])
err = np.sqrt(counts)

print(f"all decay records: {len(t)}")
print(f"in {tmin}<t<{tmax} ns: {len(sel)}")
print(f"bins: {len(counts)}, max bin: {counts.max()}, first bins: {counts[:6].tolist()}")
print(f"mean counts/bin for t>12000 ns: {counts[centers > 12000].mean():.2f}")

fig, ax = plt.subplots(figsize=(8, 5), dpi=200)
ax.bar(centers, counts, width=bw * 0.92, color="#4C8CBF", edgecolor="#2F5F87",
       linewidth=0.5, label="Muon decay candidates")
ax.errorbar(centers, counts, yerr=err, fmt="none", ecolor="#1B3550",
            elinewidth=0.8, capsize=1.5, label=r"Poisson error $\sqrt{N}$")
ax.set_xlim(0, tmax)
ax.set_ylim(bottom=0)
ax.set_xlabel("Decay time [ns]")
ax.set_ylabel("Number of events")
ax.set_title(f"Muon Decay-Time Histogram\n{tmin} ns < t < {tmax} ns, bin width = {bw} ns",
             fontsize=11)
ax.grid(alpha=0.3, linewidth=0.5)
ax.legend()
fig.tight_layout()
fig.savefig(out)

"""
exp_fit.py - Exponential fit and observed lifetime (Figs. results6, results7).

1. Takes B as the mean count per bin in the control region (CTRL < t < 20 us),
   i.e. the constant-model background, with uncertainty sqrt(sum N)/n.
2. Fits N(t) = a0 * exp(-a1 * t) + B to the signal region (t < CTRL) with B
   fixed, excluding the first SKIP bins (short-time electronic effects).
   The fit is a Poisson maximum-likelihood fit; uncertainties from the Hessian.
3. Gives tau_obs = 1/a1. The background uncertainty is propagated by refitting
   with B +- 1 sigma and is combined in quadrature with the statistical one.
4. Prints chi2_red and the p-value of the fit.

Outputs:  <output>_fit.png       - histogram with fit and background line
          <output>_residuals.png - residuals N - N_fit [counts]
          <output>.png           - both panels combined

Usage:  CTRL=13200 SKIP=2 python3 exp_fit.py data1 data2 ... output.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize, curve_fit
from scipy.stats import chi2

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
split = int(os.environ.get("CTRL", "13200"))
skip = int(os.environ.get("SKIP", "2"))   # first bins excluded from the fit
edges = np.arange(tmin, tmax + bw, bw)
N, _ = np.histogram(t[(t > tmin) & (t < tmax)], bins=edges)
c = 0.5 * (edges[1:] + edges[:-1])

# --- background: constant from control region (Poisson ML = mean) ---
ctrl = c > split
B = N[ctrl].mean()
B_err = np.sqrt(N[ctrl].sum()) / ctrl.sum()

sig = (c < split) & (np.arange(len(c)) >= skip)
fit_start = edges[skip]
x, n = c[sig] / 1000.0, N[sig]          # time in microseconds

def model(x, a0, a1, B=B):
    return a0 * np.exp(-a1 * x) + B

# --- main fit: Poisson maximum likelihood, B fixed ---
def nll(p, Bfix):
    mu = model(x, p[0], p[1], Bfix)
    if np.any(mu <= 0) or p[1] <= 0:
        return 1e12
    return np.sum(mu - n * np.log(mu))

def fit_ml(Bfix):
    r = minimize(nll, [800, 0.5], args=(Bfix,), method="Nelder-Mead",
                 options={"xatol": 1e-9, "fatol": 1e-11, "maxiter": 20000})
    return r.x

p = fit_ml(B)
# errors from numerical Hessian
eps = np.array([1e-2, 1e-6])
H = np.zeros((2, 2))
for i in range(2):
    for j in range(2):
        d = np.zeros(2); e = np.zeros(2); d[i] = eps[i]; e[j] = eps[j]
        H[i, j] = (nll(p + d + e, B) - nll(p + d - e, B) - nll(p - d + e, B)
                   + nll(p - d - e, B)) / (4 * eps[i] * eps[j])
perr = np.sqrt(np.diag(np.linalg.inv(H)))
a0, a1 = p
a0_e, a1_e = perr

mu = model(x, a0, a1)
chisq = np.sum((n - mu) ** 2 / mu)       # Pearson chi2, model variance
ndf = len(n) - 2
pval = chi2.sf(chisq, ndf)

# systematic from the background uncertainty: refit with B +- sigma_B
a1_up = fit_ml(B + B_err)[1]
a1_dn = fit_ml(B - B_err)[1]
a1_sys = 0.5 * abs(a1_up - a1_dn)

# lifetime from the rate: tau = 1/a1, sigma_tau = sigma_a1 / a1^2
tau = 1 / a1
tau_e = a1_e / a1 ** 2
tau_sys = a1_sys / a1 ** 2

print(f"Background (control region {split/1000:.1f}-{tmax/1000:.0f} us): B = {B:.3f} +- {B_err:.3f} counts/bin")
print(f"Fit region: {fit_start}-{split} ns (first {skip} bins excluded), {len(n)} bins, {n.sum()} events")
print(f"a0 = {a0:.1f} +- {a0_e:.1f} counts/bin")
print(f"a1 = {a1:.4f} +- {a1_e:.4f} (stat) +- {a1_sys:.4f} (B) 1/us")
print(f"tau_obs = 1/a1 = {tau:.4f} +- {tau_e:.4f} (stat) +- {tau_sys:.4f} (B) us")
a1_tot = np.hypot(a1_e, a1_sys); tau_tot = np.hypot(tau_e, tau_sys)
print(f"combined: a1 = {a1:.4f} +- {a1_tot:.4f} 1/us, tau_obs = {tau:.3f} +- {tau_tot:.3f} us")
print(f"chi2/ndf = {chisq:.2f}/{ndf} = {chisq/ndf:.3f},  p = {pval:.3f}")

# --- plot: fit + residuals ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), dpi=200, sharex=True,
                               gridspec_kw={"height_ratios": [3, 1.2]})
excl = np.arange(len(c)) < skip
ax1.bar(c[~excl], N[~excl], width=bw * 0.92, color="#4C8CBF", edgecolor="#2F5F87", lw=0.5,
        label="Muon decay candidates")
ax1.bar(c[excl], N[excl], width=bw * 0.92, color="#ADB5BD", edgecolor="#868E96", lw=0.5,
        label=f"Excluded from fit (first {skip} bins)")
ax1.errorbar(c, N, yerr=np.sqrt(N), fmt="none", ecolor="#1B3550", elinewidth=0.8, capsize=1.5,
             label=r"Poisson error $\sqrt{N}$")
xx = np.linspace(fit_start, split, 500)
ax1.plot(xx, model(xx / 1000, a0, a1), color="#D9480F", lw=2,
         label=(rf"Fit $N(t)=a_0e^{{-a_1 t}}+B$" "\n"
                rf"$a_1={a1:.4f}\pm{a1_tot:.4f}\,\mu$s$^{{-1}}$, $a_0={a0:.0f}\pm{a0_e:.0f}$" "\n"
                rf"$\tau_{{obs}}=1/a_1={tau:.3f}\pm{tau_tot:.3f}\,\mu$s" "\n"
                rf"$\chi^2_{{red}}={chisq/ndf:.2f}$, $p={pval:.2f}$"))
ax1.axhline(B, color="#2B8A3E", ls="--", lw=1.5,
            label=rf"Background $B={B:.2f}\pm{B_err:.2f}$ (fixed)")
ax1.axvline(split, color="gray", ls=":", lw=1.2)
ax1.text(split + 200, 60, "control region", color="gray", fontsize=9)
ax1.set_xlim(0, tmax); ax1.set_ylim(bottom=0)
ax1.set_ylabel("Number of events per bin")
ax1.set_title("Exponential fit to the muon decay-time histogram (bin width = 300 ns)")
ax1.grid(alpha=0.3, lw=0.5); ax1.legend(fontsize=8.5, loc="upper right")

res = (n - mu) / np.sqrt(mu)
ax2.axhline(0, color="gray", lw=1)
ax2.axhspan(-1, 1, color="#4C8CBF", alpha=0.12)
ax2.plot(c[sig], res, "o", ms=3.5, color="#1B3550")
ax2.set_ylabel("Pearson residual\n" r"$(N-\mu)/\sqrt{\mu}$")
ax2.set_xlabel("Decay time [ns]")
ax2.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(out)

# --- separate figures: fit and residuals ---
base = out.rsplit(".", 1)[0]
f1, a = plt.subplots(figsize=(9, 5.5), dpi=200)
a.bar(c[~excl], N[~excl], width=bw * 0.92, color="#4C8CBF", edgecolor="#2F5F87", lw=0.5,
      label="Muon decay candidates")
a.bar(c[excl], N[excl], width=bw * 0.92, color="#ADB5BD", edgecolor="#868E96", lw=0.5,
      label=f"Excluded from fit (first {skip} bins)")
a.errorbar(c, N, yerr=np.sqrt(N), fmt="none", ecolor="#1B3550", elinewidth=0.8, capsize=1.5,
           label=r"Poisson error $\sqrt{N}$")
a.plot(xx, model(xx / 1000, a0, a1), color="#D9480F", lw=2,
       label=(rf"Fit $N(t)=a_0e^{{-a_1 t}}+B$" "\n"
              rf"$a_1={a1:.4f}\pm{a1_tot:.4f}\,\mu$s$^{{-1}}$, $a_0={a0:.0f}\pm{a0_e:.0f}$" "\n"
              rf"$\tau_{{obs}}=1/a_1={tau:.3f}\pm{tau_tot:.3f}\,\mu$s" "\n"
              rf"$\chi^2_{{red}}={chisq/ndf:.2f}$, $p={pval:.2f}$"))
a.axhline(B, color="#2B8A3E", ls="--", lw=1.5, label=rf"Background $B={B:.2f}\pm{B_err:.2f}$ (fixed)")
a.axvline(split, color="gray", ls=":", lw=1.2)
a.text(split + 200, 60, "control region", color="gray", fontsize=9)
a.set_xlim(0, tmax); a.set_ylim(bottom=0)
a.set_xlabel("Decay time [ns]"); a.set_ylabel("Number of events per bin")
a.set_title("Exponential fit to the muon decay-time histogram (bin width = 300 ns)")
a.grid(alpha=0.3, lw=0.5); a.legend(fontsize=8.5, loc="upper right")
f1.tight_layout(); f1.savefig(base + "_fit.png")

f2, a = plt.subplots(figsize=(9, 3.8), dpi=200)
a.axhline(0, color="gray", lw=1)
a.errorbar(c[sig], n - mu, yerr=np.sqrt(mu), fmt="o", ms=4, color="#1B3550", elinewidth=0.8, capsize=1.5)
a.set_xlim(0, split + 300)
a.set_xlabel("Decay time [ns]"); a.set_ylabel(r"Residual $N-N_{\mathrm{fit}}$ [counts]")
a.set_title("Residuals of the exponential fit")
a.grid(alpha=0.3, lw=0.5)
f2.tight_layout(); f2.savefig(base + "_residuals.png")

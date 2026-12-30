"""
background_models.py - Background modelling in the control region (Figs. results4, results5).

Fits four models to the bin contents in the control region (CTRL < t < 20 us)
by Poisson maximum likelihood: constant, linear, logarithmic and 1/t.
Prints the fitted parameters with their uncertainties and the reduced
chi-squared and p-value of each fit. The constant model gives the background B.

Outputs:  <output>_fits.png      - data with the four fitted models
          <output>_residuals.png - residuals N - N_model [counts]
          <output>.png           - both panels combined

Usage:  CTRL=13200 python3 background_models.py data1 data2 ... output.png
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import chi2, poisson
#from scipy.optimize import curve_fit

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
ctrl_start = int(os.environ.get("CTRL", "13200"))
edges = np.arange(tmin, tmax + bw, bw)
N_all, _ = np.histogram(t[(t > tmin) & (t < tmax)], bins=edges)
c_all = 0.5 * (edges[1:] + edges[:-1])
m = c_all > ctrl_start
x, N = c_all[m], N_all[m]
xs = x / 1000.0                      # work in microseconds for stable fits

# --- background models: f(x; params), x in microseconds ---
models = {
    "Constant":   (lambda x, p: p[0] + 0 * x,           [1.0]),
    "Linear":     (lambda x, p: p[0] + p[1] * x,        [1.0, 0.0]),
    "Logarithmic":(lambda x, p: p[0] + p[1] * np.log(x),[1.0, 0.0]),
    "Inverse 1/x":(lambda x, p: p[0] + p[1] / x,        [1.0, 0.0]),
}
labels = {
    "Constant": r"$B$",
    "Linear": r"$a + b\,t$",
    "Logarithmic": r"$a + b\ln t$",
    "Inverse 1/x": r"$a + b/t$",
}
#sigma = np.sqrt(np.maximum(N, 1))               # sqrt(N) errors, 1 for empty bins

#results = {}
#for name, (f, p0) in models.items():
#    p, cov = curve_fit(lambda x, *q: f(x, q), xs, N, p0=p0,
  #                     sigma=sigma, absolute_sigma=True, maxfev=20000)
#    perr = np.sqrt(np.diag(cov))                # errors from the covariance matrix
#    mu = f(xs, p)
#    k = len(p)
#    ndf = len(N) - k
#    chisq = np.sum(((N - mu) / sigma) ** 2)     # normal chi2 with sqrt(N) errors
 #   logL = np.sum(poisson.logpmf(N, np.clip(mu, 1e-12, None)))
#    aic = 2 * k - 2 * logL                       # kept only so the later print lines still run
 #   dev = np.nan
 #   results[name] = dict(p=p, perr=perr, k=k, ndf=ndf, chi2=chisq,
                      #   chi2red=chisq / ndf, pval=chi2.sf(chisq, ndf),
                      #   dev=dev, aic=aic, f=f)
def nll(p, f):
    mu = f(xs, p)
    if np.any(mu <= 0):
        return 1e12
    return np.sum(mu - N * np.log(mu))          # Poisson negative log-likelihood

results = {}
for name, (f, p0) in models.items():
    r = minimize(nll, p0, args=(f,), method="Nelder-Mead",
                 options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 20000})
    p = r.x
    mu = f(xs, p)
    k = len(p)
    ndf = len(N) - k
    pearson = np.sum((N - mu) ** 2 / mu)        # chi2 with model-based variance
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = 2 * np.sum(mu - N + np.where(N > 0, N * np.log(N / mu), 0.0))
    logL = np.sum(poisson.logpmf(N, mu))
    aic = 2 * k - 2 * logL
    # parameter errors from numerical Hessian of the NLL
    eps = 1e-4
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            pp = p.copy(); pm = p.copy(); mp = p.copy(); mm = p.copy()
            pp[i] += eps; pp[j] += eps
            pm[i] += eps; pm[j] -= eps
            mp[i] -= eps; mp[j] += eps
            mm[i] -= eps; mm[j] -= eps
            H[i, j] = (nll(pp, f) - nll(pm, f) - nll(mp, f) + nll(mm, f)) / (4 * eps * eps)
    perr = np.sqrt(np.diag(np.linalg.inv(H)))
    results[name] = dict(p=p, perr=perr, k=k, ndf=ndf, chi2=pearson,
                         chi2red=pearson / ndf, pval=chi2.sf(pearson, ndf),
                         dev=dev, aic=aic, f=f)

aic_min = min(r["aic"] for r in results.values())
print(f"control region: {ctrl_start} < t < {tmax} ns, {len(N)} bins, {N.sum()} events, "
      f"{(N == 0).sum()} empty bins, mean = {N.mean():.3f}\n")
for name, r in results.items():
    pars = ", ".join(f"{v:.3f} +- {e:.3f}" for v, e in zip(r["p"], r["perr"]))
    print(f"{name:12s}  params(t in us) = [{pars}]")
    print(f"{'':12s}  chi2/ndf = {r['chi2']:.2f}/{r['ndf']} = {r['chi2red']:.3f}, "
          f"p = {r['pval']:.3f}, deviance = {r['dev']:.2f}, AIC = {r['aic']:.2f}, "
          f"dAIC = {r['aic'] - aic_min:.2f}")

# --- plot ---
# Garwood (exact Poisson) 68% intervals, so empty bins still get an upper error
from scipy.stats import chi2 as c2
lo = np.where(N > 0, c2.ppf(0.16, 2 * N) / 2, 0)
hi = c2.ppf(0.84, 2 * (N + 1)) / 2

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), dpi=200,
                               gridspec_kw={"height_ratios": [3, 1.3]}, sharex=True)
ax1.errorbar(x, N, yerr=[N - lo, hi - N], fmt="o", ms=4, color="#1B3550",
             elinewidth=0.9, capsize=2, label="Control-region data (68% Poisson intervals)")
xx = np.linspace(x.min() - bw / 2, x.max() + bw / 2, 300)
colors = {"Constant": "#2B8A3E", "Linear": "#D9480F",
          "Logarithmic": "#7048E8", "Inverse 1/x": "#1C7ED6"}
styles = {"Constant": "-", "Linear": "--", "Logarithmic": "-.", "Inverse 1/x": ":"}
for name, r in results.items():
    ax1.plot(xx, r["f"](xx / 1000, r["p"]), color=colors[name], ls=styles[name], lw=2,
             label=(f"{name} {labels[name]}: $\\chi^2_{{red}}$={r['chi2red']:.2f}, "
                    f"p={r['pval']:.2f}"))
    res = (N - r["f"](xs, r["p"])) / np.sqrt(r["f"](xs, r["p"]))
    ax2.plot(x, res, marker="o", ms=3, ls="none", color=colors[name], alpha=0.8)
ax1.set_ylabel("Number of events per bin")
ax1.set_title(f"Background models in the control region ({ctrl_start/1000:.1f}–{tmax/1000:.0f} $\\mu$s, bin width = {bw} ns)")
ax1.set_ylim(bottom=0)
ax1.grid(alpha=0.3, lw=0.5)
ax1.legend(fontsize=8, loc="upper right")
ax2.axhline(0, color="gray", lw=1)
ax2.set_ylabel("Pearson residual")
ax2.set_xlabel("Decay time [ns]")
ax2.grid(alpha=0.3, lw=0.5)
fig.tight_layout()
fig.savefig(out)

# --- separate figures: models and residuals ---
base = out.rsplit(".", 1)[0]
f1, a = plt.subplots(figsize=(9, 5.5), dpi=200)
a.errorbar(x, N, yerr=[N - lo, hi - N], fmt="o", ms=4, color="#1B3550",
           elinewidth=0.9, capsize=2, label="Control-region data (68% Poisson intervals)")
for name, r in results.items():
    a.plot(xx, r["f"](xx / 1000, r["p"]), color=colors[name], ls=styles[name], lw=2,
           label=(f"{name} {labels[name]}: $\\chi^2_{{red}}$={r['chi2red']:.2f}, "
                  f"p={r['pval']:.2f}"))
a.set_xlabel("Decay time [ns]"); a.set_ylabel("Number of events per bin")
a.set_title(f"Background models in the control region ({ctrl_start/1000:.1f}–{tmax/1000:.0f} $\\mu$s, bin width = {bw} ns)")
a.set_ylim(bottom=0); a.grid(alpha=0.3, lw=0.5); a.legend(fontsize=8, loc="upper right")
f1.tight_layout(); f1.savefig(base + "_fits.png")

f2, a = plt.subplots(figsize=(9, 3.8), dpi=200)
a.axhline(0, color="gray", lw=1)
for name, r in results.items():
    rr = N - r["f"](xs, r["p"])
    a.plot(x, rr, marker="o", ms=4, ls="none", color=colors[name], alpha=0.8, label=name)
a.set_xlabel("Decay time [ns]"); a.set_ylabel("Residual $N-N_{\\mathrm{model}}$ [counts]")
a.set_title("Residuals of the background models")
a.grid(alpha=0.3, lw=0.5); a.legend(fontsize=8, ncol=4)
f2.tight_layout(); f2.savefig(base + "_residuals.png")

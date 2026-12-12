# Plot the muon rate at different voltages and thresholds and mark the chosen detector settings.
# Used for calibrating the experimental system - deciding the working HV - TH point

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from matplotlib.colors import PowerNorm
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter

# Read the second sheet
file_path = "Muon lifetime calibration.csv"


df = pd.read_csv(file_path)

columns = ["HV [V]", "TH [V]",
           "Muon Flux (top area) [1/min]"]

data = df[columns].apply(
    pd.to_numeric, errors="coerce"
).dropna()

HV = data["HV [V]"].to_numpy()
TH = data["TH [V]"].to_numpy()
flux = data["Muon Flux (top area) [1/min]"].to_numpy()

# Interpolate
hv_axis = np.linspace(HV.min(), HV.max(), 400)
th_axis = np.linspace(TH.min(), TH.max(), 400)

H, T = np.meshgrid(hv_axis, th_axis)

interpolator = LinearNDInterpolator(
    np.column_stack((HV, TH)), flux
)

F = interpolator(H, T)

# Calculate gradient in normalized coordinates
# (HV and TH have very different units)
hn = (hv_axis - hv_axis.min()) / np.ptp(hv_axis)
tn = (th_axis - th_axis.min()) / np.ptp(th_axis)

dF_dTH, dF_dHV = np.gradient(F, tn, hn)
gradient = np.hypot(dF_dHV, dF_dTH)

# Draw flux = 1 contour
fig, ax = plt.subplots(figsize=(10, 7))

levels = np.linspace(0, np.nanmax(F), 150)

plot = ax.contourf(
    H, T, F,
    levels=levels,
    cmap="viridis",
    norm=PowerNorm(gamma=0.4, vmin=0, vmax=np.nanmax(F))
)

# cbar = plt.colorbar(plot, ax=ax)
# cbar.set_label("Muon flux [1/(cm² min)]")
# cbar.set_ticks([0, 0.5, 1, 2, 3, 4, 8, 16, 24, 36])

plt.colorbar(plot, ax=ax, label="Muon flux [1/(cm² min)]")

contour = ax.contour(
    H, T, F,
    levels=[1],
    colors="red",
    linewidths=2
)

# Extract points along the contour
paths = contour.get_paths()
points = np.vstack([p.vertices for p in paths if len(p.vertices) > 0])

# Exclude points near the edges of the measurement range
margin = 0.10

inside = (
    (points[:, 0] > HV.min() + margin * np.ptp(HV)) &
    (points[:, 0] < HV.max() - margin * np.ptp(HV)) &
    (points[:, 1] > TH.min() + margin * np.ptp(TH)) &
    (points[:, 1] < TH.max() - margin * np.ptp(TH))
)

candidates = points[inside]

if len(candidates) == 0:
    raise ValueError("No interior points on the flux = 1 contour.")

# Find the candidate with the smallest gradient
scores = []

for hv, th in candidates:
    i = np.argmin(abs(th_axis - th))
    j = np.argmin(abs(hv_axis - hv))
    scores.append(gradient[i, j])

best = candidates[np.argmin(scores)]
best_hv, best_th = best

# Draw the second contour at 1.83
contour_mc = ax.contour(
    H, T, F,
    levels=[1.83],
    colors="cyan",
    linestyles="dashed",
    linewidths=2
)

ax.scatter(HV, TH, color="white",
           edgecolors="black", label="Measurements")

ax.scatter(best_hv, best_th, color="red",
           marker="*", s=250, edgecolors="black",
           label="Candidate operating point", zorder=5)

# Add both contour lines to the legend
ax.plot([], [], color="red", linewidth=2,
        label=r"$1.00\ \mathrm{cm^{-2}\,min^{-1}}$")

ax.plot([], [], color="cyan", linestyle="--", linewidth=2,
        label=r"$1.83\ \mathrm{cm^{-2}\,min^{-1}}$")

ax.set_xlabel("High Voltage [V]")
ax.set_ylabel("Threshold [V]")
ax.set_title("Muon Detector Calibration")
ax.legend(loc="upper left")

plt.tight_layout()
plt.savefig("muon_calibration.png", dpi=300, bbox_inches="tight")
plt.show()

print(f"Candidate HV: {best_hv:.1f} V")
print(f"Candidate TH: {best_th:.3f} V")
print("Interpolated flux: 1.0 muon/(cm² min)")
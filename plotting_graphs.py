"""Plot the Monte Carlo figures from the saved CSV results."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2

RESULTS_FILE = Path("muon_mc_results.csv")


def plot_convergence(diameters, ray_counts, normalized_rates, rate_errors, runtimes):
    fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
    ax.errorbar(
        ray_counts,
        normalized_rates,
        yerr=rate_errors,
        fmt="o-",
        capsize=3,
        color="#255886",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Number of simulated muons, $N$")
    ax.set_ylabel(r"Muon rate per detector top area [muons cm$^{-2}$ min$^{-1}$]")
    ax.set_title("Monte Carlo convergence")
    ax.grid(axis="y", alpha=0.25)
    ax.margins(x=0.06, y=0.15)
    label_offsets = (13, 39, 65)  # Stagger adjacent labels below their markers.
    for index, (diameter, count, rate, runtime) in enumerate(
        zip(diameters, ray_counts, normalized_rates, runtimes)
    ):
        offset = label_offsets[index % len(label_offsets)]
        ax.annotate(
            f"D = {diameter:g} cm\n{runtime:.2f} s",
            xy=(count, rate),
            xytext=(0, -offset),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": "0.55", "shrinkB": 6},
        )
    fig.savefig("muon_convergence.png", dpi=300)
    plt.close(fig)


def quadratic_runtime(diameter, coefficient, offset):
    return coefficient * diameter**2 + offset


def plot_runtime(diameters, runtimes, runtime_errors):
    diameters = np.asarray(diameters)
    runtimes = np.asarray(runtimes)
    # Use the saved standard error of each mean runtime for the fit and error bars.
    sigma = np.asarray(runtime_errors)
    parameters, covariance = curve_fit(
        quadratic_runtime, diameters, runtimes, sigma=sigma, absolute_sigma=True
    )
    coefficient, offset = parameters
    coefficient_error, offset_error = np.sqrt(np.diag(covariance))
    residuals = (runtimes - quadratic_runtime(diameters, *parameters)) / sigma
    statistic = float(np.sum(residuals**2))
    degrees_of_freedom = diameters.size - parameters.size
    reduced_chi_squared = statistic / degrees_of_freedom
    p_value = chi2.sf(statistic, degrees_of_freedom)
    print("Quadratic fit: t(D) = a D^2 + t0")
    print(f"a = ({coefficient:.5e} ± {coefficient_error:.2e}) s/cm²")
    print(f"t0 = ({offset:.5f} ± {offset_error:.5f}) s")
    print("Runtime uncertainty: standard error of the mean from 10 runs per diameter")
    print(
        f"Chi-squared = {statistic:.3f}, dof = {degrees_of_freedom}, "
        f"reduced chi-squared = {reduced_chi_squared:.3f}, "
        f"goodness-of-fit p = {p_value:.3g}"
    )

    coefficient_exponent = int(f"{coefficient:.3e}".split("e")[1])
    coefficient_scale = 10.0**coefficient_exponent
    p_mantissa, p_exponent = f"{p_value:.2e}".split("e")
    p_label = rf"{p_mantissa}\times10^{{{int(p_exponent)}}}" if p_exponent != "+00" else p_mantissa
    fit_details = (
        rf"$a=({coefficient / coefficient_scale:.3f}\pm"
        rf"{coefficient_error / coefficient_scale:.3f})\times10^{{{coefficient_exponent}}}"
        r"\,\mathrm{s\,cm^{-2}}$",
        rf"$t_0=({offset * 1000:.2f}\pm{offset_error * 1000:.2f})\,\mathrm{{ms}}$",
        rf"$\chi^2_{{\mathrm{{red}}}}={reduced_chi_squared:.2f},\quad p={p_label}$",
    )
    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    fit_diameters = np.linspace(diameters.min(), diameters.max(), 300)
    fitted_runtimes = quadratic_runtime(fit_diameters, *parameters)
    fit_line, = ax.plot(
        fit_diameters, fitted_runtimes,
        color="#d55e25", linewidth=1.8, label=r"Fit $t(D)=t_0+aD^2$",
    )
    measured_points = ax.errorbar(
        diameters, runtimes,
        yerr=sigma,
        fmt="o", markersize=4, color="#4c83a8",
        elinewidth=1, capsize=3,
        label="Measured mean runtimes",
    )
    # Separate legend rows keep the orange handle beside the equation alone.
    blank_handle = Line2D([], [], linestyle="none")
    ax.legend(
        [fit_line, *([blank_handle] * len(fit_details)), measured_points],
        [fit_line.get_label(), *fit_details, measured_points.get_label()],
        loc="upper left", frameon=True, fontsize=9,
    )
    ax.set_xlabel("Reference disk diameter, $D$ [cm]")
    ax.set_ylabel("Simulation runtime [s]")
    ax.set_title("Quadratic fit to the Monte Carlo simulation runtime")
    ax.set_ylim(0, 1.10 * max(runtimes.max(), fitted_runtimes.max()))
    ax.set_axisbelow(True)
    ax.grid(color="0.9", linewidth=0.6)
    fig.savefig("muon_runtime.png", dpi=300)
    plt.close(fig)


def main():
    if not RESULTS_FILE.is_file():
        raise SystemExit(f"{RESULTS_FILE} is missing. Run muon_monte_carlo_convergence.py first.")

    with RESULTS_FILE.open(newline="", encoding="utf-8") as results_file:
        rows = list(csv.DictReader(results_file))
    if not rows:
        raise SystemExit(f"{RESULTS_FILE} contains no results.")

    diameters = [float(row["diameter_cm"]) for row in rows]
    ray_counts = [int(row["num_rays"]) for row in rows]
    normalized_rates = [float(row["rate_per_cm2_per_min"]) for row in rows]
    rate_errors = [float(row["standard_error_per_cm2_per_min"]) for row in rows]
    runtimes = [float(row["runtime_s"]) for row in rows]
    runtime_errors = [float(row["runtime_standard_error_s"]) for row in rows]
    plot_convergence(diameters, ray_counts, normalized_rates, rate_errors, runtimes)
    plot_runtime(diameters, runtimes, runtime_errors)
    print("Saved muon_convergence.png and muon_runtime.png")


if __name__ == "__main__":
    main()
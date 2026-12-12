"""Run the Monte Carlo sweep and save the results for plotting."""

# Monte Carlo script for determining experimental system muon rate
# This code Simulates muons hitting the top and sides of the detector for different
# launch disk sizes and save the estimated rates and runtimes to a .csv file.
# The script plotting_graphs.py then plots the relevant graphs from the saved .csv file


import csv
from pathlib import Path
from time import perf_counter

import numpy as np

RADIUS_CM = 7.5             # Radius of the cylindrical detector, in cm.
HEIGHT_CM = 12.5            # Height of the cylindrical detector, in cm.
SOURCE_RADIUS_CM = 100.0    # Radius of the reference disk, in cm.
SOURCE_HEIGHT_CM = 12.5     # Measured from the bottom of the cylinder.
HORIZONTAL_FLUX = 1.0       # Flux through horizontal surface. Muons per cm^2 per minute, integrated over directions.
NUM_RAYS = 5_000_000        # Total number of simulated muon trajectories for the 200 cm disk.
BATCH_SIZE = 250_000        # Number of trajectories processed at once.
SEED = 42                   # Makes the random sampling repeatable for the same settings.
DISK_DIAMETERS_CM = (20, 30, 50, 75, 100, 150, 200, 250, 300, 400, 500, 600, 700, 800)
RESULTS_FILE = Path("muon_mc_results.csv")


def sample_rays(rng, count, source_radius):  # Generate count rays from a disk of radius source_radius.
    radius = source_radius * np.sqrt(rng.random(count))  # Sample radii uniformly by disk area.
    position_phi = rng.uniform(0, 2 * np.pi, count)  # Sample each launch point's angle around the disk.
    mu = (1 - rng.random(count)) ** 0.25  # Sample cos(theta) using the CDF P(mu <= m) = m**4.
    direction_phi = rng.uniform(0, 2 * np.pi, count)  # Sample each ray's horizontal direction angle.
    slope = np.sqrt(1 - mu**2) / mu  # Compute horizontal distance per cm of descent (tan(theta)).
    return (  # Return four arrays in the order x, y, dx, dy.
        radius * np.cos(position_phi),  # Starting x coordinate in cm.
        radius * np.sin(position_phi),  # Starting y coordinate in cm.
        slope * np.cos(direction_phi),  # Change in x per cm of descent.
        slope * np.sin(direction_phi),  # Change in y per cm of descent.
    )


def simulate_hits(source_radius, radius, num_rays=NUM_RAYS):
    rng = np.random.default_rng(SEED)
    top_drop = SOURCE_HEIGHT_CM - HEIGHT_CM
    top_count = side_count = 0

    for offset in range(0, num_rays, BATCH_SIZE):
        count = min(BATCH_SIZE, num_rays - offset)
        x, y, dx, dy = sample_rays(rng, count, source_radius)
        top = (x + dx * top_drop)**2 + (y + dy * top_drop)**2 <= radius**2

        # Minimize the distance to the cylinder axis over its vertical span.
        slope_squared = dx**2 + dy**2
        closest = np.full_like(x, top_drop)
        np.divide(-(x * dx + y * dy), slope_squared, out=closest,
                  where=slope_squared > 0)
        closest = np.clip(closest, top_drop, SOURCE_HEIGHT_CM)
        hit = (x + dx * closest)**2 + (y + dy * closest)**2 <= radius**2
        top_count += np.count_nonzero(top)
        side_count += np.count_nonzero(hit & ~top)

    return top_count, side_count


def print_results(source_radius, radius, top_count, side_count):
    total = top_count + side_count
    source_area = np.pi * source_radius**2
    source_rate = HORIZONTAL_FLUX * source_area
    edge_angle = np.degrees(np.arctan2(source_radius + radius, SOURCE_HEIGHT_CM))

    print(f"""I0: {2 * HORIZONTAL_FLUX / np.pi:.6f} muons / (cm^2 min sr)
Horizontal flux: {HORIZONTAL_FLUX:g} muons / (cm^2 min)
Launch disk radius: {source_radius:g} cm
Cylinder radius: {radius:g} cm
Source plane: {SOURCE_HEIGHT_CM:g} cm above cylinder bottom
Zenith angle from source rim to far cylinder bottom rim: {edge_angle:.2f} deg
Source disk area: {source_area:,.2f} cm^2
Rate through source disk: {source_rate:,.2f} muons/min

N (muons launched): {NUM_RAYS:,}
n (cylinder hits): {total:,}
Misses (N - n): {NUM_RAYS - total:,}
n/N = {total:,} / {NUM_RAYS:,} = {total / NUM_RAYS:.6%}
Cylinder rate = horizontal flux × source disk area × n/N
""")

    # Analytic rates assume an unbounded source plane.
    exact_top = HORIZONTAL_FLUX * np.pi * radius**2
    exact_side = HORIZONTAL_FLUX * np.pi * radius * HEIGHT_CM / 2
    print(f"{'Entry':<16} {'Hits':>8} {'MC rate [muons/min]':>23} {'Analytic [muons/min]':>21}")
    for label, hits, exact in (
        ("Top", top_count, exact_top),
        ("Side", side_count, exact_side),
        ("Whole cylinder", total, exact_top + exact_side),
    ):
        fraction = hits / NUM_RAYS
        rate = source_rate * fraction
        error = source_rate * np.sqrt(fraction * (1 - fraction) / NUM_RAYS)
        estimate = f"{rate:.2f} +/- {error:.2f}"
        print(f"{label:<16} {hits:>8,} {estimate:>23} {exact:>21.2f}")

    print("\nThe +/- values are one Monte Carlo standard error.")
    print("The analytic rates include trajectories from an unbounded source plane.")


def main():
    radii = (SOURCE_RADIUS_CM, RADIUS_CM)
    if not all(np.isfinite(value) and value > 0 for value in radii):
        raise ValueError("both radii must be positive and finite")

    baseline_diameter = 2 * SOURCE_RADIUS_CM
    detector_top_area = np.pi * RADIUS_CM**2
    rows = []
    previous_rate = None
    print("\nConvergence of the whole-cylinder rate")
    print(
        f"{'D [cm]':>8} {'N':>12} {'alpha [deg]':>12}"
        f" {'MC rate [muons/min]':>23} {'Runtime [s]':>12}"
    )
    for diameter in DISK_DIAMETERS_CM:
        source_radius = diameter / 2
        num_rays = round(NUM_RAYS * (diameter / baseline_diameter)**2)

        # Time the same simulation 10 times and calculate the standard error of the mean.
        runtimes = []
        for _ in range(10):
            start = perf_counter()
            top_hits, side_hits = simulate_hits(source_radius, RADIUS_CM, num_rays)
            runtimes.append(perf_counter() - start)

        runtime = np.mean(runtimes)
        runtime_error = np.std(runtimes, ddof=1) / np.sqrt(len(runtimes))

        if diameter == baseline_diameter:
            print_results(*radii, top_hits, side_hits)

        hits = top_hits + side_hits
        alpha = np.degrees(np.arctan2(source_radius + RADIUS_CM, SOURCE_HEIGHT_CM))
        source_rate = HORIZONTAL_FLUX * np.pi * source_radius**2
        fraction = hits / num_rays
        rate = source_rate * fraction
        error = source_rate * np.sqrt(fraction * (1 - fraction) / num_rays)
        estimate = f"{rate:.2f} +/- {error:.2f}"
        print(
            f"{diameter:>8g} {num_rays:>12,} {alpha:>12.2f}"
            f" {estimate:>23} {runtime:>12.2f}",
            flush=True,
        )
        # The first run has no preceding rate. A zero preceding rate has no defined relative change.
        delta = abs(rate - previous_rate) / previous_rate if previous_rate else None
        rows.append((
            diameter,
            num_rays,
            alpha,
            top_hits,
            side_hits,
            rate,
            error,
            delta,
            runtime,
            runtime_error,
            rate / detector_top_area,
            error / detector_top_area,
        ))
        previous_rate = rate

    with RESULTS_FILE.open("w", newline="", encoding="utf-8") as results_file:
        writer = csv.writer(results_file)
        writer.writerow((
            "diameter_cm",
            "num_rays",
            "alpha_deg",
            "top_hits",
            "side_hits",
            "detector_rate_per_min",
            "standard_error_per_min",
            "delta",
            "runtime_s",
            "runtime_standard_error_s",
            "rate_per_cm2_per_min",
            "standard_error_per_cm2_per_min",
        ))
        writer.writerows(rows)
    print(f"\nSaved {RESULTS_FILE}")


if __name__ == "__main__":
    main()
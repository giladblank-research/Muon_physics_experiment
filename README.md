# Measurement of the Cosmic-Ray Muon Lifetime in a PVT Scintillator

This repository contains the Python code for detector calibration, Monte Carlo simulation, and data analysis for a cosmic-ray muon lifetime measurement. The detector is a cylindrical polyvinyltoluene (PVT) scintillator read out by a photomultiplier tube. A muon stopping in the scintillator produces the first light pulse, and its decay electron or positron can produce a second pulse. The TeachSpin muon-physics apparatus recorded the time between pulse pairs over about seven days.
## Setup

Install the Python dependencies from a terminal:

```cmd
python -m pip install numpy==2.2.6 scipy==1.15.3 matplotlib==3.10.3 pandas==2.2.3
```

## Decay-time analysis

| Script | What it does | Figures saved |
| --- | --- | --- |
| `histogram.py` | Builds the decay-time histogram in 300 ns bins with Poisson error bars. | Histogram |
| `ln_control_region.py` | Plots the logarithm of the bin counts and shows how the estimated background changes as the start of the control region moves. | Combined plot and separate `_ln.png` and `_scan.png` plots |
| `background_models.py` | Compares constant, linear, logarithmic, and inverse-time background models in the control region. | Combined plot and separate `_fits.png` and `_residuals.png` plots |
| `exp_fit.py` | Fits an exponential decay with a constant background and extracts the observed lifetime. | Combined plot and separate `_fit.png` and `_residuals.png` plots |

Run the commands from the folder containing the scripts. Replace the example input paths with your TeachSpin data files. Each script reads the raw data directly. Pass one or more input files followed by the output PNG filename.

```cmd
python histogram.py "run1.txt" "run2.txt" decay_histogram.png
python ln_control_region.py "run1.txt" "run2.txt" control_region.png
python background_models.py "run1.txt" "run2.txt" background.png
python exp_fit.py "run1.txt" "run2.txt" lifetime.png
```

The scripts read the time interval in nanoseconds from the first column of each whitespace-separated data row. Values at or above 40,000 ns are timeout records. The histogram uses intervals between 300 ns and 20 µs.

The default late-time control region starts at 13.2 µs. The lifetime fit estimates the constant background, **B**, as the mean count per bin in that region and holds it fixed when fitting the earlier bins with a Poisson likelihood. The fit skips the first two histogram bins by default. Set `CTRL` in nanoseconds to change the control-region start, or set `SKIP` to change the number of bins skipped by `exp_fit.py`.

These scripts generate the decay-time plots for the Results section of the paper (Figs. 10–15). The lifetime script prints **B** in counts per bin, the observed lifetime **τ_obs** in microseconds, the lifetime uncertainties, and the fit goodness-of-fit statistics.

## Monte Carlo simulation and detector calibration


| Script | What it does | Output |
| --- | --- | --- |
| `monte_carlo_script.py` | Simulates muons entering the top or sides of the cylindrical detector for different launch disk diameters. Estimates the crossing rate, its uncertainty, and the runtime for each diameter. | `muon_mc_results.csv` |
| `plotting_graphs.py` | Reads `muon_mc_results.csv` and plots how the estimated rate and runtime change with launch disk diameter. | Monte Carlo plots |
| `calibration_system.py` | Reads `Muon lifetime calibration.csv` (saved in the repository) and plots the measured muon rate per unit detector top area versus photomultiplier high voltage and trigger threshold. Marks the candidate operating point on the 1.00 muons/(cm²·min) contour and shows the Monte Carlo reference contour at 1.83 muons/(cm²·min). | `muon_calibration.png` |

The Monte Carlo sweep checks how large the launch disk needs to be for the estimated muon crossing rate to stabilize. The simulated rate is divided by the detector’s top area so it can be compared with the measured rate on the calibration plot. The calibration plot shows how the measured rate varies with high voltage and trigger threshold and marks the candidate settings for the lifetime measurement.

# LISA Beating

Simulations and analysis notebooks for gravitational-wave beat signals produced by strong gravitational lensing in the Laser Interferometer Space Antenna (LISA).

## Overview

Strong lensing can create multiple images of a gravitational-wave source. The images arrive with different magnifications and time delays; when they overlap, they can interfere and produce a beat-like waveform. This project studies that effect for massive black-hole binaries observed by LISA.

The notebooks generate lensed LISA Time-Delay Interferometry (TDI) responses using ESA orbit data, then examine the resulting waveforms, signal-to-noise ratios, mismatches, and parameter-estimation behavior.

## Repository Contents

- `paiping_1.ipynb` — Generates example lensed gravitational-wave beat waveforms.
- `bye-LISA.ipynb` — Defines the lensed response model and likelihood/Fisher-matrix analysis.
- `plot.ipynb` — Produces mismatch maps and visualizations over lensing parameters.
- `ESAOrbit/` — ESA LISA orbit and arm-length data required by the response simulations.

## Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- NumPy, Matplotlib, and Pandas
- `Triangle` and `Triangle_BBH`

## Getting Started

1. Clone this repository.
2. Install the required Python packages in your environment.
3. Keep the `ESAOrbit/` directory in the project root.
4. Open a notebook in Jupyter and run its cells in order.

## License

This project is released under the MIT License.

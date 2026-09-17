# LISA Beat Frequency

A research project for simulating gravitational-wave lensing beat signals from massive black-hole binaries observed by LISA.

## Overview

Strong gravitational lensing can produce multiple, time-delayed images of the same gravitational-wave signal. When these images overlap, their interference can create a beat-like pattern. This project models those signals in the LISA detector and studies their observability.

The notebooks generate LISA Time-Delay Interferometry (TDI) responses with ESA orbit data, construct lensed waveforms, and evaluate signal-to-noise ratio, waveform mismatch, and parameter-estimation performance.

## Contents

- `paiping_1.ipynb` — waveform generation and beat-signal demonstrations.
- `bye-LISA.ipynb` — lensed-response and likelihood/Fisher-matrix analysis.
- `热力图1 (1).ipynb` — mismatch heat maps over lensing parameters.
- `ESAOrbit/` — ESA LISA orbit and arm-length data used by the simulations.

## Requirements

The notebooks use Python together with the `Triangle` and `Triangle_BBH` packages, plus common scientific libraries such as NumPy, Matplotlib, and Pandas. Install the required packages in a Python environment before running the notebooks.

## Usage

Open the notebooks with Jupyter and run the cells in order. Keep the `ESAOrbit/` directory in the project root so the LISA orbit files can be located.


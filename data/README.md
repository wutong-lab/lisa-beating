# Numerical inputs

All indices into the catalogs and notebooks are zero-based. The files are numerical tables, plain JSON and gzip-compressed CSV. The analysis reads no pickled object from this archive.

## Appendix A

- `beat01/posterior.csv.gz` contains 7,013 rows from the archived Bilby result for the simulated BEAT01 event. The ten sampled columns follow `search_parameter_keys` in `beat01/metadata.json`. Two additional columns contain the archived log likelihood and log prior. Read with `pandas.read_csv(path, float_precision="round_trip")`.
- `beat01/metadata.json` gives the injection, prior bounds, A and E channels, noise seed and archived sampler statistics. Inclination, longitude, latitude and polarization are fixed. Mass is in solar masses, luminosity distance in Mpc, coalescence time in days and lensing delay in **seconds**.
- The figure and quantile table convert distance to log₁₀(D_L/Mpc) and delay to days. The columns `mu_plus` and `mu_minus` stay in their original order. See the [label convention](../README.md#appendix-a) before interpreting the signs.

## Table 2

The population model follows [Gutiérrez & Lagos (2025)](https://doi.org/10.1103/yd5h-ql5f). The following analysis tables retain the fields needed to trace the event selection. They do not include the full original catalog.

| Table | Contents |
|---|---|
| `selection/screen.csv.gz` | Two screening columns for the 10,000 original rows, in catalog order. |
| `selection/draw.csv` | The 500 retained rows in the order processed. Each `catalog_row` was matched to the parent by the two masses, two spins and merger redshift, then checked against all retained columns. Masses are source-frame solar masses. The original catalog delay was divided by 86,400 to give days. |
| `selection/durations.csv` | Original duration table for the 92 overlapping pairs in the first 196 successes. Both time columns are in days. |
| `selection/overlap.csv` | The 92 stored noise-weighted overlaps, SNRs, mismatches, thresholds and classifications. The row number here refers to the overlap subset. |

`python reproduce.py population` reads the printed statuses in cell 14 of the original `paiping_1.ipynb` as data, without executing any cells. It checks individual inspiral durations, repeats the temporal cut, recomputes the threshold test and writes a trace including both the selected and parent row numbers. The 11 index errors and one empty signal are recorded separately. The first 196 successes define the study sample. The other successes do not enter this denominator.

The original random draw and all orientation angles cannot be recovered from a seed. The historical calculation in cell 37 also used `a1` and `a2` as phase and inclination. The recovered count therefore describes that retained calculation. It does not predict how many systems a new set of orientations would identify.

If you have the original ordered `HSnodnoSN_SNRLb_final.csv`, the optional `--catalog PATH` argument checks the screening columns and the 500 matched rows in addition to the public checks. The optional input must use **seconds** for `timedelay`.

## Integrity

`checksums.sha256` covers the six orbit files, six data tables or metadata files, and the historical notebook used by the selection audit. Run `python reproduce.py verify` before editing an input. Work on copies of the notebooks to preserve their recorded outputs.

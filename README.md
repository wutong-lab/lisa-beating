# Lensed gravitational-wave beats in LISA

Analysis code for [**Identification of lensed gravitational-wave beat patterns by LISA**](https://doi.org/10.1051/0004-6361/202661374), Hengyu Wu, Tonghua Liu and Kai Liao, *Astronomy & Astrophysics* **714**, A436 (2026). [Preprint](https://arxiv.org/abs/2606.12792) · [中文运行指南](docs/zh-CN.md)

This repository simulates two lensed images of a massive black hole binary, adds their time-delay interferometry responses and measures the mismatch with a single image. The command line reproduces the main figures on a CPU, audits Table 2 and draws Appendix A from the archived parameter samples.

![Two delayed images and their coherent sum, regenerated with the command below](docs/Fig1.png)

## Quick start

Use **CPython 3.11**. The base environment was tested on an Apple Silicon Mac with Python 3.11.14. The analysis includes the orbit tables and the required CPU routines from Triangle and WF4Py. Jupyter, a GPU and a separate Triangle installation are unnecessary.

```bash
git clone https://github.com/wutong-lab/lisa-beating.git
cd lisa-beating
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python reproduce.py verify
python reproduce.py figures --panel Fig1
```

Open `results/figures/Fig1.pdf`. The same directory contains a PNG preview and `Fig1.npz` with both image strains and their sum. In Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

## Reproduce the paper

```bash
python reproduce.py figures
python reproduce.py verify --source results/figures
python reproduce.py population
python -m unittest discover -s tests -v
```

The complete figure run took about 15 minutes on the test Mac under load. Runtime depends on hardware. The full inference in Appendix A is a separate, much longer calculation. After installing the dependencies, the commands above work offline.

| Paper result | Inputs and calculation | Expected output |
|---|---|---|
| Fig. 1 | Two responses with amplitudes √5 and √4, separated by 15 days | `Fig1`, inspiral duration 148.89 days |
| Fig. 2a, b | Two independent 100 × 100 scans of SIS offset and delay | `Fig2a` and `Fig2b`, SNRs 483.9993 and 584.5064 |
| Fig. 3 | 100 logarithmically spaced delays with fixed magnifications 1.5 and 3.0 | `Fig3`, first-image window 169.0626 days |
| Fig. A.1 | Density contours from archived BEAT01 samples | `FigA1` and `FigA1_quantiles.csv`, median delay 12.9484 days |
| Table 2 | Selection log, recomputed durations, saved overlaps and SNRs | `results/population/counts.json` and four row-level CSV files |

Each figure is written as PDF and PNG. The main panels also produce NPZ arrays. `run.json` records package versions, elapsed times and numerical checks. Use `--out PATH` for a separate run. To work on one panel or refresh plots without recomputing the responses, run

```bash
python reproduce.py figures --panel Fig2a Fig2b --out results/maps
python reproduce.py redraw --source results/figures --panel Fig1 Fig3
python reproduce.py --help
```

The default Fig. 2 calculation reuses one delayed FFT per delay and expands the noise-weighted inner product in the two image amplitudes. Each map checks 300 cells against direct two-image FFTs. Add `--exact` to `figures` to perform all 20,000 direct comparisons. At offset `y=1` the delayed image vanishes. The last 12 delays in Fig. 3 also place it outside the observation window. Residual mismatch at machine precision in these limits has no physical significance.

### Table 2

The retained draw contains 500 sources. Of 488 successful signals, the first 196 define the paper sample. Of these, 92 overlap in time and 14 satisfy ε > ρ⁻². The fractions are **14/196 = 7.14%** of the study sample and **14/92 = 15.22%** of the overlapping pairs. The original orientation draws were incompletely recorded. The command reconstructs the selection from saved quantities. A new random population may give different counts. See [inputs and limitations](data/README.md).

### Appendix A

The default plot uses 4,500 deterministically selected rows for the density estimates and **all 7,013** rows for the reported percentiles. The two magnification labels in the original plotting notebook differ from the stored key names. The default preserves the published display.

| Image in the response | Stored column | Injection | Published label | `--raw-labels` |
|---|---|---:|---|---|
| First | `mu_plus` | 1.5 | μ₋ | μ₊ |
| Delayed by 10 days | `mu_minus` | 2.5 | μ₊ | μ₋ |

```bash
python reproduce.py figures --panel FigA1 --raw-labels
python reproduce.py figures --panel FigA1 --posterior /path/to/your_result.json --out results/custom
```

The first command writes `FigA1_raw_labels`. Both versions keep the same parameters and samples. For the second command, supply a compatible Bilby result with the same parameterization.

## Optional likelihood and sampling environment

This environment adds Bilby, Nessai, PyTorch and their dependencies. Use a fresh environment if you want to keep the plotting installation small.

```bash
python3.11 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install -r requirements-inference.txt
python -m pip check
python reproduce.py check --points 8
python reproduce.py sample-test --out results/pilot
```

- `check --points 7013` rebuilds the A and E channel injection and Gaussian noise (seed 114514), then compares every archived log likelihood on 116,251 frequency bins. It writes `likelihood_points.csv` and fails for a maximum absolute difference above 10⁻⁵. Agreement here tests the likelihood implementation. Assess sampler convergence separately.
- `sample-test` exercises startup and output with 32 live points and a cap of 32 iterations. It may produce only one posterior row. Discard these samples. The absolute likelihood is used, so the unused noise evidence and Bayes factor can be reported as `nan`.
- `sample` starts a full run with 1,000 live points, stopping tolerance 0.1 and a new explicit sampler seed. The archived run took 135,950 seconds and 13,942,415 likelihood evaluations. Its sampler seed was not recovered. The default serial run can take considerably longer.

```bash
python reproduce.py sample --seed 20260604 --out results/new-run
```

Start in a fresh output directory. For an interrupted run, repeat the same command with `--resume` only for your own trusted checkpoint. On Linux with the `fork` start method, `--pool N` enables worker processes. Use the serial default on macOS. A completed run writes a Bilby JSON result in `inference/` and a new corner plot in the chosen output directory.

## Code and provenance

- [`reproduce.py`](reproduce.py) is the entry point. [Signal calculations](lisa_beating/signals.py), [selection](lisa_beating/selection.py), [plots](lisa_beating/plots.py) and [inference](lisa_beating/inference.py) are separate modules.
- [Orbit files](ESAOrbit/README.md) and [analysis data](data/README.md) are included. [Input checksums](data/checksums.sha256) cover all numerical inputs and the notebook used by the selection audit.
- The three original notebooks are retained for provenance. They contain exploratory cells, original paths and potentially long jobs. The command line uses the packaged inputs and never executes notebook cells.
- For the exact tested package lists see [base](docs/base-macos-arm64.txt) and [inference](docs/inference-macos-arm64.txt). Use the root requirements files for installation on other systems.

Please cite [Wu, Liu & Liao (2026)](https://doi.org/10.1051/0004-6361/202661374) and the [upstream numerical packages](lisa_beating/_vendor/README.md). The original project license is [MIT](LICENSE). The included third-party source retains its GPL v3 notices and terms, which apply to the combined distribution.

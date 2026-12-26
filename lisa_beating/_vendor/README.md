# Bundled numerical backends

Only the CPU analysis used for this study is included. Imports are package-relative. You do not need to install a package named `Triangle` from PyPI.

| Directory | Source and scope | License |
|---|---|---|
| `Triangle/` | [Triangle-Simulator, revision 7a92b14](https://github.com/TriangleDataCenter/Triangle-Simulator/tree/7a92b14807ffa103b63efc4ed95f2c6f4e579a7f). Constants, tabulated spacecraft orbits and noise power spectra. | [GPL v3](LICENSE-Triangle-Simulator) |
| `Triangle_BBH/` | [Triangle-BBH, revision 7db63fd](https://github.com/TriangleDataCenter/Triangle-BBH/tree/7db63fd5a7fc38de1566754e9cbf9eb5d3cc144a). Frequency-domain waveforms and TDI response. | [GPL v3](LICENSE-Triangle-BBH) |
| `WF4Py/` | The waveform implementation bundled with the above Triangle-BBH source, derived from [WF4Py](https://github.com/CosmoStatGW/WF4Py) by Francesco Iacovelli. This is the version used with Triangle-BBH, including its `primary` option. | [GPL v3](LICENSE-WF4Py) |

The files were adapted on 2026-12-26 from the analysis copies. The links identify the corresponding upstream source versions. Package initializers and imports were changed, and unused alternatives such as BBHx, GPU backends, separate reference-frequency classes, analytic orbits and unrelated noise utilities were omitted. The archived working copy of `Waveform.py` included a different setting in an unused BBHx path. That path is outside this distribution. The retained path uses `WaveformGenerator(mode="primary")` and `modes=[(2, 2)]`. The implementation lives in `IMRPhenomHM.py` and selects the dominant IMRPhenomD mode.

Please retain the authors' copyright and license notices. The [project MIT license](../../LICENSE) does not replace the terms for these dependencies. The combined distribution including this GPL code is subject to the GPL v3 terms. The included code comes without warranty.

When using these packages, cite Du et al. (2026), *Science China Physics, Mechanics & Astronomy* **69**, 249501, and follow the upstream projects' citation instructions, including Iacovelli et al. [ApJ 941, 208](https://doi.org/10.3847/1538-4357/ac9cd4) and [ApJS 263, 2](https://doi.org/10.3847/1538-4365/ac9129).

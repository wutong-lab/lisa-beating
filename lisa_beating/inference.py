"""Appendix A injection, A/E likelihood and optional Bilby/Nessai inference."""

from pathlib import Path
import json
import time

import astropy.units as u
from astropy.cosmology import FlatLambdaCDM
import bilby
from bilby.core.prior import PriorDict
import numpy as np

from .posterior import load_draws
from ._vendor.Triangle.Constants import DAY, MPC, MOSA_labels
from ._vendor.Triangle.Orbit import Orbit
from ._vendor.Triangle.Noise import TDIPSDs
from ._vendor.Triangle_BBH.Waveform import WaveformGenerator, Mc_m1_q
from ._vendor.Triangle_BBH.Response import FDTDIResponseGenerator

ROOT = Path(__file__).resolve().parents[1]


class LensedResponseGenerator(FDTDIResponseGenerator):
    """The second image is delayed in seconds, while the backend uses days."""

    def Response(self, parameters, freqs, **kwargs):
        first = parameters.copy()
        plus = first.pop("mu_plus")
        minus = first.pop("mu_minus")
        delta_t = first.pop("Delta_t_lens")
        second = first.copy()
        second["coalescence_time"] += delta_t / DAY
        h1 = super().Response(first, freqs, **kwargs)
        h2 = super().Response(second, freqs, **kwargs)
        return np.sqrt(abs(plus)) * h1 + np.sqrt(abs(minus)) * h2


def to_sampling_coordinates(param_dict):
    """Convert beat-lensed parameters to the array used by the likelihood.

    luminosity_distance is stored as log10(D_L / Mpc), matching the unlensed
    helper and keeping the sampler on a scale-friendly distance coordinate.
    """
    return [
        np.log10(param_dict["chirp_mass"]),
        param_dict["mass_ratio"],
        param_dict["spin_1z"],
        param_dict["spin_2z"],
        param_dict["coalescence_time"],
        param_dict["coalescence_phase"],
        np.log10(param_dict["luminosity_distance"]),
        np.cos(param_dict["inclination"]),
        param_dict["longitude"],
        np.sin(param_dict["latitude"]),
        param_dict["psi"],
        param_dict["mu_plus"],
        param_dict["mu_minus"],
        param_dict["Delta_t_lens"],
    ]


def to_waveform_parameters(params):
    p = dict()
    p["chirp_mass"] = np.power(10.0, params[0])
    p["mass_ratio"] = params[1]
    p["spin_1z"] = params[2]
    p["spin_2z"] = params[3]
    p["coalescence_time"] = params[4]
    p["coalescence_phase"] = params[5]
    p["luminosity_distance"] = np.power(10.0, params[6])
    p["inclination"] = np.arccos(params[7])
    p["longitude"] = params[8]
    p["latitude"] = np.arcsin(params[9])
    p["psi"] = params[10]
    p["mu_plus"] = params[11]
    p["mu_minus"] = params[12]
    p["Delta_t_lens"] = params[13]
    return p


class BeatLikelihood(bilby.Likelihood):
    """Use the diagonal covariance of the original likelihood. The T channel has zero weight."""

    def __init__(self, response, freq, kwargs, data, power, df, injection):
        super().__init__(parameters={key: None for key in injection})
        self.gen = response
        self.freq = freq
        self.opts = kwargs
        self.data = data[:2].copy()
        self.weight = 4.0 * df / power[:2]
        self.names = tuple(injection)
        self.last_key = None
        self.last_value = None

    def log_likelihood(self):
        # Reuse one evaluation only when all 14 floating-point values match exactly.
        # This prevents last-bit ARM jitter at repeated points in the Nessai setup check.
        key = tuple(float(self.parameters[k]) for k in self.names)
        if key == self.last_key:
            return self.last_value
        p = to_waveform_parameters(to_sampling_coordinates(self.parameters))
        t = self.gen.Response(parameters=p, freqs=self.freq, **self.opts)
        r = self.data - t[:2]
        ll = -0.5 * np.sum((r.real * r.real + r.imag * r.imag) * self.weight)
        self.last_key = key
        self.last_value = float(ll) if np.isfinite(ll) else -np.inf
        return self.last_value


def prepare_likelihood(noise_seed=114514):
    """Rebuild the 90-day signal and stationary Gaussian noise from seed."""
    # The legacy RNG and A/E/T draw order determine the exact noise realization.
    rng = np.random.RandomState(noise_seed)
    t_start, duration = 30.0 * DAY, 90.0 * DAY
    t_end = t_start + duration
    fsample = 0.03
    delta_t = 1.0 / fsample
    data_frequency = np.fft.rfftfreq(n=int(duration / delta_t), d=delta_t)[1:]
    delta_f = data_frequency[1] - data_frequency[0]
    # The first 0.03 Hz transfer null is beyond Nyquist for this run.
    data_frequency = data_frequency[data_frequency >= 5.0e-5]
    orbit = Orbit(OrbitDir=str(ROOT / "ESAOrbit"), dt=DAY)
    psd = TDIPSDs(L=2.5e9, sacc=3e-15, sro=15e-12)
    response = LensedResponseGenerator(
        orbit_class=orbit, waveform_generator=WaveformGenerator(mode="primary")
    )
    opts = dict(
        tc_at_constellation=True,
        fmin=1.0e-5,
        fmax=fsample / 2,
        Nfreqs=512,
        modes=[(2, 2)],
        tmin=t_start / DAY,
        tmax=t_end / DAY,
        TDIGeneration="2nd",
        optimal_combination=True,
        interpolation_method="cubic",
    )

    cosmo = FlatLambdaCDM(H0=67.66, Om0=0.3111)
    z, mc_z, q = 10.327, 1655262.2038076802, 0.15414493971311757
    # Preserve the mass conversion and distance constant of the archived analysis.
    mc = mc_z / (1.0 + z)
    m = mc * (1.0 + q) ** (6.0 / 5.0) / q ** (3.0 / 5.0)
    injection = dict(
        chirp_mass=Mc_m1_q(m / (1.0 + q), q) * (1.0 + z),
        mass_ratio=q,
        spin_1z=0.874148,
        spin_2z=-0.925013,
        coalescence_time=t_end / DAY,
        coalescence_phase=0.23 * np.pi,
        luminosity_distance=cosmo.luminosity_distance(z).to(u.m).value / MPC,
        inclination=0.35,
        longitude=0.25 * np.pi,
        latitude=0.2,
        psi=0.4,
        mu_plus=1.5,
        mu_minus=2.5,
        Delta_t_lens=10 * DAY,
    )
    signal = response.Response(parameters=injection, freqs=data_frequency, **opts)
    arms = {key: orbit.LTTfunctions()[key](t_end) for key in MOSA_labels}
    power = np.array(
        [
            fn(data_frequency, arms)
            for fn in (psd.PSD_A2_unequal, psd.PSD_E2_unequal, psd.PSD_T2_unequal)
        ]
    )
    sigma = np.sqrt(power / 4.0 / delta_f)
    noise = rng.normal(scale=sigma) + 1.0j * rng.normal(scale=sigma)
    data = signal + noise
    like = BeatLikelihood(
        response, data_frequency, opts, data, power, delta_f, injection
    )
    priors = PriorDict()

    def uniform(name, lo, hi):
        return bilby.prior.Uniform(
            lo,
            hi,
            name=name,
            boundary="periodic" if name == "coalescence_phase" else None,
        )

    proportional = {
        "chirp_mass": (0.90, 1.1),
        "mass_ratio": (0.95, 1.05),
        "coalescence_time": (0.999, 1.001),
        "luminosity_distance": (0.8, 1.2),
    }
    absolute = {
        "spin_1z": (-0.99, 0.99),
        "spin_2z": (-0.99, 0.99),
        "coalescence_phase": (0, 2 * np.pi),
        "mu_plus": (0.1, 10.0),
        "mu_minus": (0.1, 10.0),
        "Delta_t_lens": (0.0, 20 * DAY),
    }
    for name, value in injection.items():
        if name in proportional:
            lo, hi = proportional[name]
            priors[name] = uniform(name, value * lo, value * hi)
        elif name in absolute:
            priors[name] = uniform(name, *absolute[name])
        else:
            # Inclination, longitude, latitude and polarization are fixed.
            priors[name] = value
    return injection, priors, like


def check(out, n=8):
    """Recompute the log likelihood at evenly spaced archived posterior rows."""
    ref, draws = load_draws()
    if not 1 <= n <= len(draws):
        raise ValueError(f"Use between 1 and {len(draws)} points.")
    injection, priors, like = prepare_likelihood()
    for k, value in ref["injection_parameters"].items():
        np.testing.assert_allclose(
            injection[k], value, rtol=2.0e-10, atol=1.0e-10, err_msg=k
        )
    for k in ref["search_parameter_keys"]:
        v = ref["prior_bounds"][k]
        if priors[k].boundary != v["boundary"]:
            raise ValueError(f"Prior boundary mismatch for {k}")
        np.testing.assert_allclose(
            (priors[k].minimum, priors[k].maximum),
            (v["minimum"], v["maximum"]),
            rtol=1.0e-10,
        )
    like.parameters.update(injection)
    ll_inj = like.log_likelihood()
    print(
        "Nfreq",
        len(like.freq),
        "injection",
        ll_inj,
        "nposterior",
        len(draws["log_likelihood"]),
        flush=True,
    )
    rows = []
    start = time.monotonic()
    for i in np.linspace(0, len(draws["log_likelihood"]) - 1, n, dtype=int):
        like.parameters.update({k: draws[k][i] for k in ref["search_parameter_keys"]})
        here = like.log_likelihood()
        there = draws["log_likelihood"][i]
        rows.append((int(i), there, here, here - there))
        if n <= 20 or len(rows) % 250 == 0 or len(rows) == n:
            print(f"{len(rows)}/{n}", rows[-1], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        out / "likelihood_points.csv",
        np.asarray(rows),
        delimiter=",",
        comments="",
        header="index,original_logL,recomputed_logL,difference",
    )
    r = {
        "points": len(rows),
        "noise_seed": 114514,
        "n_freq": len(like.freq),
        "injection_logL": ll_inj,
        "max_abs_difference": float(np.abs(np.asarray(rows)[:, -1]).max()),
        "seconds_per_call": (time.monotonic() - start) / n,
    }
    (out / "likelihood.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r, flush=True)
    if not np.isfinite(r["max_abs_difference"]) or r["max_abs_difference"] > 1e-5:
        raise ValueError("Log likelihood differs from the archive by more than 1e-5.")
    return r


def sample(out, *, quick=False, seed=20260604, pool=0, resume=False):
    """Run a short sampler test or start a new full inference with an explicit seed."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    label = "test_only" if quick else "BEAT01_fresh"
    settings = dict(
        nlive=32 if quick else 1000,
        max_iteration=32 if quick else None,
        stopping=0.1,
        n_pool=pool or None,
        seed=seed,
    )
    record = out / "settings.json"
    if resume and (quick or not record.is_file()):
        raise ValueError("Only resume a trusted full run containing settings.json.")
    if not resume and any(out.iterdir()):
        raise ValueError(
            "Sampling directory is not empty. Choose a fresh --out or explicitly --resume a trusted full run."
        )
    if record.exists() and json.loads(record.read_text()) != settings:
        raise ValueError("Different sampler settings. Choose a fresh --out directory.")
    record.write_text(json.dumps(settings, indent=2) + "\n")
    injection, priors, like = prepare_likelihood()
    bilby.core.utils.random.seed(seed)
    np.random.seed(seed)
    result = bilby.run_sampler(
        likelihood=like,
        priors=priors,
        sampler="nessai",
        **settings,
        injection_parameters=injection,
        outdir=str(out),
        label=label,
        plot=False,
        nessai_plot=False,
        save="json",
        resume=resume,
        clean=quick,
        use_ratio=False,
    )
    path = out / (label + "_result.json")
    if not path.is_file():
        result.save_to_file(filename=str(path), overwrite=True)
    if not path.is_file() or not len(result.posterior):
        raise ValueError("Sampler did not write a posterior.")
    print("Saved", path, "rows", len(result.posterior), flush=True)
    return path

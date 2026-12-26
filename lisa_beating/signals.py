"""Main-text simulation. See paiping_1 cells 4, 39 and plot cells 0, 3 (zero-based)."""

from pathlib import Path
import numpy as np
import astropy.units as u
from astropy import constants as Const
from astropy.cosmology import FlatLambdaCDM
from ._vendor.Triangle.Orbit import Orbit
from ._vendor.Triangle.Constants import MOSA_labels
from ._vendor.Triangle.Noise import TDIPSDs
from ._vendor.Triangle_BBH.Waveform import WaveformGenerator
from ._vendor.Triangle_BBH.Response import FDTDIResponseGenerator

ROOT = Path(__file__).resolve().parents[1]
DAY, DT = 86400.0, 10.0
MPC = 3.085677581491367e22
c, G = Const.c.value, Const.G.value
cosmo = FlatLambdaCDM(H0=67.66, Om0=0.3111)


def chirp(m1, m2):
    q = m2 / m1
    return m1 * q ** (3 / 5) / (1 + q) ** (1 / 5)


def duration(m1, m2, z, f_low=1e-4):
    """Seconds from the low-frequency cutoff to ISCO. Masses in source-frame solar masses."""
    mc_z = chirp(m1, m2) * (1 + z) * Const.M_sun.value
    m_z = (m1 + m2) * (1 + z) * Const.M_sun.value
    f_isco = c**3 / (6**1.5 * np.pi * G * m_z)
    pref = (5 / 256) * (G * mc_z / c**3) ** (-5 / 3) * np.pi ** (-8 / 3)
    return pref * (f_low ** (-8 / 3) - f_isco ** (-8 / 3))


def source(panel):
    # m1, m2, z, spin1z, spin2z, phase, inclination, longitude, latitude, psi
    if panel == "Fig1":
        return (9.13e4, 7.03e4, 5.0, 0.5, 0.3, 5.32, 0.46, 5.04, 1.32, 0.6)
    if panel in ("Fig2a", "Fig3"):
        return (63743.8, 48694.4, 6.99533, 0.223522, -0.210652, 1.0, 0.5, 1.0, 0.3, 0.6)
    if panel != "Fig2b":
        raise ValueError(panel)
    rng = np.random.default_rng(20260531)
    return (
        98529.3,
        37644.8,
        6.4307,
        -0.41,
        0.35,
        1.0,
        rng.uniform(0.0, np.pi),
        rng.uniform(0.0, 2 * np.pi),
        rng.uniform(-0.5 * np.pi, 0.5 * np.pi),
        rng.uniform(0.0, np.pi),
    )


def response(source_params, dt=DT):
    m1, m2, z, s1, s2, phase, inc, lon, lat, psi = source_params
    tc = duration(m1, m2, z)
    tobs = 2 * tc
    if tc <= 0:
        raise ValueError("Negative or zero inspiral duration")
    freq = np.fft.rfftfreq(int(tobs / dt), d=dt)[1:]
    orbit = Orbit(OrbitDir=str(ROOT / "ESAOrbit"), dt=DAY)
    gen = FDTDIResponseGenerator(
        orbit_class=orbit, waveform_generator=WaveformGenerator(mode="primary")
    )
    params = {
        "chirp_mass": chirp(m1, m2) * (1 + z),
        "mass_ratio": m2 / m1,
        "spin_1z": s1,
        "spin_2z": s2,
        "coalescence_time": tc / DAY,
        "coalescence_phase": phase,
        "luminosity_distance": cosmo.luminosity_distance(z).to(u.m).value / MPC,
        "inclination": inc,
        "longitude": lon,
        "latitude": lat,
        "psi": psi,
    }
    wf = gen.Response(
        parameters=params,
        freqs=freq,
        fmin=1.0e-5,
        fmax=0.5 / dt,
        Nfreqs=512,
        modes=[(2, 2)],
        tmin=0.0,
        tmax=tobs / DAY,
        TDIGeneration="2nd",
        optimal_combination=True,
    )
    # The observation starts at t=0. Preserve the notebook FFT convention and insert zero DC.
    h = np.fft.irfft(np.concatenate(([0.0], wf[0])))
    if not np.all(np.isfinite(h)) or not np.max(np.abs(h)) > 0:
        raise ArithmeticError("Invalid simulated response")
    return h, tc, orbit


def shifted(h, delay, dt=DT):
    """Delay by the nearest number of bins, zero-filling the fixed window without wraparound."""
    if not np.isfinite(delay) or delay < 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Use a finite, nonnegative delay and a positive time step.")
    n = int(np.round(delay / dt))
    if n == 0:
        return h.copy()
    ans = np.zeros_like(h)
    if n < len(h):
        ans[n:] = h[:-n]
    return ans


def inner_product(h1, h2, psd, delta_f):
    return 4 * np.real(np.sum(h1 * np.conj(h2) / psd) * delta_f)


def mismatch(h1, h2, psd, delta_f):
    n1 = inner_product(h1, h1, psd, delta_f)
    n2 = inner_product(h2, h2, psd, delta_f)
    if not np.isfinite([n1, n2]).all() or min(n1, n2) <= 0:
        raise ValueError("The waveforms must have finite, positive norms.")
    return max(0.0, 1.0 - abs(inner_product(h1, h2, psd, delta_f) / np.sqrt(n1 * n2)))


class Inspiral:
    """Truncate at the first coalescence. Reuse its Fourier transform and the noise PSD."""

    def __init__(self, params, dt=DT):
        h, tc, orbit = response(params, dt)
        self.dt = dt
        self.days = tc / DAY
        self.h = h[np.arange(len(h)) * dt <= tc]
        f = np.fft.rfftfreq(len(self.h), d=dt)[1:]
        self.df = f[1] - f[0]
        psds = TDIPSDs(L=2.5e9, sacc=3e-15, sro=15e-12)
        arms = {k: orbit.LTTfunctions()[k](tc) for k in MOSA_labels}
        self.psd = psds.PSD_A2_unequal(f, arms)
        self.H = np.fft.rfft(self.h)[1:]
        self.hh = inner_product(self.H, self.H, self.psd, self.df)
        self.rho = np.sqrt(self.hh)
        self.threshold = self.rho**-2
        if not np.isfinite(self.rho) or self.rho <= 0:
            raise ValueError("Invalid SNR")

    def direct(self, delay, plus, minus):
        """Direct FFT of the two-image sum. Use magnifications and delay in seconds."""
        pair = np.sqrt(np.abs(plus)) * self.h + np.sqrt(np.abs(minus)) * shifted(
            self.h, delay, self.dt
        )
        return mismatch(self.H, np.fft.rfft(pair)[1:], self.psd, self.df)

    def sis_row(self, delay, y):
        """At fixed delay only amplitudes change. Bilinearity needs one delayed FFT per row."""
        a, b = np.sqrt(1 + 1 / y), np.sqrt(1 / y - 1)
        delayed = np.fft.rfft(shifted(self.h, delay, self.dt))[1:]
        hd = inner_product(self.H, delayed, self.psd, self.df)
        dd = inner_product(delayed, delayed, self.psd, self.df)
        cross = a * self.hh + b * hd
        norm = a * a * self.hh + 2 * a * b * hd + b * b * dd
        return np.maximum(0.0, 1.0 - np.abs(cross / np.sqrt(self.hh * norm)))


def grid(sig, exact=False):
    y = np.linspace(0.01, 1.0, 100)
    days = np.linspace(0.1, 50.0, 100)
    z = np.empty((days.size, y.size))
    checks = []
    for i, d in enumerate(days):
        z[i] = sig.sis_row(d * DAY, y)
        if exact:
            indices = range(len(y))
        else:
            indices = sorted({0, 1 + (i * 37) % 98, 99})
        for j in indices:
            v = sig.direct(d * DAY, 1 + 1 / y[j], 1 / y[j] - 1)
            checks.append((i, j, z[i, j], v, abs(v - z[i, j])))
            # At y=1 the delayed image vanishes. Preserve roundoff from the direct FFT
            # there because the published contour uses a logarithmic color scale.
            if exact or j == len(y) - 1:
                z[i, j] = v
        if i % 20 == 19:
            print(f"  grid {i + 1}/100", flush=True)
    check = np.array(checks)
    if (
        not np.isfinite(check).all()
        or not np.all(np.isfinite(z))
        or np.max(check[:, -1]) > 5.0e-11
    ):
        raise ArithmeticError("SIS grid cross-check failed")
    print("  max |fast - direct| =", check[:, -1].max())
    return dict(
        y_vals=y,
        t_delay_days=days,
        mismatch_grid=z,
        threshold=sig.threshold,
        rho=sig.rho,
        duration_days=sig.days,
        checks=check,
    )


def delay_scan(sig):
    delays = np.logspace(1, 8, 100)
    # Cell 39 fixes magnifications at 1.5 and 3.0, separate from the SIS scan in Figure 2.
    ep = np.array([sig.direct(dt, 1.5, 3.0) for dt in delays])
    if not np.all(np.isfinite(ep)):
        raise ArithmeticError("Non-finite mismatch")
    return dict(
        Delta_t_list=delays,
        mismatch_vals=ep,
        threshold=sig.threshold,
        rho=sig.rho,
        duration_days=sig.days,
    )

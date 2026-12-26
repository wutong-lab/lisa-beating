"""Fast, offline tests. No Bilby, notebooks, new inference or figure generation."""

import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from lisa_beating.selection import audit
from lisa_beating.signals import (
    DAY,
    Inspiral,
    chirp,
    duration,
    inner_product,
    mismatch,
    shifted,
    source,
)
from lisa_beating.posterior import load_draws
from lisa_beating.validation import inputs


class Signals(unittest.TestCase):
    def test_delay_zero_padding_and_rounding(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        np.testing.assert_array_equal(shifted(x, 0), x)
        self.assertFalse(np.shares_memory(shifted(x, 0), x))
        np.testing.assert_array_equal(shifted(x, 18), [0, 0, 1, 2])
        np.testing.assert_array_equal(shifted(x, 40), [0, 0, 0, 0])
        np.testing.assert_array_equal(shifted(x, 50), [0, 0, 0, 0])
        for args in [(-1, 10), (np.inf, 10), (np.nan, 10), (1, 0)]:
            with self.assertRaises(ValueError):
                shifted(x, *args)

    def test_source_and_duration(self):
        self.assertAlmostEqual(chirp(2.0, 3.0), chirp(3.0, 2.0))
        self.assertEqual(source("Fig2a"), source("Fig3"))
        self.assertEqual(source("Fig2b"), source("Fig2b"))
        self.assertAlmostEqual(duration(*source("Fig1")[:3]) / DAY, 148.885, delta=0.01)
        with self.assertRaises(ValueError):
            source("bad")

    def test_noise_weighted_product(self):
        v = np.array([1 + 1j, 2 - 1j])
        w = np.array([-1 + 0j, 2 + 0j])
        psd = np.array([2.0, 5.0])
        self.assertAlmostEqual(inner_product(v, w, psd, 0.25), 0.3)
        self.assertAlmostEqual(mismatch(v, -2 * v, psd, 0.25), 0.0)
        self.assertAlmostEqual(mismatch(v, 1j * v, psd, 0.25), 1.0)
        with self.assertRaises(ValueError):
            mismatch(v, 0 * v, psd, 0.25)

    def test_sis_and_direct_match_for_toy_signal(self):
        sig = Inspiral.__new__(Inspiral)
        sig.dt = 1.0
        sig.h = np.random.default_rng(391).normal(size=128)
        sig.H = np.fft.rfft(sig.h)[1:]
        sig.psd = np.linspace(1.0, 3.0, len(sig.H))
        sig.df = 1.0 / len(sig.h)
        sig.hh = inner_product(sig.H, sig.H, sig.psd, sig.df)
        y = np.array([0.01, 0.2, 0.46, 0.95, 1.0])
        for dt in (0.0, 7.2, 127.0, 128.0, 200.0):
            exact = [sig.direct(dt, 1 + 1 / u, 1 / u - 1) for u in y]
            np.testing.assert_allclose(
                sig.sis_row(dt, y), exact, atol=1.0e-13, rtol=0.0
            )
            self.assertAlmostEqual(exact[-1], 0.0)


class Archives(unittest.TestCase):
    def test_inputs(self):
        with contextlib.redirect_stdout(io.StringIO()):
            inputs()

    def test_posterior_units_and_signs(self):
        meta, df = load_draws()
        inj = meta["injection_parameters"]
        self.assertEqual(
            (inj["mu_plus"], inj["mu_minus"], inj["Delta_t_lens"] / DAY),
            (1.5, 2.5, 10.0),
        )
        np.testing.assert_allclose(
            np.percentile(df.Delta_t_lens / DAY, [16, 50, 84]),
            [7.91828257, 12.94840499, 18.02289040],
            rtol=1.0e-8,
        )
        np.testing.assert_allclose(
            df[["mu_plus", "mu_minus"]].median(), [1.75265405, 1.80782924], rtol=1.0e-8
        )

    def test_ordered_catalog_trace(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            result = audit(tmp)
            self.assertEqual(result["skipped"], {"empty": 1, "index_2048": 11})
            self.assertAlmostEqual(result["fraction_of_196"], 14 / 196)
            self.assertAlmostEqual(result["fraction_of_92"], 14 / 92)
            ids = (Path(tmp) / "identified_14.csv").read_text().splitlines()
            self.assertEqual(len(ids), 15)


if __name__ == "__main__":
    unittest.main()

"""Tests of cone.py on synthetic curves only. No data file is read here.

Run:  .venvs\\physenv\\Scripts\\python.exe -I -B scripts\\closure\\test_cone.py
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import cone  # noqa: E402

K = 12
k = np.arange(K + 1)


def mixture(rng, m=None):
    m = m or int(rng.integers(1, 6))
    x = rng.uniform(0.05, 0.98, m)
    w = rng.exponential(1.0, m)
    return (w[:, None] * x[:, None] ** k).sum(0)


def diag_fit(c, rel, **kw):
    s = rel * np.abs(c)
    return cone.ConeFit(K, np.arange(K + 1), np.diag(s ** 2), scale=np.abs(c).max(), **kw)


class ExactSequences(unittest.TestCase):
    def test_positive_mixtures_are_in_the_cone(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            h, l = cone.min_eigs(mixture(rng))
            self.assertGreater(min(h, l), -1e-12)

    def test_gaussian_is_outside_and_fails_the_weaker_checks(self):
        c = np.exp(-(0.1 * k) ** 2)
        self.assertLess(min(cone.min_eigs(c)), -1e-2)
        self.assertGreater(cone.logconvex_violations(c), 0)
        self.assertGreater(cone.pairwise_violations(c), 0)

    def test_logconvex_but_not_cm(self):
        t = 0.25 * k
        c = np.exp(-t) - 0.10 * np.exp(-2 * t) + 0.5 * np.exp(-3 * t)
        self.assertEqual(cone.logconvex_violations(c), 0)
        self.assertEqual(cone.pairwise_violations(c), 0)
        self.assertLess(cone.min_eigs(c)[0], -1e-4)

    def test_odd_K_is_refused(self):
        with self.assertRaises(ValueError):
            cone.hankel_pair(np.ones(12))


class Fitting(unittest.TestCase):
    def test_noiseless_mixture_gives_zero(self):
        rng = np.random.default_rng(2)
        for _ in range(10):
            c = mixture(rng)
            f = diag_fit(c, 1e-3).fit(c)
            self.assertLess(f["D"], 1e-6)

    def test_gaussian_is_refuted(self):
        c = np.exp(-(0.1 * k) ** 2)
        F = diag_fit(c, 1e-3)
        f = F.fit(c)
        self.assertLess(F.p_cons(f["D"]), 1e-12)

    def test_sdp_never_above_grid_and_close_to_it(self):
        rng = np.random.default_rng(3)
        gaps = []
        for _ in range(40):
            c = mixture(rng)
            y = c + 0.01 * np.abs(c) * rng.standard_normal(K + 1)
            f = diag_fit(c, 0.01).fit(y)
            self.assertLessEqual(f["chi2_sdp"], f["chi2_grid"] + 1e-5)
            gaps.append(f["gap"])
        self.assertLess(np.median(gaps), 0.1)

    def test_p_cons_is_conservative_under_H0(self):
        rng = np.random.default_rng(4)
        c = 0.6 * 0.9 ** k + 0.4 * 0.5 ** k
        F = diag_fit(c, 0.01)
        p = [F.p_cons(F.fit(c + 0.01 * c * rng.standard_normal(K + 1))["D"]) for _ in range(300)]
        self.assertLessEqual(np.mean(np.array(p) < 0.01), 0.02)
        self.assertLessEqual(np.mean(np.array(p) < 0.10), 0.12)

    def test_fixed_c0(self):
        c = 0.6 * 0.9 ** k + 0.4 * 0.5 ** k
        idx = np.arange(1, K + 1)
        S = np.diag((1e-3 * c[1:]) ** 2)
        F = cone.ConeFit(K, idx, S, scale=1.0, fixed0=1.0)
        self.assertLess(F.fit(c[1:])["D"], 1e-6)
        rising = c.copy()
        rising[1:] *= 1.05                       # above c_0 = 1 at t > 0: mass > 1
        f = F.fit(rising[1:])
        self.assertLess(F.p_cons(f["D"]), 1e-6)

    def test_offset_absorbs_a_negative_constant(self):
        c = 0.5 * 0.8 ** k + 0.5 * 0.5 ** k - 0.2      # goes negative: outside the cone
        c = c / c[0]
        self.assertLess(c[-1], 0)
        idx = np.arange(1, K + 1)
        S = np.diag((1e-3 * np.ones(K)) ** 2)
        prim = cone.ConeFit(K, idx, S, scale=1.0, fixed0=1.0)
        offs = cone.ConeFit(K, idx, S, scale=1.0, fixed0=1.0, offset=True)
        self.assertLess(prim.p_cons(prim.fit(c[1:])["D"]), 1e-6)
        self.assertLess(offs.fit(c[1:])["D"], 1e-6)

    def test_odd_conditions_hold_on_positive_measures(self):
        rng = np.random.default_rng(11)
        j = np.arange(12)
        for _ in range(300):
            m = int(rng.integers(1, 6))
            x = rng.uniform(0, 1, m); x[0] = 1.0 if rng.random() < 0.2 else x[0]
            d = (rng.exponential(1, m)[:, None] * x[:, None] ** j).sum(0)
            P, Q = cone.odd_pair(d)
            self.assertGreater(min(np.linalg.eigvalsh(P).min(), np.linalg.eigvalsh(Q).min()), -1e-12)

    def test_offset_version_never_fails_and_never_exceeds_primary(self):
        rng = np.random.default_rng(12)
        c = 0.7 * 0.85 ** k + 0.3 * 0.4 ** k
        idx = np.arange(1, K + 1)
        S = np.diag((0.005 * np.ones(K)) ** 2)
        prim = cone.ConeFit(K, idx, S, scale=1.0, fixed0=1.0)
        offs = cone.ConeFit(K, idx, S, scale=1.0, fixed0=1.0, offset=True)
        for _ in range(100):
            y = c[1:] + 0.005 * rng.standard_normal(K)
            fp, fo = prim.fit(y), offs.fit(y)
            self.assertTrue(np.isfinite(fo["chi2_sdp"]), fo["sdp_status"])
            self.assertLessEqual(fo["D"], fp["D"] + 1e-4)
            self.assertGreater(cone.point_min_eig(fo["sdp_point"], True), -1e-6)

    def test_offset_closure_point_linear_decay(self):
        m = 1 - 0.05 * k                                 # limit of b -> -infinity
        idx = np.arange(1, K + 1)
        offs = cone.ConeFit(K, idx, np.diag((1e-3 * np.ones(K)) ** 2), scale=1.0, fixed0=1.0, offset=True)
        self.assertLess(offs.fit(m[1:])["chi2_sdp"], 1e-4)

    def test_bootstrap_is_reproducible_and_in_range(self):
        c = 0.6 * 0.9 ** k + 0.4 * 0.5 ** k
        F = diag_fit(c, 0.01)
        y = c + 0.01 * c * np.random.default_rng(5).standard_normal(K + 1)
        f = F.fit(y)
        p1, _ = F.bootstrap(f["centre"], f["D"], 50, np.random.default_rng(9))
        p2, _ = F.bootstrap(f["centre"], f["D"], 50, np.random.default_rng(9))
        self.assertEqual(p1, p2)
        self.assertTrue(0 < p1 <= 1)


class P31Observable(unittest.TestCase):
    def test_delta_method_matches_monte_carlo(self):
        rng = np.random.default_rng(6)
        # Z_0 noisy and the rest precise, so the shared-A covariance dominates and is tested
        # with power (Monte Carlo standard error ~1 % of it).
        Zt = 0.9 * np.exp(-np.arange(5) / 3.0)
        N = np.array([2000, 200000, 200000, 200000, 200000])
        for arm, Ztrue in (("echo", Zt), ("t1ref", -Zt)):
            _, _, S = cone.p31_observable(Ztrue, N, arm)
            cs = []
            for _ in range(20000):
                p0 = (1 + Ztrue) / 2
                Zs = 2 * rng.binomial(N, p0) / N - 1
                cs.append(cone.p31_observable(Zs, N, arm)[1][1:])
            Smc = np.cov(np.array(cs).T)
            np.testing.assert_allclose(np.diag(S), np.diag(Smc), rtol=0.05)
            np.testing.assert_allclose(S[0, 1:], Smc[0, 1:], rtol=0.05)

    def test_t1ref_observable_is_one_at_zero(self):
        A, c, _ = cone.p31_observable(np.array([-0.9, -0.5, 0.0, 0.5, 0.8]), np.full(5, 1000), "t1ref")
        self.assertAlmostEqual(A, 0.9)
        self.assertEqual(c[0], 1.0)
        self.assertAlmostEqual(c[2], 0.5)


class K6Parsing(unittest.TestCase):
    def test_header_two_columns_and_bom(self):
        body = "\n".join(f"{0.01 * i:.4f}\t{int(1000 * np.exp(-i / 50))}" for i in range(300))
        raw = ("Title: something 12\nBins 300\n" + body + "\n*END\n").encode("utf-16")
        y, why = cone.parse_counts(raw)
        self.assertEqual(why, "ok")
        self.assertEqual(len(y), 300)
        self.assertEqual(y[0], 1000)

    def test_inadmissible_files(self):
        self.assertIsNone(cone.parse_counts(b"\n".join(b"5" for _ in range(100)))[0])
        self.assertIsNone(cone.parse_counts(b"\n".join(b"-1" for _ in range(300)))[0])
        self.assertIsNone(cone.parse_counts(b"\n".join(b"1.5" for _ in range(300)))[0])

    def test_window_and_blocks(self):
        n = 1000
        y = np.zeros(n)
        y[100:] = np.round(1e5 * np.exp(-np.arange(n - 100) / 150.0))
        p, s, e = cone.tail_window(y, 0.5)
        self.assertEqual(p, 100)
        self.assertTrue(y[s] <= 0.5 * y[p] < y[s - 1])
        self.assertEqual(e, n - 1 - 50)
        S, info = cone.blocks(y, s, e)
        self.assertEqual(info["M"], 25)
        self.assertEqual(S.sum(), y[s:s + 25 * info["width"]].sum())
        low = y * 2e-4
        S2, info2 = cone.blocks(np.round(low), s, e)
        self.assertTrue(info2 is None or info2["M"] < 25)

    def test_block_sums_of_a_convolved_mixture_stay_in_the_cone(self):
        t = np.arange(4000) * 0.01
        f = 0.6 * np.exp(-t / 2.5) + 0.4 * np.exp(-t / 0.8)
        g = np.exp(-0.5 * ((t - 0.5) / 0.08) ** 2)
        m = np.convolve(g, f)[:len(t)]
        _, s, e = cone.tail_window(m, 0.5)
        S, _ = cone.blocks(m * 1e12, s, e)
        self.assertGreater(min(cone.min_eigs(S)), -1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)

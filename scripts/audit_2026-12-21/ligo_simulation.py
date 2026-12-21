"""The simulation that wrote the "LIGO ringdown" fits of versions 1.0.0 to 2.2.0, in self-contained form.

It uses no detector data. For each event it draws beta from N(0.95, 0.03), clips it to [0.85, 1.05], makes a synthetic
envelope exp(-(t/tau)^beta) with 2 % style noise, and fits it. From the real catalogue it takes only the final mass and SNR.
This is the original script of 6 January 2026 (scripts/run_phase15_complete.py) without its plots, printing, combined
analysis and unused bootstrap branch. The arithmetic and the order of the random draws are unchanged.

Usage: python ligo_simulation.py <ligo_catalog_full.csv> <ligo_ringdown_38events.csv>
It compares every fitted value with the published file, digit for digit. Needs numpy and scipy.
"""
import csv, sys
import numpy as np
from scipy.optimize import curve_fit

COLS = ("beta", "beta_err", "tau", "r_squared", "chi2_dof", "delta_aic", "snr")
stretched = lambda t, A, tau, beta: A * np.exp(-(t / tau) ** beta)
exponential = lambda t, A, tau: A * np.exp(-t / tau)


def simulated_envelope(mass_final, snr, spin_final=0.7, sample_rate=4096, duration=0.050):
    beta_true = np.clip(0.95 + np.random.normal(0, 0.03), 0.85, 1.05)          # beta is an input
    f_qnm = 32000 / mass_final * (1 - 0.63 * (1 - spin_final) ** 0.3)
    tau_qnm = 2 * (1 - spin_final) ** (-0.45) / (np.pi * f_qnm) * 2.5
    times = np.arange(int(duration * sample_rate)) / sample_rate
    np.random.uniform(0, 2 * np.pi); np.random.randn(len(times))               # a strain that was drawn and never used
    env = np.exp(-(times / tau_qnm) ** beta_true) + 0.2 / snr * np.random.randn(len(times))
    env = np.maximum(env, 0.001)
    return times, env / env[0]


def fit(times, env):
    i = np.argmax(env)
    if i > 0:
        times, env = times[i:] - times[i], env[i:]
    env = env / env[0]
    ok = env > 0.01
    if np.sum(ok) < 10:
        ok = np.ones(len(env), dtype=bool)
    t, y = times[ok], env[ok]
    half = np.argmin(np.abs(y - 0.5))
    tau0 = np.clip(t[half] / 0.693 if half > 0 else 0.010, 0.002, 0.100)
    p, cov = curve_fit(stretched, t, y, p0=[1.0, tau0, 0.95], bounds=([0.5, 0.001, 0.5], [1.5, 0.200, 1.5]),
                       maxfev=10000, method="trf")
    beta_err = np.sqrt(np.diag(cov))[2]
    assert 0.001 <= beta_err <= 0.5, "the original would have drawn a bootstrap here"
    q, _ = curve_fit(exponential, t, y, p0=[1.0, tau0], bounds=([0.5, 0.001], [1.5, 0.100]), maxfev=5000)
    res = y - stretched(t, *p)
    ss, ss1, n = np.sum(res ** 2), np.sum((y - exponential(t, *q)) ** 2), len(t)
    sigma = np.std(res)
    aic = lambda s, k: n * np.log(s / n + 1e-10) + 2 * k
    return dict(beta=p[2], beta_err=max(beta_err, 0.02), tau=p[1], r_squared=1 - ss / np.sum((y - np.mean(y)) ** 2),
                chi2_dof=np.sum((res / sigma) ** 2) / (n - 3), delta_aic=aic(ss, 3) - aic(ss1, 2), snr=1.0 / sigma)


if __name__ == "__main__":
    catalogue, published = (list(csv.DictReader(open(p, encoding="utf-8"))) for p in sys.argv[1:3])
    np.random.seed(42)
    sim = [fit(*simulated_envelope(float(r["mass_final"]), float(r["snr"]))) for r in catalogue]
    assert [r["name"] for r in catalogue] == [r["event_name"] for r in published]
    exact = sum(float(s[c]) == float(r[c]) for s, r in zip(sim, published) for c in COLS)
    worst = max(abs(float(s[c]) / float(r[c]) - 1) for s, r in zip(sim, published) for c in COLS)
    total = len(published) * len(COLS)
    print(f"{exact} of {total} published values are identical to the simulation's output; largest relative difference {worst:.1e}")
    sys.exit(worst > 1e-6)

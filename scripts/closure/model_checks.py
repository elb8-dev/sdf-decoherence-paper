"""The noise-free statements of the closing paper (Secs. III, IV.D, V and VII.A), checked in 60-digit arithmetic.

A sampled curve is in the cone when both matrices of the truncated Hausdorff moment problem are positive semidefinite.
The number printed is the smallest eigenvalue of the two, divided by the largest value of the curve.
Usage: python scripts/closure/model_checks.py   (exits with 1 if any statement fails)
"""
import sys
from mpmath import mp, mpf, matrix, eigsy, exp, cos, sin, sqrt, log

mp.dps = 60
bad = 0


def margin(c):
    n = (len(c) - 1) // 2
    H = matrix(n + 1, n + 1); L = matrix(n, n)
    for i in range(n + 1):
        for j in range(n + 1):
            H[i, j] = c[i + j]
    for i in range(n):
        for j in range(n):
            L[i, j] = c[i + j + 1] - c[i + j + 2]
    low = lambda M: min(eigsy(M, eigvals_only=True))
    return min(low(H), low(L)) / max(abs(x) for x in c)


def say(ok, text):
    global bad
    bad += not ok
    print("ok   " if ok else "FAIL ", text)


def check(name, C, t0, t1, accepted, K=12):
    m = margin([C(mpf(t0) + k * (mpf(t1) - mpf(t0)) / K) for k in range(K + 1)])
    say((m > -mpf(10) ** -45) == accepted, f"{'accepted' if accepted else 'refuted '}  {float(m):+.2e}  {name}")


def lossy_mode(g, kappa):
    """Excited-state population of a qubit coupled at rate g to a mode that decays at rate kappa (one excitation)."""
    root = sqrt(mpf(kappa) ** 2 / 16 - mpf(g) ** 2 + 0j)
    r1, r2 = -mpf(kappa) / 4 + root, -mpf(kappa) / 4 - root
    return lambda t: abs((-r2 * exp(r1 * t) + r1 * exp(r2 * t)) / (r1 - r2)) ** 2


# Sec. V: standard models
check("Markovian decay exp(-t)", lambda t: exp(-t), 0, 3, True)
check("two dephasing rates, (exp(-t) + exp(-3t))/2", lambda t: (exp(-t) + exp(-3 * t)) / 2, 0, 3, True)
check("Gaussian echo decay exp(-t^2)", lambda t: exp(-t * t), 0, 2, False)
check("resonant exchange cos^2(t)", lambda t: cos(t) ** 2, 0, 1.4, False)
check("lossy mode, strong coupling, kappa = 0.2 g", lossy_mode(1, 0.2), 0, 1.4, False)
check("lossy mode, Purcell regime, kappa = 40 g, fine grid", lossy_mode(1, 40), 0, 1, False)
check("lossy mode, Purcell regime, kappa = 40 g, first point at 5/kappa", lossy_mode(1, 40), 0.125, 15, False)

# Sec. IV.D: decreasing, log-convex and pairwise consistent, yet not a mixture
c = [(exp(-t) - exp(-2 * t) / 10 + exp(-3 * t) / 2) / (mpf(14) / 10) for t in (mpf(k) / 4 for k in range(13))]
say(c[0] == 1 and all(a > b for a, b in zip(c, c[1:])), "counterexample: c(0) = 1 and decreasing")
say(all(c[k - 1] * c[k + 1] >= c[k] ** 2 for k in range(1, 12)), "counterexample: log-convex")
say(all(c[i + j] >= c[i] * c[j] for i in range(13) for j in range(13 - i)), "counterexample: satisfies the pairwise inequality")
m = margin(c)
say(abs(m + mpf("2.6e-4")) < mpf("0.05e-4"), f"counterexample: smallest eigenvalue {float(m):+.2e} of the largest value")

# Sec. III: local exponent at most 1 everywhere, yet not log-convex
f = lambda x: sqrt(x) * (1 + mpf("0.16") * sin(3 * log(x)))
beta = lambda u: mpf(1) / 2 + mpf("0.48") * cos(3 * u) / (1 + mpf("0.16") * sin(3 * u))          # d ln f / d ln x, u = ln x
us = [mpf(k) * 2 * mp.pi / 3 / 2000 for k in range(2001)]                                          # one full period in ln x
say(max(beta(u) for u in us) <= 1, f"local exponent: at most {float(max(beta(u) for u in us)):.3f} over a full period")
xs = [mpf(k) / 20 for k in range(1, 200)]
say(any(f(a) + f(b) > 2 * f((a + b) / 2) + mpf(10) ** -12 for a, b in zip(xs, xs[2:])), "local exponent: f is not concave, so exp(-f) is not a mixture")

# Sec. VII.A: a single exponential of lifetime 4, seen through a response with 2 % of its area in a tail of lifetime 1
tail = lambda t: mpf("0.98") * exp(-t / 4) + mpf("0.02") * (exp(-t / 4) - exp(-t)) / (1 - mpf(1) / 4)
check("exponential decay through a response with a 2 % exponential tail", tail, 2, 14, False)
sys.exit(bad > 0)

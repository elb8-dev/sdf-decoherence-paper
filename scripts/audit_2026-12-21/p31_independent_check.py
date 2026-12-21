"""Independent re-check of WP2b on P31, from the raw bitstrings, sharing no code with scripts/closure/.

1. chi2_min of every echo and T1 curve against the recorded value (free amplitude, own NNLS grid).
2. How much circuit-to-circuit variation of the decay rate is enough to make the test refute,
   when every single circuit is Markovian. Sufficiency only: it does not show that this is what happened.
   For the echo it is done twice: the whole decay rate varies, or only its pure-dephasing part does (the
   relaxation part, t/(2 T1) with T1 from the same qubit's T1 arm, stays fixed).
Writes output/closure_chi2min/PAPER_NUMBERS_drift_limit.json, which the closing paper quotes.
Usage: .venvs/physenv/Scripts/python.exe -I -X utf8 scripts/audit_2026-12-21/p31_independent_check.py
"""
import gzip, json, pathlib
import numpy as np
from scipy.optimize import curve_fit, nnls
from scipy.stats import chi2

ROOT = pathlib.Path(__file__).resolve().parents[2]
load = lambda p: json.loads(gzip.open(ROOT / p).read())
raw = load("output/phase31_gram_on_hardware/RAW_20260825T224207Z.json.gz")
rec = load("output/closure_chi2min/RESULTS_20261221T202652Z.json.gz")["results"]["p31"]
LEVEL = chi2.isf(5e-4, 12)
rng = np.random.default_rng(11)


def basis(n):
    x = np.unique(np.concatenate([[0.0], np.exp(-np.logspace(-5, 2, n)), [1.0]]))
    return x[None, :] ** np.arange(13)[:, None]


def curve(arm, q):
    P, s = [], []
    for c in sorted((c for c in raw["raw_counts"] if c["arm"] == arm), key=lambda c: c["delay_us"]):
        n = c["total"]
        p = sum(v for b, v in c["counts"].items() if b[::-1][q] == "1") / n
        e = np.sqrt(p * (1 - p) / n)
        P.append(1 - 2 * p if arm == "echo" else p)
        s.append(2 * e if arm == "echo" else e)
    return np.array(P), np.array(s)


def fit(V, C, s):
    w, r = nnls(V / s[:, None], C / s, maxiter=200000)
    return V @ w, r * r


SPREADS = (0, .005, .01, .015, .02, .03, .04, .05, .06, .07, .085, .10)
REPS = 50                                   # per qubit and spread: 1,000 simulated curves per point
fine, coarse = basis(1500), basis(500)
out = dict(note="Post hoc sufficiency calculation, not part of the sealed plan. Each circuit is Markovian; its "
                "log-decay is multiplied by 1 + eps*N(0,1), independently per circuit, around the nearest "
                "completely monotone curve of each qubit.", level_D=float(LEVEL), reps_per_qubit=REPS, seed=11, arms={})
for arm in ("echo", "t1ref"):
    data = [curve(arm, q) for q in range(20)]
    fits = [fit(fine, *d) for d in data]
    D = np.array([f[1] for f in fits])
    R = np.array([c["primary"]["D"] for c in sorted(rec[arm]["curves"], key=lambda c: c["qubit"])])
    resid = np.array([(d[0] - f[0]) / d[1] for d, f in zip(data, fits)])[:, 1:]
    corr = (np.corrcoef(resid).sum() - 20) / 380
    print(f"{arm}: largest difference from the recorded D {np.abs(D - R).max():.2f} (largest D {R.max():.1f}); "
          f"{(D > LEVEL).sum()}/20 above the level, median D {np.median(D):.1f}, residual correlation {corr:.3f}")
    row = dict(max_abs_diff_from_record=float(np.abs(D - R).max()), observed_above_level=int((D > LEVEL).sum()),
               observed_median_D=float(np.median(D)), mean_residual_correlation=float(corr),
               spread=list(SPREADS), refuted_fraction=[], median_D=[])
    for eps in SPREADS:
        v = []
        for (m, _), (_, s) in zip(fits, data):
            m = np.clip(m, 1e-4, None)
            for _ in range(REPS):
                c = m[0] * (m / m[0]) ** (1 + eps * rng.standard_normal(13))
                v.append(fit(coarse, c + s * rng.standard_normal(13), s)[1])
        row["refuted_fraction"].append(float(np.mean(np.array(v) > LEVEL)))
        row["median_D"].append(float(np.median(v)))
        print(f"   rate varies {eps:5.1%} between circuits: {row['refuted_fraction'][-1]:6.1%} refuted, median D {row['median_D'][-1]:6.1f}")
    out["arms"][arm] = row

# The echo again, with only the pure-dephasing part of the log-decay varying between circuits.
data, t1data = [curve("echo", q) for q in range(20)], [curve("t1ref", q) for q in range(20)]
times = {a: np.array(sorted(c["delay_us"] for c in raw["raw_counts"] if c["arm"] == a)) for a in ("echo", "t1ref")}
T1 = np.array([curve_fit(lambda t, A, T: A * np.exp(-t / T), times["t1ref"], C, p0=(C[0], 200.0), sigma=s)[0][1] for C, s in t1data])
fits = [fit(fine, *d) for d in data]
signs = np.array([np.sign(d[0] - f[0])[1:] for d, f in zip(data, fits)])
out["arms"]["echo"].update(residual_sign_changes=int((signs[:, 1:] != signs[:, :-1]).sum()), residual_steps=int(signs[:, 1:].size))
print(f"echo: residual signs change in {out['arms']['echo']['residual_sign_changes']} of {out['arms']['echo']['residual_steps']} steps; "
      f"median T1 {np.median(T1):.0f} us")
row = dict(note="Only the pure-dephasing part of the echo log-decay varies.", median_T1_us=float(np.median(T1)),
           spread=[*SPREADS[1:], .12, .15], refuted_fraction=[], median_D=[], qubits_at_T1_limit=0)
rng = np.random.default_rng(12)
relax = [times["echo"] / (2 * T) for T in T1]
deph = [np.minimum(np.log(np.clip(m, 1e-4, None) / m[0]) + r, 0.0) for (m, _), r in zip(fits, relax)]
row["qubits_at_T1_limit"] = int(sum(d[-1] == 0.0 for d in deph))
for eps in row["spread"]:
    v = []
    for (m, _), (_, s), r, d in zip(fits, data, relax, deph):
        for _ in range(REPS):
            c = m[0] * np.exp(-r + d * (1 + eps * rng.standard_normal(13)))
            v.append(fit(coarse, c + s * rng.standard_normal(13), s)[1])
    row["refuted_fraction"].append(float(np.mean(np.array(v) > LEVEL)))
    row["median_D"].append(float(np.median(v)))
    print(f"   dephasing part varies {eps:5.1%}: {row['refuted_fraction'][-1]:6.1%} refuted, median D {row['median_D'][-1]:6.1f}")
out["arms"]["echo_dephasing_part_only"] = row
(ROOT / "output/closure_chi2min/PAPER_NUMBERS_drift_limit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

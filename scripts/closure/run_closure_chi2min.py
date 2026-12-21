"""Runner for PREREG-CLOSURE-CHI2MIN-001 (sdf-lab/probes/prereg_closure_chi2min.json, sealed 2026-12-21).

Stage 0 (--stage0) computes no statistic of the plan. It verifies the seal, the data hashes and
the synthetic tests, checks that the P31 loader reproduces the published NNLS numbers, and applies
the admission rules to every curve and file. Stage 1 (--run) repeats stage 0 and then makes the
plan's single pass, writing output/closure_chi2min/RESULTS_<stamp>.json. --selftest runs the whole
pipeline on synthetic stand-ins for the data files, with a small bootstrap.

Run:  .venvs\\physenv\\Scripts\\python.exe -I -B scripts\\closure\\run_closure_chi2min.py --stage0
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import pathlib
import re
import sys
import time
import unittest
import warnings
import zipfile
from datetime import datetime, timezone

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import cone  # noqa: E402
from scipy.optimize import nnls  # noqa: E402
from scipy.stats import chi2 as chi2d  # noqa: E402

ROOT = HERE.parents[1]
PREREG = ROOT / "sdf-lab" / "probes" / "prereg_closure_chi2min.json"
SEAL = ROOT / "sdf-lab" / "probes" / "prereg_closure_chi2min.sha512"
P31_DIR = ROOT / "output" / "phase31_gram_on_hardware"
RAW = P31_DIR / "RAW_20260825T224207Z.json.gz"
DRIFT = P31_DIR / "DRIFT_RAW_20260825T225421Z.json.gz"
PAPER_NUMBERS = P31_DIR / "PAPER_NUMBERS_20260825T224207Z.json"
ZIP = ROOT / "output" / "closure_chi2min" / "k6_download" / "Data.zip"
OUT = ROOT / "output" / "closure_chi2min"
EXPECTED_SHA256 = {
    RAW.name: "7aaa7edb73f661ddaf82cae58ac00847e4873e4b33fb7ec130a447cde7488e5d",
    DRIFT.name: "25c71637600eccec2f9123f347a8fc8045ee0caf534a32dabe635167698ef172",
    ZIP.name: "aed1237dd6bafde385ff508307b67129aa7eb44ef140e08b23f1d53f4da0e845",  # md5 = Zenodo's
}
MASTER_SEED = 20261221
B_BOOT = 2000
ALPHA = 0.01

# Every reading of the plan that its text does not settle word for word. Fixed before stage 1.
IMPLEMENTATION_CHOICES = [
    "Solver: cvxpy 1.10 with Clarabel, tol_gap_abs = tol_gap_rel = tol_feas = 1e-10. Clarabel "
    "often stops short of 1e-10 and returns 'optimal_inaccurate'; every status is recorded, and "
    "D = min(chi2_SDP, chi2_grid) is always the chi2 of an explicit point.",
    "Free-offset version: the infimum over b is computed on the closure of the same set, through "
    "first differences d_k = m_k - m_(k+1), which must be a Hausdorff moment sequence of odd "
    "degree K-1. Same infimum; the free-b form is not attained when b -> -infinity and made the "
    "solver fail in 44 % of synthetic fits. The grid route keeps the literal free b (+1/-1 columns).",
    "Grid route with c_0 fixed: the equality is imposed by a penalty row (weight 1e6 x max|W|); "
    "the x = 0 atom takes up the slack, so the constraint is sum of other weights <= c_0.",
    "Bootstrap: B = 2,000 Gaussian replicas around the point that attains D, with the curve's "
    "covariance; each replica is refitted with the same D = min(SDP, grid). p_boot = (1 + #{D* >= "
    "D}) / (B + 1). Seeds: SeedSequence([20261221, first 8 bytes of sha256(curve id)]).",
    "P31: delays sorted; k = 0 is the zero delay. var(Z_k) = max(1 - Z_k^2, 1e-9)/N_k, as the "
    "published scripts clip it. The fitted points are c_1..c_12 (m = 12).",
    "K6 parsing: a data line is one whose tokens (split on whitespace, ',' or ';') all parse as "
    "numbers; the counts are its last token. All other lines are header lines.",
    "K6 window: peak = first bin of maximum count; start = first bin after the peak with count <= "
    "frac x peak; end (inclusive) = (n - 1) - floor(0.05 n). Blocks of floor(L / M) bins, the "
    "remainder dropped at the end.",
    "K6 decision when only the 0.2-start version is inadmissible: the file cannot be REFUTED; it is "
    "WEAK if the 0.5-start version is below the level, ACCEPTED otherwise. If the 0.5-start version "
    "is inadmissible, the file is INADMISSIBLE.",
    "K6 Bonferroni denominators are the class sizes the plan lists (25, 5, 11, 57), whether or not "
    "every file is admitted.",
    "IRF check: on the raw IRF counts, IRF[start]/max(IRF) when the IRF and the decay have the same "
    "number of bins; otherwise 'not comparable' (no flag).",
    "FLAGGED: |chi2_grid - chi2_SDP| > 1 in any version, or an IRF ratio above 1e-3.",
    "Synthetic demonstration: c(t) = exp(-t) - 0.10 exp(-2t) + 0.5 exp(-3t), t = 0.25 k, k = 0..12; "
    "sigma_k = r c_k, diagonal; all 13 points fitted (m = 13); the same 1,000 standard-normal "
    "draws at every r (common random numbers); r_50 by bisection on log10 r over [-8, -2], 14 steps.",
    "Predictions: 'a majority' of 20 = at least 11; 'accepted' = verdict ACCEPTED (WEAK is not "
    "accepted); class 3 'accepted' = no file REFUTED.",
    "Order of work, disclosed: before stage 1, (a) a self-test ran the whole pipeline on synthetic "
    "stand-ins for the three data files, including the synthetic demonstration with the same seed "
    "(it does not depend on data); (b) stage 0 ran on the real data. Stage 0 computes no statistic "
    "of the plan: it checks the seal, the hashes, the tests, reproduces the published P31 NNLS "
    "(echo median 12.4288, 17 NO-PSD; t1ref 0.99, 1 NO-PSD) and applies the admission rules.",
]

K6_CLASSES = {
    "class1_single_dyes": dict(
        files=[f"Table 1/TCSPC/Sample_MA_{d} - {i}.txt"
               for d in ("Coumarin 153", "Coumarin 307", "Coumarin 314", "Coumarin 6", "Fluorescein")
               for i in range(1, 6)],
        irf="Table 1/TCSPC/Scatterer_MA_Ludox.txt", size=25),
    "class2_dye_mixtures": dict(
        files=[f"Figure 7/TCSPC/C6({p}%)-C307({100 - p}%).txt" for p in (100, 75, 50, 25, 0)],
        irf=None, size=5),
    "class3_NADH": dict(
        files=[("Figure 5/TCSPC/Sample_V_NADH 25 .txt" if v == 25 else f"Figure 5/TCSPC/Sample_V_NADH {v}.txt")
               for v in range(25, 46, 2)],
        irf="Figure 5/TCSPC/Sample_V_IRF.txt", size=11),
    "class3_tissue": dict(
        files=[f"Figure 8/TCSPC/Sample_MA_pos_{p}_{r}.txt" for p in range(1, 20) for r in range(1, 4)],
        irf="Figure 8/TCSPC/Scatterer_MA_irf.txt", size=57),
}


# ── provenance ─────────────────────────────────────────────────────────────
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_seal():
    text = PREREG.read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
    got = hashlib.sha512(text.encode("utf-8")).hexdigest()
    declared = SEAL.read_text(encoding="utf-8").split()[0].lower()
    if got != declared:
        raise SystemExit(f"SEAL BROKEN: {got} != {declared}")
    return got


def run_tests():
    import test_cone
    suite = unittest.defaultTestLoader.loadTestsFromModule(test_cone)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(f"TESTS FAILED: {len(res.failures)} failures, {len(res.errors)} errors")
    return res.testsRun


# ── P31 ────────────────────────────────────────────────────────────────────
def load_bundle(p):
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def zq(counts, Q):
    """<Z> per qubit; qiskit bit strings are little-endian. Copied from scripts/p31_paper_numbers.py."""
    tot = sum(counts.values()); acc = np.zeros(Q)
    for s, c in counts.items():
        bb = s.replace(" ", "")[::-1]
        for q in range(Q):
            acc[q] += (1 if bb[q] == "0" else -1) * c
    return acc / tot


def arm_table(bundle, arm):
    """Delays (sorted, 0 first), Z[delay, qubit], N[delay]."""
    Q = bundle["Q"]
    pts = {r["delay_us"]: r["counts"] for r in bundle["raw_counts"] if r["arm"] == arm}
    nks = {r["delay_us"]: r["total"] for r in bundle["raw_counts"] if r["arm"] == arm}
    ds = sorted(pts)
    Z = np.array([zq(pts[d], Q) for d in ds])
    N = np.array([nks[d] for d in ds], float)
    return np.array(ds, float), Z, N


def published_nnls(t, C, sig, alpha=0.01, n_lambda=200):
    """Verbatim logic of nnls_veredicto in scripts/p31_paper_numbers.py (published NNLS)."""
    if not (C > 0).all():
        return "NO-PSD-EXACTO", float("nan"), 0
    tmed = float(np.median(t))
    lam = np.logspace(-3.5, 1.5, n_lambda) / tmed
    Mx = np.exp(-np.outer(t, lam))
    W = 1.0 / np.maximum(sig, 1e-12)
    pw, _ = nnls(Mx * W[:, None], C * W)
    r = (Mx @ pw - C) * W
    ch = float(r @ r); k = int((pw > 1e-12).sum())
    dof = max(1, len(C) - k)
    return ("NO-PSD" if float(1 - chi2d.cdf(ch, dof)) < alpha else "COMPATIBLE"), ch, dof


def p31_curves(raw_path, drift_path):
    b, d = load_bundle(raw_path), load_bundle(drift_path)
    out, check = [], {}
    for arm, bundle in (("echo", b), ("t1ref", b), ("t1ref_shuf", d)):
        ds, Z, N = arm_table(bundle, arm)
        step = np.diff(ds)
        arithmetic = bool(len(ds) == 13 and ds[0] == 0.0 and np.allclose(step, step[0], rtol=1e-9))
        pub = []
        for q in range(bundle["Q"]):
            A, c, S = cone.p31_observable(Z[:, q], N, arm)
            excl = []
            if not arithmetic:
                excl.append("grid not arithmetic with 13 delays")
            if A <= 0.5:
                excl.append(f"A = {A:.4f} <= 0.5")
            if (N == 0).any():
                excl.append("a delay with N = 0")
            out.append(dict(arm=arm, qubit=q, id=f"P31/{arm}/q{q:02d}", delays_us=ds.tolist(),
                            delta_us=float(step[0]), N=N.tolist(), A=A, c=c.tolist(), Sigma=S.tolist(),
                            excluded=excl))
            if arm in ("echo", "t1ref"):          # published NNLS, its own sigma (no noise of A)
                sg = np.sqrt(np.clip(1 - Z[:, q] ** 2, 1e-9, None) / N)
                Ssig = sg[1:] / (2 * abs(A) if arm == "t1ref" else abs(A))
                v, ch, dof = published_nnls(ds[1:], c[1:], Ssig)
                pub.append((v, ch / dof))
        if pub:
            vs = [v for v, _ in pub]
            check[arm] = dict(nnls_chi2_dof_median=round(float(np.median([x for _, x in pub])), 4),
                              verdicts={v: vs.count(v) for v in sorted(set(vs))},
                              per_qubit_chi2_dof=[round(float(x), 4) for _, x in pub])
    return out, check


def published_p31():
    pn = json.loads(PAPER_NUMBERS.read_text(encoding="utf-8"))
    br, blp = pn["brazos"], pn["blp"]
    return dict(
        nnls={a: dict(median=br[a]["nnls_chi2_dof_mediano"], verdicts=br[a]["veredictos_nnls"])
              for a in ("echo", "t1ref")},
        blp={a: dict(N_median=blp[a]["N_mediana"], N_range=blp[a]["N_rango"],
                     qubits_N_positive=blp[a]["qubits_con_N_positiva"],
                     qubits_N_3sigma=blp[a]["qubits_con_N_significativa_3sigma"])
             for a in ("echo", "t1ref")})


# ── K6 ─────────────────────────────────────────────────────────────────────
def zip_index(zf):
    """Map 'Folder/Sub/name.txt' (path below the archive's top folders) -> archive member."""
    idx = {}
    for n in zf.namelist():
        if n.endswith("/"):
            continue
        parts = n.split("/")
        for i in range(len(parts)):
            idx.setdefault("/".join(parts[i:]), n)
    return idx


def k6_files(zip_path):
    zf = zipfile.ZipFile(zip_path)
    idx = zip_index(zf)
    out = []
    for cls, spec in K6_CLASSES.items():
        irf = None
        if spec["irf"]:
            member = idx.get(spec["irf"])
            irf = cone.parse_counts(zf.read(member))[0] if member else None
        for f in spec["files"]:
            member = idx.get(f)
            rec = dict(cls=cls, id=f"K6/{f}", file=f, member=member, versions={})
            if member is None:
                rec["inadmissible"] = "file not found in the archive"
                out.append(rec); continue
            y, why = cone.parse_counts(zf.read(member))
            if y is None:
                rec["inadmissible"] = why
                out.append(rec); continue
            rec["n_bins"] = int(len(y))
            for frac in (0.5, 0.2):
                p, s, e = cone.tail_window(y, frac)
                S, info = cone.blocks(y, s, e)
                v = dict(frac=frac, peak_bin=p, start=s, end=e)
                if S is None:
                    v["inadmissible"] = ("no bin below the threshold" if s is None
                                         else "no block count M with >= 100 counts per block")
                else:
                    v.update(info, blocks=S.tolist(), counts_in_window=float(S.sum()))
                if irf is not None and s is not None:
                    v["irf_ratio"] = (float(irf[s] / irf.max()) if len(irf) == len(y) else "not comparable")
                rec["versions"][str(frac)] = v
            if "inadmissible" in rec["versions"]["0.5"]:
                rec["inadmissible"] = "0.5-start version: " + rec["versions"]["0.5"]["inadmissible"]
            out.append(rec)
    return out


# ── the statistic (stage 1 only) ───────────────────────────────────────────
def seed_for(key):
    return np.random.SeedSequence([MASTER_SEED] + list(hashlib.sha256(key.encode()).digest()[:8]))


def fit_task(task):
    warnings.simplefilter("ignore")
    key, K, idx, Sigma, scale, fixed0, offset, y, B = task
    F = cone.ConeFit(K, idx, np.asarray(Sigma), scale, fixed0=fixed0, offset=offset)
    f = F.fit(np.asarray(y))
    p_cons = F.p_cons(f["D"])
    p_boot, Ds = (F.bootstrap(f["centre"], f["D"], B, np.random.default_rng(seed_for(key)))
                  if B else (float("nan"), np.array([])))
    return key, dict(D=f["D"], chi2_sdp=f["chi2_sdp"], chi2_grid=f["chi2_grid"], gap=f["gap"],
                     sdp_status=f["sdp_status"], decided_by=f["decided_by"], m=F.m,
                     p_cons=p_cons, p_boot=p_boot,
                     sdp_point_min_eig=cone.point_min_eig(f["sdp_point"], offset),
                     boot_D_quantiles=(np.quantile(Ds, [0.5, 0.9, 0.99]).tolist() if len(Ds) else []))


def synth_task(args):
    warnings.simplefilter("ignore")
    r, Z = args
    t = 0.25 * np.arange(13)
    c = np.exp(-t) - 0.10 * np.exp(-2 * t) + 0.5 * np.exp(-3 * t)
    F = cone.ConeFit(12, np.arange(13), np.diag((r * c) ** 2), scale=float(np.abs(c).max()))
    return [F.p_cons(F.fit(c + r * c * z)["D"]) for z in Z]


def synth_fraction(pool, r, Z, chunks=20):
    parts = np.array_split(Z, chunks)
    ps = sum(pool.map(synth_task, [(r, p) for p in parts]), [])
    return float(np.mean(np.array(ps) < 0.01))


# ── decisions ──────────────────────────────────────────────────────────────
def verdict(p_a, p_b, level):
    a = p_a is not None and p_a < level
    b = p_b is not None and p_b < level
    return "REFUTED" if (a and b) else ("WEAK" if (a or b) else "ACCEPTED")


def stage0(raw=RAW, drift=DRIFT, zpath=ZIP, check_hashes=True):
    info = dict(seal_sha512=verify_seal())
    hashes = {p.name: sha256(p) for p in (raw, drift, zpath)}
    if check_hashes:
        for n, h in hashes.items():
            if EXPECTED_SHA256[n] != h:
                raise SystemExit(f"HASH MISMATCH {n}: {h}")
    info["data_sha256"] = hashes
    info["tests_run"] = run_tests()
    info["code_sha256"] = {p.name: sha256(p) for p in (HERE / "cone.py", HERE / "test_cone.py",
                                                       pathlib.Path(__file__))}
    curves, check = p31_curves(raw, drift)
    info["p31_loader_check"] = dict(reproduced=check, published=published_p31()["nnls"])
    files = k6_files(zpath)
    info["p31_admission"] = {a: dict(n=sum(c["arm"] == a for c in curves),
                                     excluded={c["id"]: c["excluded"] for c in curves
                                               if c["arm"] == a and c["excluded"]})
                             for a in ("echo", "t1ref", "t1ref_shuf")}
    adm = {}
    for cls in K6_CLASSES:
        rs = [f for f in files if f["cls"] == cls]
        adm[cls] = dict(
            listed=len(rs), admitted=sum("inadmissible" not in f for f in rs),
            inadmissible={f["file"]: f["inadmissible"] for f in rs if "inadmissible" in f},
            robustness_inadmissible=[f["file"] for f in rs if "inadmissible" not in f
                                     and "inadmissible" in f["versions"]["0.2"]],
            M_used={f["file"]: (f["versions"]["0.5"].get("M"), f["versions"]["0.2"].get("M"))
                    for f in rs if "inadmissible" not in f},
            n_bins=sorted({f.get("n_bins") for f in rs if f.get("n_bins")}),
            irf_flags=sum(isinstance(v.get("irf_ratio"), float) and v["irf_ratio"] > 1e-3
                          for f in rs for v in f["versions"].values()))
    info["k6_admission"] = adm
    return info, curves, files


def stage1(info, curves, files, B, pool, synth=True):
    tasks = []
    for c in curves:
        if c["excluded"]:
            continue
        for ver, off in (("primary", False), ("offset", True)):
            tasks.append((f"{c['id']}/{ver}", 12, list(range(1, 13)), c["Sigma"], 1.0, 1.0, off,
                          c["c"][1:], B))
    for f in files:
        if "inadmissible" in f:
            continue
        for fr, v in f["versions"].items():
            if "inadmissible" in v:
                continue
            S = np.asarray(v["blocks"])
            tasks.append((f"{f['id']}/start{fr}", len(S) - 1, list(range(len(S))), np.diag(S).tolist(),
                          float(S.max()), None, False, S.tolist(), B))
    t0 = time.time()
    res = dict(pool.imap_unordered(fit_task, tasks, chunksize=1))
    info["stage1_seconds_fits"] = round(time.time() - t0, 1)

    # P31 decisions
    lvl = ALPHA / 20
    p31 = {}
    for arm in ("echo", "t1ref", "t1ref_shuf"):
        rows = []
        for c in curves:
            if c["arm"] != arm:
                continue
            row = dict(id=c["id"], qubit=c["qubit"], A=c["A"], excluded=c["excluded"],
                       c=c["c"], sigma=np.sqrt(np.diag(c["Sigma"])).tolist(), delays_us=c["delays_us"],
                       raw=cone.cone_report(c["c"]))
            if not c["excluded"]:
                pr, of = res[c["id"] + "/primary"], res[c["id"] + "/offset"]
                row.update(primary=pr, offset=of, verdict=verdict(pr["p_cons"], of["p_cons"], lvl),
                           flagged=bool(abs(pr["gap"]) > 1 or abs(of["gap"]) > 1))
            else:
                row["verdict"] = "EXCLUDED"
            rows.append(row)
        cnt = {v: sum(r["verdict"] == v for r in rows) for v in ("REFUTED", "WEAK", "ACCEPTED", "EXCLUDED")}
        p31[arm] = dict(level_per_curve=lvl, counts=cnt, flagged=sum(r.get("flagged", False) for r in rows),
                        D_quantiles_primary=np.quantile([r["primary"]["D"] for r in rows if "primary" in r],
                                                        [0.1, 0.5, 0.9]).tolist(),
                        curves=rows)
    ctrl_fail = p31["t1ref"]["counts"]["REFUTED"] >= 2 or p31["t1ref_shuf"]["counts"]["REFUTED"] >= 2
    echo_ref = p31["echo"]["counts"]["REFUTED"]
    p31["echo_arm_verdict"] = ("UNINTERPRETABLE (control fired)" if ctrl_fail else
                               ("REFUTES H0 on this device" if echo_ref >= 1 else "DOES NOT REFUTE H0"))
    p31["published_beside"] = published_p31()

    # K6 decisions
    k6 = {}
    for cls, spec in K6_CLASSES.items():
        lvl = ALPHA / spec["size"]
        rows = []
        for f in files:
            if f["cls"] != cls:
                continue
            row = dict(file=f["file"])
            if "inadmissible" in f:
                row.update(verdict="INADMISSIBLE", reason=f["inadmissible"])
                rows.append(row); continue
            vs = {}
            for fr, v in f["versions"].items():
                vv = {k: v[k] for k in ("frac", "peak_bin", "start", "end") if k in v}
                for k in ("M", "width", "dropped", "counts_in_window", "irf_ratio", "inadmissible"):
                    if k in v:
                        vv[k] = v[k]
                if "inadmissible" not in v:
                    vv.update(res[f"{f['id']}/start{fr}"], raw=cone.cone_report(v["blocks"]),
                              blocks=v["blocks"])
                vs[fr] = vv
            pa = vs["0.5"].get("p_cons")
            pb = vs["0.2"].get("p_cons")
            row.update(versions=vs, verdict=verdict(pa, pb, lvl),
                       flagged=bool(any(abs(v.get("gap", 0)) > 1 for v in vs.values()) or
                                    any(isinstance(v.get("irf_ratio"), float) and v["irf_ratio"] > 1e-3
                                        for v in vs.values())))
            rows.append(row)
        cnt = {v: sum(r["verdict"] == v for r in rows) for v in ("REFUTED", "WEAK", "ACCEPTED", "INADMISSIBLE")}
        D5 = [r["versions"]["0.5"]["D"] for r in rows if "versions" in r and "D" in r["versions"]["0.5"]]
        k6[cls] = dict(level_per_file=lvl, counts=cnt, flagged=sum(r.get("flagged", False) for r in rows),
                       D_quantiles_start05=(np.quantile(D5, [0.1, 0.5, 0.9]).tolist() if D5 else []),
                       files=rows)
    inst = k6["class1_single_dyes"]["counts"]["REFUTED"] >= 2
    for cls in ("class2_dye_mixtures", "class3_NADH", "class3_tissue"):
        k6[cls]["status"] = "UNINTERPRETABLE (single-dye control fired)" if inst else "interpretable"
    for cls in ("class3_NADH", "class3_tissue"):
        k6[cls]["label"] = "UNMATCHED"
    c2 = {r["file"]: r["verdict"] for r in k6["class2_dye_mixtures"]["files"]}
    ends = [f"Figure 7/TCSPC/C6({p}%)-C307({100 - p}%).txt" for p in (100, 0)]
    ends_ok = all(c2.get(e) == "ACCEPTED" for e in ends)
    k6["class2_mixture_refuted_with_accepted_endpoints"] = [
        f for f, v in c2.items() if v == "REFUTED" and f not in ends and ends_ok]

    # synthetic demonstration
    synth_res = None
    if synth:
        Z = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, 7])).standard_normal((1000, 13))
        table = {r: synth_fraction(pool, r, Z) for r in (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)}
        lo, hi = -8.0, -2.0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            if synth_fraction(pool, 10 ** mid, Z) >= 0.5:
                lo = mid
            else:
                hi = mid
        synth_res = dict(fraction_refuted_at=table, r50=10 ** (0.5 * (lo + hi)),
                         r50_bracket=[10 ** lo, 10 ** hi])

    # predictions and falsifiers
    acc = lambda d: d["counts"]["ACCEPTED"]  # noqa: E731
    pred = {
        "P31_echo (refuted in >= 11 of 20)": p31["echo"]["counts"]["REFUTED"] >= 11,
        "P31_t1ref (accepted in >= 19 of 20)": acc(p31["t1ref"]) >= 19,
        "P31_t1ref_shuf (accepted in >= 19 of 20)": acc(p31["t1ref_shuf"]) >= 19,
        "K6_class1 (accepted in >= 24 of 25)": acc(k6["class1_single_dyes"]) >= 24,
        "K6_class2 (accepted in 5 of 5)": acc(k6["class2_dye_mixtures"]) == 5,
        "K6_class3 (no file refuted)": (k6["class3_NADH"]["counts"]["REFUTED"] == 0 and
                                        k6["class3_tissue"]["counts"]["REFUTED"] == 0),
    }
    fals = {
        "1 echo accepted in 20/20 with valid controls": (acc(p31["echo"]) == 20 and not ctrl_fail),
        "2 >= 2 refuted in a T1 control": ctrl_fail,
        "3 >= 2 of 25 single dyes refuted": inst,
        "4 class-2 mixture refuted with accepted endpoints": bool(k6["class2_mixture_refuted_with_accepted_endpoints"]),
        "5 synthetic curve not separable at sigma/c >= 1e-6": (synth_res is not None and
                                                              synth_res["fraction_refuted_at"][1e-6] < 0.5),
    }
    return dict(p31=p31, k6=k6, synthetic=synth_res, predictions=pred, falsifiers_fired=fals)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ── self-test on synthetic stand-ins ───────────────────────────────────────
def make_selftest_inputs(d):
    rng = np.random.default_rng(3)
    Q = 20

    def bundle(arms, step, shots):
        rc = []
        for arm in arms:
            for k in range(13):
                t = k * step[arm]
                if arm == "echo":
                    p0 = 0.5 * (1 + 0.95 * (0.7 * math.exp(-t / 80) + 0.3 * math.exp(-t / 20)))
                else:
                    p0 = 0.5 * (1 - 0.95 * (0.8 * math.exp(-t / 150) + 0.2 * math.exp(-t / 40)) + 0.05 * (1 - math.exp(-t / 150)))
                bits = rng.random((shots, Q)) < p0           # True -> '0'
                strs = ["".join("0" if b else "1" for b in row)[::-1] for row in bits]
                cnt = {}
                for s in strs:
                    cnt[s] = cnt.get(s, 0) + 1
                rc.append(dict(arm=arm, delay_us=t, counts=cnt, total=shots))
        return dict(Q=Q, raw_counts=rc)
    raw = bundle(("echo", "t1ref"), dict(echo=14.968, t1ref=26.288), 3000)
    drift = bundle(("t1ref_shuf",), dict(t1ref_shuf=26.288), 3000)
    for name, obj in (("RAW.json.gz", raw), ("DRIFT.json.gz", drift)):
        with gzip.open(d / name, "wt", encoding="utf-8") as fh:
            json.dump(obj, fh)
    zp = d / "Data.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        def decay(tau2, frac2=0.0, n=1024, total=1e6, bad=False):
            t = np.arange(n) * 0.012
            irf = np.exp(-0.5 * ((t - 1.0) / 0.05) ** 2)
            f = (1 - frac2) * np.exp(-t / 2.6) + frac2 * np.exp(-t / tau2)
            m = np.convolve(irf, f)[:n]
            if bad:
                m = m * (1 + 0.05 * np.sin(np.arange(n) / 9.0))
            m = m / m.sum() * total + 5
            return rng.poisson(m)
        for cls, spec in K6_CLASSES.items():
            for i, f in enumerate(spec["files"]):
                y = decay(4.7, 0.3 * (i % 3), bad=(cls == "class3_tissue" and i % 10 == 0))
                zf.writestr("Data/" + f, "Header line\n" + "\n".join(str(int(v)) for v in y))
            if spec["irf"]:
                t = np.arange(1024) * 0.012
                irf = np.round(1e5 * np.exp(-0.5 * ((t - 1.0) / 0.05) ** 2)) + 3
                zf.writestr("Data/" + spec["irf"], "\n".join(str(int(v)) for v in irf))
    return d / "RAW.json.gz", d / "DRIFT.json.gz", zp


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--stage0", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--selftest", metavar="SCRATCH_DIR")
    a = ap.parse_args()
    nproc = max(1, min(22, (os.cpu_count() or 2) - 2))
    if a.selftest:
        d = pathlib.Path(a.selftest); d.mkdir(parents=True, exist_ok=True)
        raw, drift, zp = make_selftest_inputs(d)
        info, curves, files = stage0(raw, drift, zp, check_hashes=False)
        with mp.Pool(nproc) as pool:
            r = stage1(info, curves, files, B=10, pool=pool, synth=True)
        out = jsonable(dict(stage0=info, results=r))
        (d / "SELFTEST.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps(dict(p31={k: v["counts"] for k, v in out["results"]["p31"].items() if isinstance(v, dict) and "counts" in v},
                              echo=out["results"]["p31"]["echo_arm_verdict"],
                              k6={k: v["counts"] for k, v in out["results"]["k6"].items() if isinstance(v, dict) and "counts" in v},
                              synthetic=out["results"]["synthetic"], predictions=out["results"]["predictions"],
                              falsifiers=out["results"]["falsifiers_fired"], seconds=info["stage1_seconds_fits"]), indent=1))
        return
    info, curves, files = stage0()
    if a.stage0:
        print(json.dumps(jsonable(info), indent=1))
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    info.update(stamp=stamp, B=B_BOOT, alpha=ALPHA, master_seed=MASTER_SEED, processes=nproc,
                implementation_choices=IMPLEMENTATION_CHOICES, prereg="PREREG-CLOSURE-CHI2MIN-001",
                versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                              cvxpy=__import__("cvxpy").__version__, scipy=__import__("scipy").__version__))
    with mp.Pool(nproc) as pool:
        r = stage1(info, curves, files, B=B_BOOT, pool=pool, synth=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"RESULTS_{stamp}.json"
    path.write_text(json.dumps(jsonable(dict(stage0=info, results=r)), indent=1), encoding="utf-8")
    print("written", path, sha256(path))


if __name__ == "__main__":
    mp.freeze_support()
    main()

"""Numbers of the closing version's worked examples, from the single sealed pass.

Reads the latest output/closure_chi2min/RESULTS_*.json (or its versioned copy RESULTS_*.json.gz,
since the repository ignores plain JSON under output/), checks it, and writes
output/closure_chi2min/PAPER_NUMBERS_<stamp>.json with every figure the paper quotes.

--check also re-derives the inputs from the raw data (P31 observable, K6 blocks) and refits D
(no bootstrap) for every curve and version. It is a reproducibility check of the same
deterministic computation, not a second analysis. Exit 1 on any mismatch.

Run:  .venvs\\physenv\\Scripts\\python.exe -I -B scripts\\closure\\closure_numbers.py --check
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pathlib
import sys
import warnings

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import cone  # noqa: E402
import run_closure_chi2min as R  # noqa: E402


def load(path=None):
    """(name, bytes) of the results JSON; a .json.gz is read decompressed, so the name and the
    sha256 are those of the JSON itself whichever copy is read."""
    if path is None:
        files = sorted(R.OUT.glob("RESULTS_*.json")) or sorted(R.OUT.glob("RESULTS_*.json.gz"))
        if not files:
            raise SystemExit("no RESULTS file")
        path = files[-1]
    path = pathlib.Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as fh:
            return path.name[:-3], fh.read()
    return path.name, path.read_bytes()


def summarise(res, s0):
    r = res
    out = dict(source=s0["stamp"], prereg=s0["prereg"], seal_sha512=s0["seal_sha512"],
               B=s0["B"], alpha=s0["alpha"], versions=s0["versions"])
    p31 = {}
    for arm in ("echo", "t1ref", "t1ref_shuf"):
        a = r["p31"][arm]
        rows = [c for c in a["curves"] if "primary" in c]
        p31[arm] = dict(
            counts=a["counts"], flagged=a["flagged"], level_per_curve=a["level_per_curve"],
            D_primary_median=float(np.median([c["primary"]["D"] for c in rows])),
            D_offset_median=float(np.median([c["offset"]["D"] for c in rows])),
            p_cons_primary_median=float(np.median([c["primary"]["p_cons"] for c in rows])),
            refuted_qubits=[c["qubit"] for c in rows if c["verdict"] == "REFUTED"],
            weak_qubits=[c["qubit"] for c in rows if c["verdict"] == "WEAK"],
            p_boot_below_level=sum(c["primary"]["p_boot"] < a["level_per_curve"] for c in rows),
            raw_logconvex_ok=sum(c["raw"]["logconvex_violations"] == 0 for c in rows),
            raw_pairwise_ok=sum(c["raw"]["pairwise_violations"] == 0 for c in rows),
            max_abs_gap=max(max(abs(c["primary"]["gap"]), abs(c["offset"]["gap"])) for c in rows))
    p31["echo_arm_verdict"] = r["p31"]["echo_arm_verdict"]
    p31["published_beside"] = r["p31"]["published_beside"]
    k6 = {}
    for cls in R.K6_CLASSES:
        a = r["k6"][cls]
        rows = [f for f in a["files"] if "versions" in f]
        D5 = [f["versions"]["0.5"]["D"] for f in rows if "D" in f["versions"]["0.5"]]
        k6[cls] = dict(
            counts=a["counts"], flagged=a["flagged"], level_per_file=a["level_per_file"],
            status=a.get("status"), label=a.get("label"),
            D_start05_median=float(np.median(D5)) if D5 else None,
            refuted=[f["file"] for f in rows if f["verdict"] == "REFUTED"],
            weak=[f["file"] for f in rows if f["verdict"] == "WEAK"],
            M_start05=sorted({f["versions"]["0.5"].get("M") for f in rows if f["versions"]["0.5"].get("M")}),
            max_abs_gap=max((abs(v["gap"]) for f in rows for v in f["versions"].values() if "gap" in v),
                            default=None))
    k6["class2_mixture_refuted_with_accepted_endpoints"] = r["k6"]["class2_mixture_refuted_with_accepted_endpoints"]
    st = {}
    for arm in ("echo", "t1ref", "t1ref_shuf"):
        for c in r["p31"][arm]["curves"]:
            for v in ("primary", "offset"):
                if v in c:
                    st[c[v]["sdp_status"]] = st.get(c[v]["sdp_status"], 0) + 1
    for cls in R.K6_CLASSES:
        for f in r["k6"][cls]["files"]:
            for v in f.get("versions", {}).values():
                if "sdp_status" in v:
                    st[v["sdp_status"]] = st.get(v["sdp_status"], 0) + 1
    out.update(p31=p31, k6=k6, synthetic=r["synthetic"], predictions=r["predictions"],
               falsifiers_fired=r["falsifiers_fired"], sdp_statuses=st)
    return out


def check(res, s0):
    bad = []
    if R.verify_seal() != s0["seal_sha512"]:
        bad.append("seal")
    for p in (R.RAW, R.DRIFT, R.ZIP):
        if R.sha256(p) != s0["data_sha256"][p.name]:
            bad.append(f"hash {p.name}")
    for name, h in s0["code_sha256"].items():
        if R.sha256(HERE / name) != h:
            bad.append(f"code changed since the run: {name}")
    warnings.simplefilter("ignore")
    curves, _ = R.p31_curves(R.RAW, R.DRIFT)
    byid = {c["id"]: c for c in curves}
    n = 0
    for arm in ("echo", "t1ref", "t1ref_shuf"):
        for row in res["p31"][arm]["curves"]:
            c = byid[row["id"]]
            if not np.allclose(c["c"], row["c"], rtol=0, atol=1e-12):
                bad.append(f"observable {row['id']}")
            if "primary" not in row:
                continue
            for ver, off in (("primary", False), ("offset", True)):
                F = cone.ConeFit(12, range(1, 13), np.asarray(c["Sigma"]), 1.0, fixed0=1.0, offset=off)
                D = F.fit(np.asarray(c["c"][1:]))["D"]
                n += 1
                if abs(D - row[ver]["D"]) > 1e-6 * max(1.0, D):
                    bad.append(f"D {row['id']}/{ver}: {D} vs {row[ver]['D']}")
    files = {f["file"]: f for f in R.k6_files(R.ZIP)}
    for cls in R.K6_CLASSES:
        for row in res["k6"][cls]["files"]:
            for fr, v in row.get("versions", {}).items():
                if "D" not in v:
                    continue
                S = np.asarray(files[row["file"]]["versions"][fr]["blocks"])
                if not np.array_equal(S, np.asarray(v["blocks"])):
                    bad.append(f"blocks {row['file']}/{fr}")
                F = cone.ConeFit(len(S) - 1, range(len(S)), np.diag(S), float(S.max()))
                D = F.fit(S)["D"]
                n += 1
                if abs(D - v["D"]) > 1e-6 * max(1.0, D):
                    bad.append(f"D {row['file']}/{fr}: {D} vs {v['D']}")
    return bad, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--results", help="a RESULTS_*.json or .json.gz (default: the latest)")
    a = ap.parse_args()
    name, raw = load(a.results)
    d = json.loads(raw.decode("utf-8"))
    s0, res = d["stage0"], d["results"]
    nums = summarise(res, s0)
    nums["results_file"] = name
    nums["results_sha256"] = hashlib.sha256(raw).hexdigest()
    if a.check:
        bad, n = check(res, s0)
        nums["check"] = dict(refits=n, mismatches=bad)
        if bad:
            print("CHECK FAILED:", *bad[:20], sep="\n  ")
            sys.exit(1)
        print(f"check passed: {n} refits match, seal, hashes and code unchanged")
    outp = R.OUT / f"PAPER_NUMBERS_{s0['stamp']}.json"
    outp.write_text(json.dumps(R.jsonable(nums), indent=1), encoding="utf-8")
    print("written", outp)


if __name__ == "__main__":
    main()

"""Figures of the closing paper, drawn from the sealed pass (RESULTS_*.json.gz) and the drift calculation.

The script recomputes the summary from the results and refuses to write if it differs from PAPER_NUMBERS_*.json.
F1  echo and T1 curves of one refuted and one accepted qubit, with the nearest completely monotone curve
F2  D per qubit in the three arms, with the per-curve threshold
F3  how much circuit-to-circuit rate variation is enough to refute (post hoc)
F4  p_cons per file for the public luminescence data, by class
Run: .venvs\\physenv\\Scripts\\python.exe -I -B scripts\\closure\\closure_figures.py
"""
import json, pathlib, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cone, closure_numbers as N, run_closure_chi2min as R

ROOT = HERE.parents[1]
FIG = ROOT / "docs" / "publication_closure" / "figures"
BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#dddddd"
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.2,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "ps.fonttype": 42, "legend.frameon": False, "mathtext.fontset": "cm"})
W = 3.375

name, blob = N.load()
d = json.loads(blob.decode("utf-8")); res, s0 = d["results"], d["stage0"]
nums = json.loads(json.dumps(N.summarise(res, s0)))
stored = json.loads((R.OUT / f"PAPER_NUMBERS_{s0['stamp']}.json").read_text(encoding="utf-8"))
diff = [k for k, v in nums.items() if stored.get(k) != v]
if diff:
    raise SystemExit(f"recomputed summary differs from PAPER_NUMBERS in {diff}: nothing written")
drift = json.loads((R.OUT / "PAPER_NUMBERS_drift_limit.json").read_text(encoding="utf-8"))
LEVEL = chi2.isf(nums["p31"]["echo"]["level_per_curve"], 12)
FIG.mkdir(parents=True, exist_ok=True)
save = lambda f, n: (f.savefig(FIG / f"{n}.pdf"), f.savefig(FIG / f"{n}.png", dpi=200), plt.close(f))

# F1 -------------------------------------------------------------------------------------------------
curves = {(c["arm"], c["qubit"]): c for c in R.p31_curves(R.RAW, R.DRIFT)[0]}
rec = {(a, c["qubit"]): c for a in ("echo", "t1ref") for c in res["p31"][a]["curves"]}
fig, axs = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True, gridspec_kw=dict(hspace=0.16))
for ax, q in zip(axs, (12, 11)):
    for arm, col, mk, lab in (("t1ref", AQUA, "s", r"$T_1$ arm"), ("echo", BLUE, "o", "echo arm")):
        c = curves[arm, q]; S = np.asarray(c["Sigma"]); y = np.asarray(c["c"]); t = np.asarray(c["delays_us"])
        f = cone.ConeFit(12, range(1, 13), S, 1.0, fixed0=1.0, offset=False).fit(y[1:])
        want = rec[arm, q]["primary"]["D"]
        assert abs(f["D"] - want) < 1e-6 * max(1, want), (arm, q, f["D"], want)
        ax.plot(t, np.r_[1.0, np.asarray(f["centre"]).ravel()[-12:]], color=col, lw=1.2, label=lab + ", nearest mixture")
        ax.errorbar(t, y, np.r_[0, np.sqrt(np.diag(S))], fmt=mk, ms=3.6, color=col, mec="white", mew=0.4, elinewidth=0.8, label=lab)
    r = rec["echo", q]
    ax.text(0.98, 0.93, f"qubit {q}: echo {r['verdict'].lower()}\n$D={r['primary']['D']:.0f}$" + f" ($T_1$: {rec['t1ref', q]['primary']['D']:.0f})",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
    ax.set_ylabel(r"$c(t)=C(t)/C(0)$"); ax.set_ylim(0, 1.05); ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
axs[1].set_xlabel(r"delay ($\mu$s)")
axs[1].legend(loc="lower left", ncol=2, handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(-0.02, -0.02))
save(fig, "fig1_curves")

# F2 -------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W, 2.35))
for arm, col, mk, lab in (("echo", BLUE, "o", "echo"), ("t1ref", AQUA, "s", r"$T_1$"), ("t1ref_shuf", ORANGE, "^", r"$T_1$, shuffled order")):
    rows = res["p31"][arm]["curves"]
    ax.plot([c["qubit"] for c in rows], [c["primary"]["D"] for c in rows], mk, ms=4.6, color=col, mec="white", mew=0.5, ls="none", label=lab)
ax.axhline(LEVEL, color=MUTED, lw=0.8, ls=(0, (4, 2)))
ax.text(19.4, LEVEL * 1.1, f"level: $D={LEVEL:.1f}$", ha="right", va="bottom", fontsize=6.5, color=MUTED)
ax.set_yscale("log"); ax.set_ylim(1, 1500); ax.set_xlim(-0.7, 19.7); ax.set_xticks(range(0, 20, 2))
ax.set_xlabel("qubit"); ax.set_ylabel(r"$D=\chi^2_{\min}$"); ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=3, handletextpad=0.2, columnspacing=1.2)
save(fig, "fig2_perqubit")

# F3 -------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W, 2.35))
for arm, col, mk, lab in (("echo", BLUE, "o", "echo"), ("t1ref", AQUA, "s", r"$T_1$")):
    a = drift["arms"][arm]; x = 100 * np.array(a["spread"])
    ax.plot(x, a["median_D"], "-", marker=mk, ms=3.8, color=col, mec="white", mew=0.4, label=f"{lab}, simulated")
    ax.axhline(a["observed_median_D"], color=col, lw=0.9, ls=(0, (1, 1.5)))
    ax.text(10.1, a["observed_median_D"] * 0.93, f"{lab} observed: {a['observed_median_D']:.0f}" if arm == "echo" else f"{lab} observed: {a['observed_median_D']:.1f}",
            ha="right", va="top", fontsize=6.5, color=INK)
ax.set_yscale("log"); ax.set_ylim(4, 1600); ax.set_xlim(-0.2, 10.2)
ax.set_xlabel("rate variation between circuits (%)"); ax.set_ylabel(r"median $D$"); ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02))
save(fig, "fig3_drift")

# F4 -------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(W, 2.5)); rng = np.random.default_rng(3)
labs = ["single dyes\n(control)", "mixture\nseries", "NADH\n(unmatched)", "tissue\n(unmatched)"]
for i, cls in enumerate(R.K6_CLASSES):
    a = res["k6"][cls]; p = {"refuted": [], "not refuted": [], "one start only": []}
    for f in a["files"]:
        v = [w["p_cons"] for w in f.get("versions", {}).values() if "p_cons" in w]
        if v:                                   # a file with a single admissible start cannot be refuted under the plan
            p["refuted" if f["verdict"] == "REFUTED" else "not refuted" if len(v) == 2 else "one start only"].append(max(v))
    for k, col, mk, face in (("not refuted", BLUE, "o", BLUE), ("refuted", ORANGE, "D", ORANGE), ("one start only", BLUE, "o", "white")):
        y = np.maximum(p[k], 1e-13)
        ax.plot(i + rng.uniform(-.2, .2, len(y)), y, mk, ms=3.8, color=col, mfc=face, mec="white" if face != "white" else col,
                mew=0.4 if face != "white" else 0.9, ls="none", label=k if i == 3 else None)
    ax.plot([i - .33, i + .33], [a["level_per_file"]] * 2, color=MUTED, lw=0.9, ls=(0, (4, 2)), label="level of the class" if i == 3 else None)
ax.set_yscale("log"); ax.set_xticks(range(4), labs); ax.set_ylabel(r"larger $p_{\rm cons}$ of the two starts")
ax.tick_params(axis="x", length=0, labelsize=6.5); ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
ax.legend(loc="lower left", handletextpad=0.3)
save(fig, "fig4_tcspc")
print("written to", FIG)

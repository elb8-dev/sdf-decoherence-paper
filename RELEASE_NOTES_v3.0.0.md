# v3.0.0: the closing version

This is the last version. It supersedes v1.0.0 to v2.2.0, which should no longer be cited.

**Retraction.** The 38 "LIGO ringdown" fits of all earlier versions (β = 0.931, quoted at 13.8σ, 20.9σ or 12.5σ) are the output of a numerical simulation in which β ≈ 0.95 was an input. They were presented as observations. The trapped-ion and Quantinuum values quoted beside them were simulated too, and version 1.0.0 counted them in a combined significance of 15.0σ. The result and everything built on it are withdrawn. `scripts/audit_2026-12-21/ligo_simulation.py` reproduces 266 of the 266 published values.

**What remains**

- A fitted β ≤ 1 certifies that a classical mixture can reproduce the curve, and nothing more.
- The mixture can be tested without fitting β, by the distance from the data to the cone of completely monotone sequences. The test is known; its use on qubit decay data is, to the author's knowledge, new.
- Two examples under a sealed plan. On one IBM processor, 14 of 20 echo curves are not one stationary mixture of real-rate exponentials at shot-noise precision, against 1 of 20 in T₁. A variation of the dephasing rate of about 10 % between circuits would be enough to produce this, so it does not establish memory in the environment. On public luminescence data all 25 single-dye decays and all five files of a two-dye mixture series are accepted, and the prediction for autofluorescence failed.

**Also withdrawn:** Sec. IX of the paper lists every other withdrawn claim with its reason. The register has 52 entries: 28 resolved, 20 open, 1 closed, 3 invalidated.

**Removed from the tree:** the PDFs of the earlier versions, their analysis scripts, and two summary tables. They stay in the history of the repository, at their tags.

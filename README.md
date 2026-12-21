# What a Fitted Stretched Exponent Certifies

### A Fit-Free Test of the Classical-Mixture Reading of Decay Curves, and the Closing Record of the SDF Programme

**Version 3.0.0, December 2026. This is the last version. It supersedes versions 1.0.0 to 2.2.0.**

[![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18186309.svg)](https://doi.org/10.5281/zenodo.18186309)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

> **Retraction.** Versions 1.0.0 to 2.2.0 reported stretched-exponential fits to 38 LIGO/Virgo black-hole ringdowns, with
> β = 0.931. Those values are not measurements. They are the output of a numerical simulation in which β ≈ 0.95 was an
> input, and no detector strain was analysed. The trapped-ion (β = 0.940) and Quantinuum (β = 0.970) values quoted beside them
> came from noise-model simulations too. The result and everything built on it are withdrawn. Do not use or cite them.
> The proof is in [`retracted/`](retracted/).

The paper is [`SDF_closing_version_v3.0.0.pdf`](SDF_closing_version_v3.0.0.pdf), by Eloy René Becerra Daly (Independent Researcher, Spain).

## What the paper says

- **What a fitted exponent certifies.** The curve exp(−(t/τ)^β) with β ≤ 1 is a positive mixture of exponentials (Pollard, Bernstein). A fitted β < 1 therefore says that a classical mixture can reproduce the curve. It is never evidence of quantum behaviour.
- **A test that needs no fit.** The distance χ²_min from the data to the cone of completely monotone sequences tests the mixture directly. The test is known from moment problems and lattice field theory. Its use on qubit decay data is, to the author's knowledge, new.
- **Two worked examples, under an analysis plan sealed beforehand.** On one IBM processor, 14 of 20 Hahn-echo curves are refuted as *one stationary mixture of real-rate exponentials at shot-noise precision*, against 1 of 20 in the T₁ arm. This does not establish memory in the environment: a variation of the dephasing rate of about 10 % between circuits would be enough to produce it. On public luminescence decays, all 25 single-dye decays and all five files of a two-dye mixture series are accepted. The prediction that autofluorescence would also pass failed.
- **The closing record.** One table lists every withdrawn claim with its reason. The register holds 52 entries, 20 of them open.

## Contents

| Path | What it is |
|---|---|
| `SDF_closing_version_v3.0.0.pdf` | The paper. Its source is in `docs/publication_closure/` |
| `sdf-lab/probes/` | The sealed analysis plan and its SHA-512 seal |
| `scripts/closure/` | The test (`cone.py`), its 20 synthetic tests, the sealed run, the checker, the checks of the noise-free statements (`model_checks.py`) and the figures |
| `scripts/audit_2026-12-21/` | `ligo_simulation.py` (the proof of the retraction) and `p31_independent_check.py` (a second implementation, and the rate-variation calculation) |
| `output/phase31_gram_on_hardware/` | Raw bit strings from `ibm_marrakesh`, 25 August 2026, and the results file of version 2.1.0 |
| `output/closure_chi2min/` | Results of the sealed run, and the numbers the paper quotes |
| `data/ibm_quantum_fits.csv` | The 42-configuration table from `ibm_fez`, December 2025. Hardware data; the paper's Sec. VIII says what they can and cannot support |
| `register/REGISTER.md` | The full register, in Spanish |
| `retracted/` | The simulated ringdown table, kept as evidence only |

## Running it

Python 3.13 with the versions in `requirements.txt`. Run from the root of this repository.

```bash
pip install -r requirements.txt
python scripts/closure/test_cone.py
python scripts/closure/model_checks.py
python scripts/audit_2026-12-21/ligo_simulation.py retracted/ligo_catalog_full.csv retracted/ligo_ringdown_38events.csv
python scripts/audit_2026-12-21/p31_independent_check.py
python scripts/closure/closure_numbers.py --check
```

The last command and `closure_figures.py` also need the public luminescence data, which are not copied here: download `Data.zip` (1,238,265 bytes) from [10.5281/zenodo.492872](https://doi.org/10.5281/zenodo.492872) into `output/closure_chi2min/k6_download/`.

## Citing

Cite the concept DOI, [10.5281/zenodo.18186309](https://doi.org/10.5281/zenodo.18186309), which always resolves to the latest version. Do not cite versions 1.0.0 to 2.2.0, except to refer to what this version corrects. They stay available in their Zenodo records and in the history of this repository.

## Licence

Text, figures, data and code: CC BY 4.0.

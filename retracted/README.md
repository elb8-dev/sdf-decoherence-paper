# Retracted: do not use these values

`ligo_ringdown_38events.csv` was published with versions 1.0.0 to 2.2.0 as fits to LIGO/Virgo ringdowns. **It is the output of a simulation.** No detector strain was analysed.

- **Simulated:** `beta`, `beta_err`, `tau`, `tau_err`, `r_squared`, `chi2_dof`, `delta_aic`, `snr`.
- **From the public GWTC catalogues:** the event names, masses, spins, distances and catalogue labels, here and in `ligo_catalog_full.csv`.

The files are kept unchanged so that anyone can check this:

```bash
python scripts/audit_2026-12-21/ligo_simulation.py retracted/ligo_catalog_full.csv retracted/ligo_ringdown_38events.csv
```

It prints `266 of 266 published values are identical to the simulation's output`.

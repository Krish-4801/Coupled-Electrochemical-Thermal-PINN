# Ayush TFHM data generation

This workspace contains a custom 1D PyBaMM implementation using Ayush et al.'s LG M50 parameter tables (`tfhm_parameters.py`, `tfhm_model.py`). The TEC repository is cloned at `.tec-reduced-model/`; its raw CSVs remain separate from generated model labels.

## Commands

```bash
python generate_tfhm_dataset.py --resolution 1 --dt 30
python audit_tfhm_dataset.py
python validate_tec.py --dataset dataset
```

The run order is Ayush's 0.5C, 1C, and 2C at 25C, then 1C at 0C and 10C. The checked-in TEC CSV inventory also contains 0.1C and 0.5C at all three temperatures, 1C at all three temperatures, and 2C at all three temperatures. The generator adds only the seven combinations beyond the five core cases. Every scenario has four cell replicates in the supplied data. Use `python validate_tec.py` only after the corresponding simulation NPZ exists. Per-cell metrics are retained in `tec_validation_metrics.json`; no parameters are fit to them.

Each successful model case writes a compressed `simulation.npz` and `metadata.json`. Fields are on the composite through-thickness mesh. Time series include model voltage, cell temperature, applied current, heat generation, and nominal-capacity coulomb-count SOC. Metadata includes full parameter values, units encoded in names, scenario, mesh, solver settings, and implementation caveats.

## Equation and implementation audit

- Table 2's 296 K Arrhenius reference is preserved, although the paper text describes values at 25C (298.15 K). No silent conversion was made.
- The initial state uses `phi_e=-U_n` so that the paper's `phi_s,n=0`, `phi_s,p=U_p-U_n` gauge produces zero initial Butler-Volmer overpotential. This is a gauge shift, not a parameter fit.
- The paper's solid concentration interface flux conditions are represented in the current prototype by region-average source terms. This conserves an integrated source contribution but does not reproduce a pointwise internal boundary flux. Treat these internal concentration fields as provisional pending a discretization that applies the interface conditions directly.
- The printed electrolyte diffusivity and conductivity functions are used as provided. The paper supplies no electrolyte activation energy, so no temperature law is added for these functions.
- Ayush's initial stoichiometries and a 5 Ah nominal capacity are used for the initial fields and reported SOC. The paper does not provide stoichiometric cutoff bounds for a bounded SOC mapping.
- `FHM_thermal.mph` is retained as an equation reference. Its material values do not replace Ayush's parameter tables.

## Generated dataset status

The workspace now contains 12 simulation cases: the five Ayush core cases plus the seven other rate/temperature combinations present in TEC. `dataset/dataset_audit.json` records concentration ranges, case durations, cutoff voltages, and current-balance errors. All cases reached the 2.5 V cutoff, had positive solid/electrolyte concentrations, and passed the integrated reaction-current check; maximum electrode current mismatch across the grid is 0.0124 A. The 1C/25C mesh refinement check is in `dataset/fine_mesh_check.json`: changing from 144 to 288 points changed cutoff time by 1.64 s, voltage by at most 0.017 V, and temperature by at most 0.007 K.

TEC validation retains metrics per cell in `dataset/tec_validation_metrics.json`. It has 47 records with a discharge segment and one 0.1C/0C file with no detected discharge current. Across the 47 comparisons, mean voltage RMSE is 0.346 V and mean temperature RMSE is 1.89C. Cell 791 has unusually high recorded temperature errors (about 13–15C) at all three test temperatures; its records are preserved and not fitted away. These are external validation errors, not internal-state labels.

## Equation corrections confirmed during debugging

- The initial solid potentials now use the case-temperature OCP (`U_ref + dU/dT * (T - T_ref)`), rather than the reference-temperature OCP. This removes a nonzero initial Butler-Volmer current.
- The tabulated entropic fits are converted from mV/K to V/K before use. Without this conversion, the entropic heat term reached hundreds of watts and drove the cell temperature in the wrong direction.
- Electrolyte mass and charge balances use divergence of the concentration-dependent fluxes. This is the conservative form needed to balance current when `D_e` and `K_e` vary with concentration. It differs from the printed coefficient-times-second-derivative expressions; metadata records this correction.
- The inactive separator receives a `1e-20` numerical solid transport coefficient because zero coefficients make PyBaMM's harmonic finite-volume interpolation singular. The separator still has zero reaction and its potential is constrained to the interpolated reference profile.

The 1C/25C run now reaches the 2.5 V cutoff at about 3301 s. Integrated reaction current is 5.005 A in the negative electrode and -5.000 A in the positive electrode at cutoff; the maximum negative-side deviation from 5 A is about 0.11%. Temperature rises from 25C to about 37.1C. The reference case passed the initialization and current-balance checks. Mesh refinement, concentration checks over all cases, and validation metrics remain to be run.

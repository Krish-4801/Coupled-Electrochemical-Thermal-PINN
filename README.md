# Battery Thermal Model and PINN Dataset

Research code and artifacts for a thermal fully homogenized battery model (TFHM), operating-condition studies, and physics-informed neural network (PINN) dataset preparation for the LG INR21700-M50 cell.

## Project contents

- `tfhm_model.py`, `tfhm_parameters.py`, `tfhm_solver.py` — model, parameterization, and solver.
- `generate_tfhm_dataset.py`, `audit_tfhm_dataset.py`, `validate_tec.py` — simulation generation, dataset audit, and comparison with TEC reference data.
- `generate_pinn_dataset.py` — prepares train, validation, test, and collocation artifacts from the simulation data.
- `run_diagnostics.py` — physical and data diagnostics.
- `dataset/` — 12 generated operating cases and audit metadata.
- `pinn_dataset/` — PINN train/validation/test and collocation NPZ artifacts.
- `docs/` — model audit, temperature dynamics, mathematical specification, and engineering report.
- `visualizations/` — generated plots.
- `FHM_thermal.mph` — local COMSOL equation reference model (not included in this repository).

## Status and scope

The checked-in reports describe numerical audits and benchmark results for the generated cases. The implementation includes documented modeling approximations; read `TFHM_DATA_GENERATION.md` and `docs/TFHM_AUDIT_REPORT.md` before reusing the model. In particular, the solid concentration interface conditions are currently represented by region-average source terms, and the reported TEC comparisons are external validation metrics rather than internal-state labels.

This repository is a research artifact, not a validated battery-management or safety-control product. Results depend on the supplied model assumptions, parameter tables, and operating envelope.

## Environment

Python dependencies used by the scripts include NumPy, SciPy, pandas, matplotlib, and PyBaMM. Install a compatible environment, then run commands from the repository root. PyBaMM and solver versions can affect numerical results; record versions for reproducible studies.

## Typical workflow

```bash
python generate_tfhm_dataset.py --help
python audit_tfhm_dataset.py
python validate_tec.py --help
python generate_pinn_dataset.py --help
python run_diagnostics.py --help
```

The dataset-generation details, equations, parameter caveats, and existing results are documented in `TFHM_DATA_GENERATION.md` and `docs/`.

## Data and model provenance

The local `.tec-reduced-model/` directory is an upstream TEC repository checkout used for comparisons and is not included here. Review its README and license before redistributing its code or data. The local `FHM_thermal.mph` COMSOL model is also omitted because redistribution rights have not been confirmed. The generated simulation and PINN NPZ files are included as project artifacts.

## License

No license has been selected for this project. Until one is added, reuse and redistribution permissions are not granted by this repository. Third-party components retain their own licenses.

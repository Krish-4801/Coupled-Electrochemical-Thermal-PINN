"""Acceptance checks and physical integrity audit for TFHM simulation cases."""
from pathlib import Path
import json
import numpy as np

ROOT = Path('dataset')
EXPECTED = {
    f'{rate:g}C_{temp}degC'
    for rate, temp in [
        (0.5, 25), (1, 25), (2, 25), (1, 0), (1, 10),
        (0.1, 0), (0.1, 10), (0.1, 25), (0.5, 0), (0.5, 10), (2, 0), (2, 10)
    ]
}


def audit_case(case_name: str, folder: Path):
    """Perform rigorous physical, mathematical, and data audit on a single simulation case."""
    npz_path = folder / 'simulation.npz'
    meta_path = folder / 'metadata.json'
    assert npz_path.exists(), f'Missing simulation.npz for {case_name}'
    assert meta_path.exists(), f'Missing metadata.json for {case_name}'

    meta = json.loads(meta_path.read_text())
    z = np.load(npz_path)
    params = meta.get('parameters', {})
    scenario = meta.get('scenario', {})

    # 1. Coordinate Monotonicity & Dimension Checks
    t = z['time_s']
    assert t.ndim == 1 and len(t) > 1, f'{case_name}: invalid time array shape'
    assert np.all(np.diff(t) > 0), f'{case_name}: time array is not strictly monotonic'

    x_n = z['x_negative_m']
    x_s = z['x_separator_m']
    x_p = z['x_positive_m']
    assert np.all(np.diff(x_n) > 0), f'{case_name}: x_negative_m is not monotonic'
    assert np.all(np.diff(x_s) > 0), f'{case_name}: x_separator_m is not monotonic'
    assert np.all(np.diff(x_p) > 0), f'{case_name}: x_positive_m is not monotonic'

    n_n, n_s, n_p = len(x_n), len(x_s), len(x_p)
    nx = n_n + n_s + n_p
    assert n_n == meta['mesh']['points_per_region']['negative']
    assert n_s == meta['mesh']['points_per_region']['separator']
    assert n_p == meta['mesh']['points_per_region']['positive']

    # 2. Shape and NaN / Inf checks across all stored fields
    nan_count = 0
    inf_count = 0
    for key in z.files:
        arr = z[key]
        nans = int(np.isnan(arr).sum())
        infs = int(np.isinf(arr).sum())
        nan_count += nans
        inf_count += infs
        assert nans == 0, f'{case_name}: {key} contains {nans} NaNs'
        assert infs == 0, f'{case_name}: {key} contains {infs} Infs'

    for field in ['solid_concentration', 'electrolyte_concentration', 'solid_potential', 'electrolyte_potential', 'reaction_current_density']:
        assert z[field].shape == (nx, len(t)), f'{case_name}: {field} shape mismatch {z[field].shape} vs ({nx}, {len(t)})'

    # 3. Cutoff Voltage and Current Conservation
    v_final = float(z['voltage_V'][-1])
    assert abs(v_final - params.get('lower_voltage_cutoff_V', 2.5)) < 1e-4, f'{case_name}: final voltage {v_final} != 2.5 V'

    I = z['current_A']
    In = z['negative_reaction_current_A']
    Ip = z['positive_reaction_current_A']
    mismatch = max(float(np.max(np.abs(In - I))), float(np.max(np.abs(Ip + I))))
    assert mismatch < max(0.05, 0.01 * float(np.max(np.abs(I)))), f'{case_name}: electrode current mismatch {mismatch} A'

    # 4. Thermal Energy Conservation Audit (|E_gen - (E_acc + E_loss)| / E_gen <= 2%)
    rho = params['density_kg_m3']
    cp = params['heat_capacity_J_kg_K']
    V_cell = params['cell_volume_m3']
    h = params['heat_transfer_W_m2_K']
    A_ht = params['heat_transfer_area_m2']
    C_th = rho * cp * V_cell
    U_th = h * A_ht
    T_amb = scenario['temperature_C'] + 273.15

    T = z['temperature_K']
    Q = z['heat_generation_W']
    E_gen = float(np.trapezoid(Q, t))
    E_acc = float(C_th * (T[-1] - T[0]))
    E_loss = float(np.trapezoid(U_th * (T - T_amb), t))
    energy_balance_error = abs(E_gen - (E_acc + E_loss)) / max(abs(E_gen), 1e-6)
    assert energy_balance_error <= 0.02, f'{case_name}: thermal energy balance error {energy_balance_error:.4%} exceeds 2%'

    # 5. Lithium Species Conservation Audit (< 0.5% drift, target < 0.1%)
    A_cell = params['cell_area_m2']
    eps_sn = params['negative_active_fraction']
    eps_sp = params['positive_active_fraction']
    dx_n = params['negative_thickness_m'] / n_n
    dx_p = params['positive_thickness_m'] / n_p
    cs = z['solid_concentration']

    # Initial and final solid moles
    n_s_anode_0 = eps_sn * np.sum(cs[:n_n, 0]) * dx_n * A_cell
    n_s_cath_0 = eps_sp * np.sum(cs[n_n + n_s:, 0]) * dx_p * A_cell
    n_s_tot_0 = n_s_anode_0 + n_s_cath_0

    n_s_anode_end = eps_sn * np.sum(cs[:n_n, -1]) * dx_n * A_cell
    n_s_cath_end = eps_sp * np.sum(cs[n_n + n_s:, -1]) * dx_p * A_cell
    n_s_tot_end = n_s_anode_end + n_s_cath_end

    delta_n_s_anode = n_s_anode_end - n_s_anode_0
    delta_n_s_cath = n_s_cath_end - n_s_cath_0
    solid_drift = abs(n_s_tot_end - n_s_tot_0) / n_s_tot_0
    assert solid_drift < 0.005, f'{case_name}: solid lithium species drift {solid_drift:.4%} exceeds 0.5%'

    # Faraday charge balance
    F = params['F_C_mol']
    faraday_moles = float(np.trapezoid(I, t)) / F
    faraday_error = abs(delta_n_s_cath - faraday_moles) / max(faraday_moles, 1e-6)
    assert faraday_error < 0.005, f'{case_name}: Faraday charge transfer mismatch {faraday_error:.4%}'

    # Electrolyte species conservation
    eps_en = params['negative_electrolyte_fraction']
    eps_es = params['separator_electrolyte_fraction']
    eps_ep = params['positive_electrolyte_fraction']
    dx_s = params['separator_thickness_m'] / n_s
    ce = z['electrolyte_concentration']

    n_e_0 = A_cell * (eps_en * np.sum(ce[:n_n, 0]) * dx_n + eps_es * np.sum(ce[n_n:n_n+n_s, 0]) * dx_s + eps_ep * np.sum(ce[n_n+n_s:, 0]) * dx_p)
    n_e_end = A_cell * (eps_en * np.sum(ce[:n_n, -1]) * dx_n + eps_es * np.sum(ce[n_n:n_n+n_s, -1]) * dx_s + eps_ep * np.sum(ce[n_n+n_s:, -1]) * dx_p)
    electrolyte_drift = abs(n_e_end - n_e_0) / n_e_0

    # Total cell lithium conservation (solid + liquid phase)
    total_li_0 = n_s_tot_0 + n_e_0
    total_li_end = n_s_tot_end + n_e_end
    total_li_drift = abs(total_li_end - total_li_0) / total_li_0
    assert total_li_drift < 0.005, f'{case_name}: total cell lithium drift {total_li_drift:.4%} exceeds 0.5%'

    # Electrolyte pool physical tolerance checks:
    # 1. Scaled to total cell inventory (<= 0.5% drift)
    # 2. Isolated electrolyte pool drift (<= 3.0%, accounting for small ~2% pool volume)
    electrolyte_drift_scaled = abs(n_e_end - n_e_0) / total_li_0
    assert electrolyte_drift_scaled < 0.005, f'{case_name}: scaled electrolyte drift {electrolyte_drift_scaled:.4%} exceeds 0.5%'
    assert electrolyte_drift < 0.03, f'{case_name}: isolated electrolyte drift {electrolyte_drift:.4%} exceeds physical tolerance 3%'

    # 6. Decomposed Heat Source Verification (if present)
    if 'heat_reversible_W' in z and 'heat_irreversible_W' in z:
        q_rev = z['heat_reversible_W']
        q_irr = z['heat_irreversible_W']
        q_tot = z['heat_generation_W']
        decomp_diff = float(np.max(np.abs(q_tot - (q_irr + q_rev))))
        assert decomp_diff < 1e-5, f'{case_name}: heat decomposition mismatch {decomp_diff:.2e} W'

    report = {
        'case': case_name,
        'samples': len(t),
        'duration_s': float(t[-1]),
        'voltage_cutoff_V': v_final,
        'temperature_min_K': float(T.min()),
        'temperature_max_K': float(T.max()),
        'delta_T_K': float(T.max() - T.min()),
        'E_gen_J': E_gen,
        'E_acc_J': E_acc,
        'E_loss_J': E_loss,
        'energy_balance_error_percent': float(energy_balance_error * 100),
        'anode_delta_mol': float(delta_n_s_anode),
        'cathode_delta_mol': float(delta_n_s_cath),
        'solid_drift_percent': float(solid_drift * 100),
        'total_li_drift_percent': float(total_li_drift * 100),
        'faraday_error_percent': float(faraday_error * 100),
        'electrolyte_drift_percent': float(electrolyte_drift * 100),
        'electrolyte_drift_scaled_percent': float(electrolyte_drift_scaled * 100),
        'max_electrode_current_mismatch_A': mismatch,
        'nan_count': nan_count,
        'inf_count': inf_count,
        'status': 'PASS',
    }
    return report


def main():
    reports = []
    print(f'Starting comprehensive audit of {len(EXPECTED)} TFHM simulation cases...')
    print(f'{"Case":<14} | {"Duration [s]":>12} | {"T_max [C]":>9} | {"E_gen [J]":>10} | {"E_bal Err":>10} | {"Tot Li Drf":>10} | {"Solid Drf":>9} | {"Elyte Drf":>9} | {"Status":>6}')
    print('-' * 108)

    for case in sorted(EXPECTED):
        folder = ROOT / case
        rep = audit_case(case, folder)
        reports.append(rep)
        t_max_c = rep['temperature_max_K'] - 273.15
        print(f'{case:<14} | {rep["duration_s"]:12.1f} | {t_max_c:9.2f} | {rep["E_gen_J"]:10.1f} | {rep["energy_balance_error_percent"]:9.5f}% | {rep["total_li_drift_percent"]:9.4f}% | {rep["solid_drift_percent"]:8.4f}% | {rep["electrolyte_drift_percent"]:8.4f}% | {rep["status"]:>6}')

    print('-' * 108)
    out_json = ROOT / 'dataset_audit.json'
    out_json.write_text(json.dumps(reports, indent=2))
    max_e_err = max(r['energy_balance_error_percent'] for r in reports)
    max_total_li_drift = max(r['total_li_drift_percent'] for r in reports)
    max_solid_li_drift = max(r['solid_drift_percent'] for r in reports)
    max_elyte_scaled_drift = max(r['electrolyte_drift_scaled_percent'] for r in reports)
    max_elyte_drift = max(r['electrolyte_drift_percent'] for r in reports)
    max_i_err = max(r['max_electrode_current_mismatch_A'] for r in reports)

    print(f'\nALL {len(reports)} CASES PASSED STRICT AUDIT!')
    print(f'Maximum Thermal Energy Balance Error : {max_e_err:.5f}% (Threshold: <= 2.0%)')
    print(f'Maximum Total Cell Lithium Drift     : {max_total_li_drift:.5f}% (Threshold: < 0.5%)')
    print(f'Maximum Solid Lithium Species Drift : {max_solid_li_drift:.5f}% (Threshold: < 0.5%)')
    print(f'Maximum Scaled Electrolyte Drift     : {max_elyte_scaled_drift:.5f}% (Threshold: < 0.5%)')
    print(f'Maximum Isolated Electrolyte Drift   : {max_elyte_drift:.5f}% (Threshold: < 3.0%)')
    print(f'Maximum Electrode Current Mismatch   : {max_i_err:.5g} A')
    print(f'Detailed audit metrics written to: {out_json}')


if __name__ == '__main__':
    main()

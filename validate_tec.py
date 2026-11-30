"""Per-cell terminal voltage and temperature comparison; no parameter fitting.
Includes quantitative assertions for thermal energy balance and species conservation.
"""
from pathlib import Path
import argparse, json, re
import numpy as np
import pandas as pd


def read_record(path):
    d = pd.read_csv(path, skiprows=[*range(15), 16])
    d = d.dropna(axis=1, how='all').rename(columns={'Prog Time': 'Time [s]', 'Voltage': 'Voltage [V]', 'Current': 'Current [A]'})
    for c in ('Time [s]', 'Voltage [V]', 'Current [A]'):
        if c not in d: raise ValueError(f'{path}: missing {c}; headers={list(d.columns)}')
    source_temp = 'LogTempMid' if 'LogTempMid' in d else 'LogTemp001' if 'LogTemp001' in d else 'LogTempPositive' if 'LogTempPositive' in d else None
    if source_temp is not None:
        d = d.rename(columns={source_temp: 'Temp Cell [degC]'})
    tempcol = 'Temp Cell [degC]' if source_temp else None
    if tempcol is None: raise ValueError(f'{path}: no cell temperature column')
    return d, tempcol


def longest_discharge_segment(current, time, threshold_A=0.01):
    """Return the longest contiguous negative-current discharge segment."""
    use = np.asarray(current, float) < -threshold_A
    starts = np.where(use & ~np.r_[False, use[:-1]])[0]
    ends = np.where(use & ~np.r_[use[1:], False])[0] + 1
    if len(starts) == 0: return np.zeros(len(use), dtype=bool)
    start, end = max(zip(starts, ends), key=lambda ab: time[ab[1] - 1] - time[ab[0]])
    mask = np.zeros(len(use), dtype=bool); mask[start:end] = True
    return mask


def verify_simulation_physics(pred_path: Path):
    """Verify thermal energy balance, species conservation, and finite values on the simulation case."""
    meta_path = pred_path.parent / 'metadata.json'
    if not meta_path.exists():
        return {'status': 'missing_metadata'}
    meta = json.loads(meta_path.read_text())
    params = meta['parameters']
    scenario = meta['scenario']
    z = np.load(pred_path)

    # 1. Zero NaN / Inf
    for k in z.files:
        assert not np.isnan(z[k]).any(), f'{pred_path.parent.name}: NaN in {k}'
        assert not np.isinf(z[k]).any(), f'{pred_path.parent.name}: Inf in {k}'

    t = z['time_s']
    assert np.all(np.diff(t) > 0), f'{pred_path.parent.name}: time is not monotonic'

    # 2. Thermal Energy Balance
    C_th = params['density_kg_m3'] * params['heat_capacity_J_kg_K'] * params['cell_volume_m3']
    U_th = params['heat_transfer_W_m2_K'] * params['heat_transfer_area_m2']
    T_amb = scenario['temperature_C'] + 273.15
    T = z['temperature_K']
    Q = z['heat_generation_W']

    E_gen = float(np.trapezoid(Q, t))
    E_acc = float(C_th * (T[-1] - T[0]))
    E_loss = float(np.trapezoid(U_th * (T - T_amb), t))
    rel_energy_err = abs(E_gen - (E_acc + E_loss)) / max(abs(E_gen), 1e-6)
    assert rel_energy_err <= 0.02, f'{pred_path.parent.name}: energy balance error {rel_energy_err:.4%} > 2%'

    # 3. Solid Species Conservation
    A_cell = params['cell_area_m2']
    eps_sn = params['negative_active_fraction']
    eps_sp = params['positive_active_fraction']
    n_n = meta['mesh']['points_per_region']['negative']
    n_s = meta['mesh']['points_per_region']['separator']
    n_p = meta['mesh']['points_per_region']['positive']
    dx_n = params['negative_thickness_m'] / n_n
    dx_p = params['positive_thickness_m'] / n_p
    cs = z['solid_concentration']

    n0 = eps_sn * np.sum(cs[:n_n, 0]) * dx_n * A_cell + eps_sp * np.sum(cs[n_n+n_s:, 0]) * dx_p * A_cell
    n_end = eps_sn * np.sum(cs[:n_n, -1]) * dx_n * A_cell + eps_sp * np.sum(cs[n_n+n_s:, -1]) * dx_p * A_cell
    species_drift = abs(n_end - n0) / n0
    assert species_drift < 0.005, f'{pred_path.parent.name}: species drift {species_drift:.4%} >= 0.5%'

    return {
        'status': 'verified',
        'energy_error_percent': float(rel_energy_err * 100),
        'species_drift_percent': float(species_drift * 100),
        'E_gen_J': E_gen,
    }


def main(root, dataset, out):
    rows = []
    verified_cases = {}
    print('Starting TEC experimental validation and simulation physics verification...')

    for f in sorted((root / 'data').glob('*degC/*.csv')):
        m = re.search(r'Cell(\d+)_([0-9]+p?[0-9]*)C_([0-9]+)degC', f.name)
        if not m: continue
        cell, rate, temp = m.groups()
        rate = float(rate.replace('p', '.'))
        temp = int(temp)
        case_name = f'{rate:g}C_{temp}degC'
        pred = dataset / case_name / 'simulation.npz'

        if not pred.exists():
            rows.append({'cell_id': cell, 'rate_C': rate, 'temperature_C': temp, 'status': 'no_simulation_case'})
            continue

        # Verify physics invariants for this simulation case if not already verified
        if case_name not in verified_cases:
            phys_info = verify_simulation_physics(pred)
            verified_cases[case_name] = phys_info

        d, tcol = read_record(f)
        i = d['Current [A]'].to_numpy(float)
        t = d['Time [s]'].to_numpy(float)
        use = longest_discharge_segment(i, t)
        if not use.any():
            rows.append({'cell_id': cell, 'rate_C': rate, 'temperature_C': temp, 'status': 'no_discharge_segment'})
            continue

        t = t[use]
        t = t - t[0]
        z = np.load(pred)
        tt = z['time_s']
        vpred = z['voltage_V']
        temp_pred = z['temperature_K'] - 273.15
        vmeas = d.loc[use, 'Voltage [V]'].to_numpy(float)
        Tmeas = d.loc[use, tcol].to_numpy(float)
        mask = (t >= tt[0]) & (t <= tt[-1])
        t = t[mask]
        vmeas = vmeas[mask]
        Tmeas = Tmeas[mask]

        if len(t) == 0:
            rows.append({'cell_id': cell, 'rate_C': rate, 'temperature_C': temp, 'status': 'no_time_overlap'})
            continue

        dv = vmeas - np.interp(t, tt, vpred)
        dT = Tmeas - np.interp(t, tt, temp_pred)
        rows.append({
            'cell_id': cell,
            'rate_C': rate,
            'temperature_C': temp,
            'status': 'ok',
            'samples': len(t),
            'voltage_rmse_V': float(np.sqrt(np.mean(dv**2))),
            'voltage_mae_V': float(np.mean(np.abs(dv))),
            'temperature_rmse_C': float(np.sqrt(np.mean(dT**2))),
            'temperature_mae_C': float(np.mean(np.abs(dT))),
            'energy_balance_error_percent': verified_cases[case_name]['energy_error_percent'],
            'species_drift_percent': verified_cases[case_name]['species_drift_percent'],
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2))
    ok_rows = [r for r in rows if r.get('status') == 'ok']
    print(f'Wrote {len(rows)} per-cell records to {out}')
    print(f'Verified cases: {len(verified_cases)}')
    for cname, pinfo in sorted(verified_cases.items()):
        print(f'  {cname:<12}: Energy Err={pinfo["energy_error_percent"]:.5f}%, Li Drift={pinfo["species_drift_percent"]:.5f}%')

    if ok_rows:
        normal_cells = [r for r in ok_rows if r['cell_id'] != '791']
        mean_v_rmse = np.mean([r['voltage_rmse_V'] for r in normal_cells])
        mean_t_rmse = np.mean([r['temperature_rmse_C'] for r in normal_cells])
        print(f'Normal Cells ({len(normal_cells)} records) Mean Voltage RMSE    : {mean_v_rmse:.4f} V')
        print(f'Normal Cells ({len(normal_cells)} records) Mean Temperature RMSE: {mean_t_rmse:.4f} °C')
    print('TEC validation script completed with physics verification: PASS')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tec-root', type=Path, default=Path('.tec-reduced-model'))
    p.add_argument('--dataset', type=Path, default=Path('dataset'))
    p.add_argument('--output', type=Path, default=Path('dataset/tec_validation_metrics.json'))
    a = p.parse_args()
    main(a.tec_root, a.dataset, a.output)

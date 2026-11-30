"""Independent Adversarial Verification Suite: Species Conservation, Entropic Dynamics, Boundary Stress.

Challenger: challenger_m1_2
Milestone: Milestone 1 (TFHM Model & Dataset Verification Audit)
Tests:
1. Lithium species mass conservation across all 12 cases (solid, electrolyte, total, Faraday).
2. Reversible entropic heat dynamics and sub-ambient cooling at 0.1C (25°C vs 10°C).
3. Boundary stress and stability at terminal cutoff (V -> 2.5 V) for 2C discharge at 0°C.
"""
from pathlib import Path
import json
import numpy as np

DATASET_ROOT = Path("dataset")
ALL_CASES = sorted([
    "0.1C_0degC", "0.1C_10degC", "0.1C_25degC",
    "0.5C_0degC", "0.5C_10degC", "0.5C_25degC",
    "1C_0degC", "1C_10degC", "1C_25degC",
    "2C_0degC", "2C_10degC", "2C_25degC"
])


def verify_species_conservation_all_cases():
    """Verify solid, electrolyte, and total lithium mass conservation across all 12 cases."""
    results = {}
    print("=" * 80)
    print("TEST 1: LITHIUM SPECIES CONSERVATION ACROSS ALL 12 CASES")
    print("=" * 80)
    print(f"{'Case':<12} | {'Solid Drift':>11} | {'Total Drift':>11} | {'Elyte Drift':>11} | {'Faraday Err':>11} | {'Status':>8}")
    print("-" * 80)

    for case in ALL_CASES:
        folder = DATASET_ROOT / case
        z = np.load(folder / "simulation.npz")
        meta = json.loads((folder / "metadata.json").read_text())
        p = meta["parameters"]
        m = meta["mesh"]["points_per_region"]
        nn, ns, np_pts = m["negative"], m["separator"], m["positive"]
        dx = 1.2e-6
        A = p["cell_area_m2"]
        F = p["F_C_mol"]

        eps_sn, eps_sp = p["negative_active_fraction"], p["positive_active_fraction"]
        eps_en, eps_es, eps_ep = (
            p["negative_electrolyte_fraction"],
            p["separator_electrolyte_fraction"],
            p["positive_electrolyte_fraction"],
        )

        cs = z["solid_concentration"]
        ce = z["electrolyte_concentration"]
        t = z["time_s"]
        I = z["current_A"]

        # Solid lithium inventory [mol]
        ns_anode_0 = A * dx * eps_sn * np.sum(cs[:nn, 0])
        ns_cath_0 = A * dx * eps_sp * np.sum(cs[nn + ns:, 0])
        ns_0 = ns_anode_0 + ns_cath_0

        ns_anode_end = A * dx * eps_sn * np.sum(cs[:nn, -1])
        ns_cath_end = A * dx * eps_sp * np.sum(cs[nn + ns:, -1])
        ns_end = ns_anode_end + ns_cath_end

        solid_drift = float(abs(ns_end - ns_0) / ns_0)

        # Electrolyte lithium inventory [mol]
        ne_0 = float(A * dx * (
            eps_en * np.sum(ce[:nn, 0])
            + eps_es * np.sum(ce[nn:nn + ns, 0])
            + eps_ep * np.sum(ce[nn + ns:, 0])
        ))
        ne_end = float(A * dx * (
            eps_en * np.sum(ce[:nn, -1])
            + eps_es * np.sum(ce[nn:nn + ns, -1])
            + eps_ep * np.sum(ce[nn + ns:, -1])
        ))
        electrolyte_drift = float(abs(ne_end - ne_0) / ne_0)

        # Total lithium inventory [mol]
        ntot_0 = ns_0 + ne_0
        ntot_end = ns_end + ne_end
        total_drift = float(abs(ntot_end - ntot_0) / ntot_0)

        # Faraday charge equivalence
        delta_ns_cath = ns_cath_end - ns_cath_0
        faraday_moles = float(np.trapezoid(I, t)) / F
        faraday_err = float(abs(delta_ns_cath - faraday_moles) / max(faraday_moles, 1e-6))

        # Check thresholds
        solid_pass_01 = solid_drift <= 0.001  # <= 0.1%
        solid_pass_05 = solid_drift < 0.005   # < 0.5% (spec)
        total_pass_01 = total_drift <= 0.001  # <= 0.1%
        elyte_pass_01 = electrolyte_drift <= 0.001  # <= 0.1%

        status = "PASS" if (solid_pass_01 and total_pass_01) else "FAIL"

        print(
            f"{case:<12} | {solid_drift * 100:10.5f}% | {total_drift * 100:10.5f}% | "
            f"{electrolyte_drift * 100:10.5f}% | {faraday_err * 100:10.5f}% | {status:>8}"
        )

        results[case] = {
            "ns_0_mol": float(ns_0),
            "ns_end_mol": float(ns_end),
            "delta_ns_mol": float(ns_end - ns_0),
            "solid_drift_percent": float(solid_drift * 100),
            "solid_pass_01_percent": bool(solid_pass_01),
            "solid_pass_05_percent": bool(solid_pass_05),
            "ne_0_mol": float(ne_0),
            "ne_end_mol": float(ne_end),
            "delta_ne_mol": float(ne_end - ne_0),
            "electrolyte_drift_percent": float(electrolyte_drift * 100),
            "electrolyte_pass_01_percent": bool(elyte_pass_01),
            "ntot_0_mol": float(ntot_0),
            "ntot_end_mol": float(ntot_end),
            "delta_ntot_mol": float(ntot_end - ntot_0),
            "total_drift_percent": float(total_drift * 100),
            "total_pass_01_percent": bool(total_pass_01),
            "faraday_error_percent": float(faraday_err * 100),
        }

    return results


def verify_entropic_heat_dynamics():
    """Verify reversible heat, total heat, and physical temperature drop at 0.1C (25°C and 10°C)."""
    results = {}
    print("\n" + "=" * 80)
    print("TEST 2: REVERSIBLE ENTROPIC HEAT & THERMAL DYNAMICS (0.1C at 25°C and 10°C)")
    print("=" * 80)

    for case in ["0.1C_25degC", "0.1C_10degC"]:
        folder = DATASET_ROOT / case
        z = np.load(folder / "simulation.npz")
        meta = json.loads((folder / "metadata.json").read_text())
        t = z["time_s"]
        q_rev = z["heat_reversible_W"]
        q_irr = z["heat_irreversible_W"]
        q_tot = z["heat_generation_W"]
        T = z["temperature_K"]
        T_amb = 273.15 + float(meta["scenario"]["temperature_C"])
        delta_T = T - T_amb

        # Negative checks
        is_qrev_neg = bool(np.any(q_rev < 0))
        is_qtot_neg = bool(np.any(q_tot < 0))
        is_temp_subamb = bool(np.any(delta_T < -1e-6))

        t_qrev_neg = float(t[q_rev < 0][-1]) if is_qrev_neg else 0.0
        t_qtot_neg = float(t[q_tot < 0][-1]) if is_qtot_neg else 0.0
        t_temp_subamb = float(t[delta_T < -1e-6][-1]) if is_temp_subamb else 0.0

        min_idx = int(np.argmin(delta_T))
        min_delta_T = float(delta_T[min_idx])
        t_min_temp = float(t[min_idx])

        print(f"\nOperating Case: {case}")
        print(f"  Q_rev initial: {q_rev[0]:.6f} W, min: {np.min(q_rev):.6f} W, max: {np.max(q_rev):.6f} W")
        print(f"  Q_rev < 0 ? {is_qrev_neg} (persists for {t_qrev_neg:.1f} s / {t_qrev_neg/3600:.2f} h)")
        print(f"  Q_irr initial: {q_irr[0]:.6f} W, min: {np.min(q_irr):.6f} W, max: {np.max(q_irr):.6f} W")
        print(f"  Q_tot initial: {q_tot[0]:.6f} W, min: {np.min(q_tot):.6f} W, max: {np.max(q_tot):.6f} W")
        print(f"  Q_tot < 0 ? {is_qtot_neg} (persists for {t_qtot_neg:.1f} s / {t_qtot_neg/3600:.2f} h)")
        print(f"  T drops below T_amb ? {is_temp_subamb}")
        if is_temp_subamb:
            print(f"    Maximum sub-ambient cooling: {min_delta_T*1000:.2f} mK at t = {t_min_temp:.1f} s")
            print(f"    Sub-ambient duration: {t_temp_subamb:.1f} s ({t_temp_subamb/3600:.2f} h)")
        else:
            print(f"    Min T - T_amb: {min_delta_T:.6f} K (no sub-ambient cooling; irreversible heat exceeds |Q_rev|)")

        results[case] = {
            "q_rev_initial_W": float(q_rev[0]),
            "q_rev_min_W": float(np.min(q_rev)),
            "q_rev_max_W": float(np.max(q_rev)),
            "is_qrev_negative": is_qrev_neg,
            "qrev_negative_duration_s": t_qrev_neg,
            "q_irr_initial_W": float(q_irr[0]),
            "q_irr_min_W": float(np.min(q_irr)),
            "q_irr_max_W": float(np.max(q_irr)),
            "q_tot_initial_W": float(q_tot[0]),
            "q_tot_min_W": float(np.min(q_tot)),
            "q_tot_max_W": float(np.max(q_tot)),
            "is_qtot_negative": is_qtot_neg,
            "qtot_negative_duration_s": t_qtot_neg,
            "is_temp_subambient": is_temp_subamb,
            "temp_subambient_duration_s": t_temp_subamb,
            "max_cooling_mK": float(min_delta_T * 1000),
            "time_at_min_temp_s": t_min_temp,
            "final_temperature_C": float(T[-1] - 273.15),
            "max_temperature_C": float(np.max(T) - 273.15),
        }

    return results


def verify_boundary_stress_2C_0degC():
    """Verify cutoff voltage, gradient stability, stoichiometry, and ce positivity for 2C at 0°C."""
    case = "2C_0degC"
    folder = DATASET_ROOT / case
    z = np.load(folder / "simulation.npz")
    meta = json.loads((folder / "metadata.json").read_text())
    p = meta["parameters"]
    m = meta["mesh"]["points_per_region"]
    nn, ns, np_pts = m["negative"], m["separator"], m["positive"]
    dx = 1.2e-6

    t = z["time_s"]
    V = z["voltage_V"]
    T = z["temperature_K"]
    cs = z["solid_concentration"]
    ce = z["electrolyte_concentration"]
    phis = z["solid_potential"]
    phie = z["electrolyte_potential"]
    j = z["reaction_current_density"]

    cmax_n = p["negative_cmax_mol_m3"]
    cmax_p = p["positive_cmax_mol_m3"]

    print("\n" + "=" * 80)
    print("TEST 3: BOUNDARY STRESS AT TERMINAL CUTOFF (2C at 0°C to 2.5 V)")
    print("=" * 80)

    # 1. Voltage cutoff
    v_final = float(V[-1])
    v_target = float(p.get("lower_voltage_cutoff_V", 2.5))
    v_error = abs(v_final - v_target)
    v_pass = v_error < 1e-4
    print(f"Cutoff Voltage: {v_final:.6f} V (target {v_target:.4f} V, error {v_error:.2e} V) -> {'PASS' if v_pass else 'FAIL'}")

    # 2. Stoichiometry bounds
    cs_n = cs[:nn, :]
    cs_p = cs[nn + ns:, :]
    theta_n = cs_n / cmax_n
    theta_p = cs_p / cmax_p

    cs_n_pass = bool(np.all(cs_n > 0) and np.all(cs_n < cmax_n))
    cs_p_pass = bool(np.all(cs_p > 0) and np.all(cs_p < cmax_p))
    print(f"Anode Stoichiometry Range  : [{np.min(theta_n):.4f}, {np.max(theta_n):.4f}] -> {'PASS' if cs_n_pass else 'FAIL'}")
    print(f"Cathode Stoichiometry Range: [{np.min(theta_p):.4f}, {np.max(theta_p):.4f}] -> {'PASS' if cs_p_pass else 'FAIL'}")

    # 3. Electrolyte concentration positivity
    ce_min = float(np.min(ce))
    ce_max = float(np.max(ce))
    ce_pass = ce_min > 0
    print(f"Electrolyte Conc Range     : [{ce_min:.2f}, {ce_max:.2f}] mol/m^3 -> {'PASS' if ce_pass else 'FAIL'}")

    # 4. Spatial gradients at terminal cutoff (t = -1)
    dcs_dx_n = np.diff(cs_n[:, -1]) / dx
    dcs_dx_p = np.diff(cs_p[:, -1]) / dx
    dce_dx = np.diff(ce[:, -1]) / dx
    dphis_dx_n = np.diff(phis[:nn, -1]) / dx
    dphis_dx_s = np.diff(phis[nn-1:nn+ns+1, -1]) / dx
    dphis_dx_p = np.diff(phis[nn+ns:, -1]) / dx
    dphie_dx = np.diff(phie[:, -1]) / dx
    dj_dx_n = np.diff(j[:nn, -1]) / dx
    dj_dx_p = np.diff(j[nn+ns:, -1]) / dx

    print("\nSpatial Gradients at Terminal Cutoff:")
    print(f"  Max |dcs/dx| in Anode    : {np.max(np.abs(dcs_dx_n)):.4e} mol/m^4")
    print(f"  Max |dcs/dx| in Cathode  : {np.max(np.abs(dcs_dx_p)):.4e} mol/m^4")
    print(f"  Max |dce/dx| in Cell     : {np.max(np.abs(dce_dx)):.4e} mol/m^4")
    print(f"  Max |dphis/dx| in Anode  : {np.max(np.abs(dphis_dx_n)):.4e} V/m")
    print(f"  Separator dphis/dx slope : {np.mean(dphis_dx_s[1:-1]):.4e} V/m (linear Laplace transition)")
    print(f"  Max |dphis/dx| in Cathode: {np.max(np.abs(dphis_dx_p)):.4e} V/m")
    print(f"  Max |dphie/dx| in Cell   : {np.max(np.abs(dphie_dx)):.4e} V/m")
    print(f"  Max |dj/dx| within Anode : {np.max(np.abs(dj_dx_n)):.4e} A/m^4")
    print(f"  Max |dj/dx| within Cath  : {np.max(np.abs(dj_dx_p)):.4e} A/m^4")

    # 5. Temporal rates at cutoff
    dV_dt = float((V[-1] - V[-2]) / (t[-1] - t[-2]))
    dT_dt = float((T[-1] - T[-2]) / (t[-1] - t[-2]))
    dcs_dt = float(np.max(np.abs((cs[:, -1] - cs[:, -2]) / (t[-1] - t[-2]))))

    print(f"\nTemporal Rates at Cutoff:")
    print(f"  dV/dt at cutoff : {dV_dt:.5f} V/s")
    print(f"  dT/dt at cutoff : {dT_dt:.5f} K/s")
    print(f"  Max |dcs/dt|    : {dcs_dt:.4e} mol/(m^3 s)")

    all_pass = bool(v_pass and cs_n_pass and cs_p_pass and ce_pass)
    print(f"\nOverall Boundary Stress Verdict: {'PASS' if all_pass else 'FAIL'}")

    return {
        "case": case,
        "cutoff_voltage_V": v_final,
        "cutoff_target_V": v_target,
        "voltage_error_V": v_error,
        "voltage_pass": v_pass,
        "anode_theta_range": [float(np.min(theta_n)), float(np.max(theta_n))],
        "cathode_theta_range": [float(np.min(theta_p)), float(np.max(theta_p))],
        "cs_in_bounds": bool(cs_n_pass and cs_p_pass),
        "ce_range_mol_m3": [ce_min, ce_max],
        "ce_strictly_positive": ce_pass,
        "max_abs_dcs_dx_anode": float(np.max(np.abs(dcs_dx_n))),
        "max_abs_dcs_dx_cath": float(np.max(np.abs(dcs_dx_p))),
        "max_abs_dce_dx": float(np.max(np.abs(dce_dx))),
        "max_abs_dphis_dx_anode": float(np.max(np.abs(dphis_dx_n))),
        "separator_dphis_dx": float(np.mean(dphis_dx_s[1:-1])),
        "max_abs_dphis_dx_cath": float(np.max(np.abs(dphis_dx_p))),
        "max_abs_dphie_dx": float(np.max(np.abs(dphie_dx))),
        "dV_dt_cutoff_V_s": dV_dt,
        "dT_dt_cutoff_K_s": dT_dt,
        "max_abs_dcs_dt_cutoff": dcs_dt,
        "all_pass": all_pass,
    }


def main():
    species_res = verify_species_conservation_all_cases()
    entropic_res = verify_entropic_heat_dynamics()
    boundary_res = verify_boundary_stress_2C_0degC()

    out_file = Path("tests/adversarial_species_extremes_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "species_conservation": species_res,
        "entropic_dynamics": entropic_res,
        "boundary_stress_2C_0degC": boundary_res,
    }
    out_file.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved machine-readable test results to {out_file}")


if __name__ == "__main__":
    main()

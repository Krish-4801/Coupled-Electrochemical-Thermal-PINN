"""Adversarial Verification of Thermal Energy Balance and Quadrature Sensitivity.

Milestone 1 Challenger 1 Test Suite.
Tests thermal energy balance across all 12 cases in dataset/ under multiple
quadrature schemes and instantaneous ODE rate evaluation.
"""

from pathlib import Path
import json
import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent.parent / "dataset"
CASES = [
    f"{rate:g}C_{temp}degC"
    for rate, temp in [
        (0.1, 0), (0.1, 10), (0.1, 25),
        (0.5, 0), (0.5, 10), (0.5, 25),
        (1.0, 0), (1.0, 10), (1.0, 25),
        (2.0, 0), (2.0, 10), (2.0, 25),
    ]
]


def evaluate_case(case_name: str, folder: Path):
    npz_path = folder / "simulation.npz"
    meta_path = folder / "metadata.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing files for {case_name}")

    meta = json.loads(meta_path.read_text())
    z = np.load(npz_path)
    params = meta["parameters"]
    scenario = meta["scenario"]

    t = z["time_s"]
    T = z["temperature_K"]
    Q_gen = z["heat_generation_W"]
    N_t = len(t)
    dt = np.diff(t)

    # Physical parameters
    rho = params["density_kg_m3"]
    cp = params["heat_capacity_J_kg_K"]
    V_cell = params["cell_volume_m3"]
    h = params["heat_transfer_W_m2_K"]
    A_ht = params["heat_transfer_area_m2"]
    C_th = rho * cp * V_cell
    U_th = h * A_ht
    T_amb = scenario["temperature_C"] + 273.15

    # Convective heat loss rate
    Q_loss = U_th * (T - T_amb)

    # 1. Thermal Accumulation (Exact state change)
    E_acc = float(C_th * (T[-1] - T[0]))

    # 2. Quadrature Sensitivity
    quadratures = {}

    # Method 1: Trapezoidal Rule
    E_gen_trap = float(np.trapezoid(Q_gen, t))
    E_loss_trap = float(np.trapezoid(Q_loss, t))
    err_trap = abs(E_gen_trap - (E_acc + E_loss_trap)) / max(abs(E_gen_trap), 1e-6) * 100.0
    quadratures["trapezoidal"] = {
        "E_gen": E_gen_trap,
        "E_loss": E_loss_trap,
        "E_acc": E_acc,
        "delta_E_J": E_gen_trap - (E_acc + E_loss_trap),
        "error_pct": err_trap,
    }

    # Method 2: Simpson's Rule (Composite Simpson for non-uniform grid)
    E_gen_simp = float(simpson(Q_gen, x=t))
    E_loss_simp = float(simpson(Q_loss, x=t))
    err_simp = abs(E_gen_simp - (E_acc + E_loss_simp)) / max(abs(E_gen_simp), 1e-6) * 100.0
    quadratures["simpson"] = {
        "E_gen": E_gen_simp,
        "E_loss": E_loss_simp,
        "E_acc": E_acc,
        "delta_E_J": E_gen_simp - (E_acc + E_loss_simp),
        "error_pct": err_simp,
    }

    # Method 3: Left Riemann Sum (Euler forward)
    E_gen_left = float(np.sum(Q_gen[:-1] * dt))
    E_loss_left = float(np.sum(Q_loss[:-1] * dt))
    err_left = abs(E_gen_left - (E_acc + E_loss_left)) / max(abs(E_gen_left), 1e-6) * 100.0
    quadratures["left_riemann"] = {
        "E_gen": E_gen_left,
        "E_loss": E_loss_left,
        "E_acc": E_acc,
        "delta_E_J": E_gen_left - (E_acc + E_loss_left),
        "error_pct": err_left,
    }

    # Method 4: Right Riemann Sum (Euler backward)
    E_gen_right = float(np.sum(Q_gen[1:] * dt))
    E_loss_right = float(np.sum(Q_loss[1:] * dt))
    err_right = abs(E_gen_right - (E_acc + E_loss_right)) / max(abs(E_gen_right), 1e-6) * 100.0
    quadratures["right_riemann"] = {
        "E_gen": E_gen_right,
        "E_loss": E_loss_right,
        "E_acc": E_acc,
        "delta_E_J": E_gen_right - (E_acc + E_loss_right),
        "error_pct": err_right,
    }

    # Method 5: Cubic Spline Integration
    cs_gen = CubicSpline(t, Q_gen)
    cs_loss = CubicSpline(t, Q_loss)
    E_gen_spline = float(cs_gen.integrate(t[0], t[-1]))
    E_loss_spline = float(cs_loss.integrate(t[0], t[-1]))
    err_spline = abs(E_gen_spline - (E_acc + E_loss_spline)) / max(abs(E_gen_spline), 1e-6) * 100.0
    quadratures["cubic_spline"] = {
        "E_gen": E_gen_spline,
        "E_loss": E_loss_spline,
        "E_acc": E_acc,
        "delta_E_J": E_gen_spline - (E_acc + E_loss_spline),
        "error_pct": err_spline,
    }

    # 3. Point-by-point Instantaneous Energy Rate Matching
    # Governing ODE: C_th * dT/dt = Q_gen - U_th * (T - T_amb)
    Q_net_thermal = Q_gen - Q_loss  # RHS of ODE

    # A. Central difference (second-order non-uniform)
    dT_dt_grad = np.gradient(T, t)
    Q_acc_grad = C_th * dT_dt_grad
    res_grad = Q_acc_grad - Q_net_thermal

    # B. Cubic Spline derivative
    cs_T = CubicSpline(t, T)
    dT_dt_spline = cs_T(t, 1)  # first derivative
    Q_acc_spline = C_th * dT_dt_spline
    res_spline = Q_acc_spline - Q_net_thermal

    # C. Forward and Backward differences
    dT_dt_fwd = np.empty_like(T)
    dT_dt_fwd[:-1] = dt_fwd = (T[1:] - T[:-1]) / dt
    dT_dt_fwd[-1] = dt_fwd[-1]
    res_fwd = C_th * dT_dt_fwd - Q_net_thermal

    dT_dt_bwd = np.empty_like(T)
    dT_dt_bwd[1:] = dt_bwd = (T[1:] - T[:-1]) / dt
    dT_dt_bwd[0] = dt_bwd[0]
    res_bwd = C_th * dT_dt_bwd - Q_net_thermal

    # Metrics on central difference derivative
    max_abs_res_grad = float(np.max(np.abs(res_grad)))
    mean_abs_res_grad = float(np.mean(np.abs(res_grad)))
    rms_res_grad = float(np.sqrt(np.mean(res_grad**2)))

    # Metrics on spline derivative
    max_abs_res_spline = float(np.max(np.abs(res_spline)))
    mean_abs_res_spline = float(np.mean(np.abs(res_spline)))
    rms_res_spline = float(np.sqrt(np.mean(res_spline**2)))

    # Metrics on forward/backward
    rms_res_fwd = float(np.sqrt(np.mean(res_fwd**2)))
    rms_res_bwd = float(np.sqrt(np.mean(res_bwd**2)))

    # R^2 correlation between Q_acc_grad and Q_net_thermal
    ss_tot = np.sum((Q_net_thermal - np.mean(Q_net_thermal))**2)
    ss_res_grad = np.sum(res_grad**2)
    ss_res_spline = np.sum(res_spline**2)
    r2_grad = float(1.0 - ss_res_grad / max(ss_tot, 1e-12))
    r2_spline = float(1.0 - ss_res_spline / max(ss_tot, 1e-12))

    # Location of max residual (time and relative point)
    idx_max_res = int(np.argmax(np.abs(res_grad)))
    t_max_res = float(t[idx_max_res])
    dt_at_max = float(dt[min(idx_max_res, len(dt)-1)])

    # Decomposed heat sources check
    has_decomp = "heat_reversible_W" in z and "heat_irreversible_W" in z
    decomp_max_err = 0.0
    decomp_rxn_err = 0.0
    if has_decomp:
        q_rev = z["heat_reversible_W"]
        q_irr = z["heat_irreversible_W"]
        q_contact = z["heat_contact_W"]
        q_rxn = z["heat_reaction_W"]
        decomp_max_err = float(np.max(np.abs(Q_gen - (q_irr + q_rev))))
        decomp_rxn_err = float(np.max(np.abs(q_irr - (q_contact + q_rxn))))

    # Downsampling / Sparsification Stress Test (simulate sparse sampling)
    # Downsample by 2x, 5x, 10x, 20x, 50x
    downsampling_stress = {}
    for stride in [2, 5, 10, 20, 50, 100]:
        t_sub = t[::stride]
        if t_sub[-1] != t[-1]:
            t_sub = np.append(t_sub, t[-1])
            q_sub = np.append(Q_gen[::stride], Q_gen[-1])
            t_cell_sub = np.append(T[::stride], T[-1])
        else:
            q_sub = Q_gen[::stride]
            t_cell_sub = T[::stride]
        ql_sub = U_th * (t_cell_sub - T_amb)
        e_g_sub = float(np.trapezoid(q_sub, t_sub))
        e_l_sub = float(np.trapezoid(ql_sub, t_sub))
        err_sub = abs(e_g_sub - (E_acc + e_l_sub)) / max(abs(e_g_sub), 1e-6) * 100.0
        downsampling_stress[f"stride_{stride}"] = {
            "points": len(t_sub),
            "error_pct": err_sub,
        }

    return {
        "case": case_name,
        "N_t": N_t,
        "duration_s": float(t[-1]),
        "dt_min_s": float(np.min(dt)),
        "dt_max_s": float(np.max(dt)),
        "dt_mean_s": float(np.mean(dt)),
        "T_init_K": float(T[0]),
        "T_final_K": float(T[-1]),
        "T_max_K": float(np.max(T)),
        "T_min_K": float(np.min(T)),
        "delta_T_K": float(T[-1] - T[0]),
        "C_th_J_K": float(C_th),
        "U_th_W_K": float(U_th),
        "T_amb_K": float(T_amb),
        "quadratures": quadratures,
        "instantaneous_rate": {
            "r2_grad": r2_grad,
            "r2_spline": r2_spline,
            "max_abs_res_grad_W": max_abs_res_grad,
            "mean_abs_res_grad_W": mean_abs_res_grad,
            "rms_res_grad_W": rms_res_grad,
            "max_abs_res_spline_W": max_abs_res_spline,
            "mean_abs_res_spline_W": mean_abs_res_spline,
            "rms_res_spline_W": rms_res_spline,
            "rms_res_fwd_W": rms_res_fwd,
            "rms_res_bwd_W": rms_res_bwd,
            "idx_max_res": idx_max_res,
            "t_max_res_s": t_max_res,
            "dt_at_max_s": dt_at_max,
        },
        "heat_decomposition": {
            "has_decomp": has_decomp,
            "decomp_max_err_W": decomp_max_err,
            "decomp_rxn_err_W": decomp_rxn_err,
        },
        "downsampling_stress": downsampling_stress,
    }


def main():
    print("=" * 100)
    print("CHALLENGER 1: ADVERSARIAL VERIFICATION OF THERMAL ENERGY CONSERVATION & ODE DYNAMICS")
    print("=" * 100)

    results = []
    for c in CASES:
        folder = ROOT / c
        res = evaluate_case(c, folder)
        results.append(res)

    # 1. Quadrature Sensitivity Summary Table
    print("\n1. QUADRATURE SENSITIVITY AND ENERGY BALANCE ERROR (%)")
    print("-" * 100)
    print(f"{'Case':<14} | {'Trapezoid':>11} | {'Simpson':>11} | {'Left Riemann':>14} | {'Right Riemann':>14} | {'Cubic Spline':>14} | {'E_gen [J]':>10}")
    print("-" * 100)
    for r in results:
        q = r["quadratures"]
        print(f"{r['case']:<14} | {q['trapezoidal']['error_pct']:10.5f}% | {q['simpson']['error_pct']:10.5f}% | {q['left_riemann']['error_pct']:13.5f}% | {q['right_riemann']['error_pct']:13.5f}% | {q['cubic_spline']['error_pct']:13.5f}% | {q['trapezoidal']['E_gen']:10.2f}")
    print("-" * 100)

    # 2. Instantaneous Rate Matching Table
    print("\n2. POINT-BY-POINT INSTANTANEOUS ODE RATE MATCHING: C_th*dT/dt vs (Q_gen - U_th*(T-T_amb))")
    print("-" * 100)
    print(f"{'Case':<14} | {'R^2 (grad)':>10} | {'RMS Res [W]':>12} | {'Max Res [W]':>12} | {'Mean Res [W]':>12} | {'t@MaxRes [s]':>12} | {'dt@Max [s]':>10}")
    print("-" * 100)
    for r in results:
        ir = r["instantaneous_rate"]
        print(f"{r['case']:<14} | {ir['r2_grad']:10.6f} | {ir['rms_res_grad_W']:12.6e} | {ir['max_abs_res_grad_W']:12.6e} | {ir['mean_abs_res_grad_W']:12.6e} | {ir['t_max_res_s']:12.1f} | {ir['dt_at_max_s']:10.4f}")
    print("-" * 100)

    # 3. Downsampling / Sparsification Stress Table
    print("\n3. DOWNSAMPLING STRESS TEST: TRAPEZOIDAL ENERGY BALANCE ERROR (%) VS SAMPLING STRIDE")
    print("-" * 100)
    print(f"{'Case':<14} | {'Orig (1x)':>10} | {'2x':>10} | {'5x':>10} | {'10x':>10} | {'20x':>10} | {'50x':>10} | {'100x':>10}")
    print("-" * 100)
    for r in results:
        ds = r["downsampling_stress"]
        q = r["quadratures"]
        print(f"{r['case']:<14} | {q['trapezoidal']['error_pct']:9.5f}% | {ds['stride_2']['error_pct']:9.5f}% | {ds['stride_5']['error_pct']:9.5f}% | {ds['stride_10']['error_pct']:9.5f}% | {ds['stride_20']['error_pct']:9.5f}% | {ds['stride_50']['error_pct']:9.5f}% | {ds['stride_100']['error_pct']:9.5f}%")
    print("-" * 100)

    # Output JSON summary
    out_path = Path(__file__).resolve().parent / "adversarial_verification_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nDetailed JSON output saved to: {out_path}")

    # Check Acceptance Criteria
    max_trap = max(r["quadratures"]["trapezoidal"]["error_pct"] for r in results)
    max_simp = max(r["quadratures"]["simpson"]["error_pct"] for r in results)
    max_spline = max(r["quadratures"]["cubic_spline"]["error_pct"] for r in results)
    max_left = max(r["quadratures"]["left_riemann"]["error_pct"] for r in results)
    max_right = max(r["quadratures"]["right_riemann"]["error_pct"] for r in results)
    min_r2 = min(r["instantaneous_rate"]["r2_grad"] for r in results)

    print("\n" + "=" * 100)
    print("VERIFICATION SUMMARY & VERDICT")
    print("=" * 100)
    print(f"Max Trapezoidal Error  : {max_trap:.6f}% (Threshold: <= 2.0%) -> {'PASS' if max_trap <= 2.0 else 'FAIL'}")
    print(f"Max Simpson's Error    : {max_simp:.6f}% (Threshold: <= 2.0%) -> {'PASS' if max_simp <= 2.0 else 'FAIL'}")
    print(f"Max Cubic Spline Error : {max_spline:.6f}% (Threshold: <= 2.0%) -> {'PASS' if max_spline <= 2.0 else 'FAIL'}")
    print(f"Max Left Riemann Error : {max_left:.6f}% (Threshold: <= 2.0%) -> {'PASS' if max_left <= 2.0 else 'FAIL'}")
    print(f"Max Right Riemann Error: {max_right:.6f}% (Threshold: <= 2.0%) -> {'PASS' if max_right <= 2.0 else 'FAIL'}")
    print(f"Min ODE Rate R^2       : {min_r2:.8f} (Target: > 0.9999) -> {'PASS' if min_r2 > 0.9999 else 'FAIL'}")

    all_pass = (max_trap <= 2.0) and (max_simp <= 2.0) and (max_spline <= 2.0)
    print(f"\nOVERALL VERDICT: {'APPROVE' if all_pass else 'CHALLENGE_FAILED'}")


if __name__ == "__main__":
    main()

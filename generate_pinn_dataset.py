#!/usr/bin/env python3
"""
generate_pinn_dataset.py - Standardized PINN Dataset Generation & Validation Pipeline

Ingests 12 validated Thermal Fully-Homogenized Macroscale (TFHM) simulation cases
from dataset/, isolates decomposed heat sources (Q_ohm, Q_rxn, Q_rev, Q_tot),
normalizes space-time coordinates and thermal state variables, generates space-time
collocation grids (interior, boundary, initial, sparse sensor), and exports
standardized .npz files partitioned into Train, Validation, and Test splits.

Outputs:
  - pinn_dataset/pinn_dataset_train.npz   (8 cases: 66.7% convex hull of conditions)
  - pinn_dataset/pinn_dataset_val.npz     (2 cases: 16.7% in-distribution interpolation)
  - pinn_dataset/pinn_dataset_test.npz    (2 cases: 16.7% hold-out extremes)
  - pinn_dataset/pinn_collocation.npz     (Master collocation grid for PINN residuals)
  - pinn_dataset/metadata.json            (Complete pipeline provenance and schema)

Automated validation checks assert correct shapes, float32 dtypes, non-emptiness,
zero NaN/Inf, and physical bounds across all exported files.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np


# ==============================================================================
# 1. PHYSICAL CONSTANTS & NORMALIZATION SCALES (LG INR21700-M50)
# ==============================================================================

# Physical Geometry & Material Properties
L_N = 8.52e-5          # Anode thickness [m] (85.2 um)
L_S = 1.20e-5          # Separator thickness [m] (12.0 um)
L_P = 7.56e-5          # Cathode thickness [m] (75.6 um)
L_TOTAL = 1.728e-4     # Total micro-sandwich thickness [m] (172.8 um)
R_CYL = 0.0105         # 21700 cell radius [m] (10.5 mm)
V_CELL = 2.40e-5       # Cell volume [m^3]
A_CELL = 0.1027        # Current collector area [m^2]
A_HT = 0.007           # Convective heat transfer surface area [m^2]
H_EXT = 12.15          # Convective heat transfer coefficient [W/(m^2*K)]
RHO = 2719.95          # Effective cell density [kg/m^3]
CP = 1093.65           # Specific heat capacity [J/(kg*K)]
R_CONTACT = 0.0268     # Contact resistance [Ohm]
I_1C = 5.0             # 1C nominal current [A] (5.0 Ah capacity)

# Lumped Thermal Parameters
C_TH = RHO * CP * V_CELL  # Effective thermal capacity: 71.3917 J/K
U_TH = H_EXT * A_HT        # Heat transfer conductance: 0.08505 W/K
TAU_TH = C_TH / U_TH       # Thermal time constant: 839.408 s (~14.0 min)

# Global Dimensionless Normalization Bounds
T_MIN = 270.0          # Global minimum temperature [K] (-3.15 degC)
T_MAX = 325.0          # Global maximum reference temperature [K] (51.85 degC)
DELTA_T_REF = 55.0     # Reference temperature span [K] (T_MAX - T_MIN)
Q_REF = 5.0            # Reference heat generation [W]
Q_VOL_REF = Q_REF / V_CELL  # Reference volumetric heat source: 2.0833e5 W/m^3

# Operating Matrix Partitioning (12 cases)
TRAIN_CASES = [
    "0.1C_10degC", "0.5C_0degC", "0.5C_25degC",
    "1C_0degC", "1C_10degC", "1C_25degC",
    "2C_0degC", "2C_25degC"
]
VAL_CASES = ["0.5C_10degC", "0.1C_25degC"]
TEST_CASES = ["2C_10degC", "0.1C_0degC"]


# ==============================================================================
# 2. CASE INGESTION & DECOMPOSITION PIPELINE
# ==============================================================================

def load_and_process_case(case_dir: Path) -> Dict[str, Any]:
    """
    Ingests simulation.npz and metadata.json for an operating case.
    Verifies energy conservation and extracts all state variables and heat sources.
    """
    npz_path = case_dir / "simulation.npz"
    meta_path = case_dir / "metadata.json"
    
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing simulation file: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    with open(meta_path, "r") as f:
        meta = json.load(f)

    data = np.load(npz_path)
    
    t = data["time_s"].astype(np.float64)
    V = data["voltage_V"].astype(np.float64)
    T = data["temperature_K"].astype(np.float64)
    I = data["current_A"].astype(np.float64)
    soc = data["soc_nominal"].astype(np.float64)
    
    Q_tot = data["heat_generation_W"].astype(np.float64)
    Q_rev = data["heat_reversible_W"].astype(np.float64)
    Q_contact = data["heat_contact_W"].astype(np.float64)
    Q_rxn = data["heat_reaction_W"].astype(np.float64)
    Q_irrev = data["heat_irreversible_W"].astype(np.float64)
    
    # In TFHM: Q_contact is ohmic dissipation (I^2 * R_contact), Q_rxn is overpotential reaction heat
    # Invariant: Q_irrev = Q_contact + Q_rxn, and Q_tot = Q_rev + Q_contact + Q_rxn
    Q_ohm = Q_contact
    
    # Spatial coordinates
    xn = data["x_negative_m"].astype(np.float64)
    xs = data["x_separator_m"].astype(np.float64)
    xp = data["x_positive_m"].astype(np.float64)
    x = np.concatenate([xn, xs, xp])
    
    # Ambient temperature
    T_amb = float(meta["scenario"]["temperature_C"]) + 273.15
    c_rate = float(meta["scenario"]["rate_C"])
    
    # Energy Balance Verification
    E_gen = float(np.trapezoid(Q_tot, t))
    E_acc = float(C_TH * (T[-1] - T[0]))
    E_rej = float(np.trapezoid(U_TH * (T - T_amb), t))
    rel_energy_err = abs(E_gen - (E_acc + E_rej)) / max(abs(E_gen), 1e-6) * 100.0
    
    if rel_energy_err > 2.0:
        raise ValueError(f"Case {case_dir.name} failed energy balance: error = {rel_energy_err:.4f}% > 2.0%")
    
    # Dimensionless Normalization
    t_end = t[-1]
    t_norm = t / t_end
    x_norm = x / L_TOTAL
    T_norm = (T - T_MIN) / DELTA_T_REF
    T_amb_norm = (T_amb - T_MIN) / DELTA_T_REF
    I_norm = I / I_1C
    Q_tot_norm = Q_tot / Q_REF
    Q_vol = Q_tot / V_CELL
    
    return {
        "case_name": case_dir.name,
        "c_rate": c_rate,
        "ambient_temp_K": T_amb,
        "ambient_temp_norm": T_amb_norm,
        "t_end": t_end,
        "time_s": t.astype(np.float32),
        "t_norm": t_norm.astype(np.float32),
        "temperature_K": T.astype(np.float32),
        "temperature_norm": T_norm.astype(np.float32),
        "voltage_V": V.astype(np.float32),
        "current_A": I.astype(np.float32),
        "c_rate_arr": np.full_like(t, c_rate, dtype=np.float32),
        "ambient_temp_K_arr": np.full_like(t, T_amb, dtype=np.float32),
        "ambient_temp_norm_arr": np.full_like(t, T_amb_norm, dtype=np.float32),
        "soc_nominal": soc.astype(np.float32),
        "Q_tot_W": Q_tot.astype(np.float32),
        "Q_ohm_W": Q_ohm.astype(np.float32),
        "Q_rxn_W": Q_rxn.astype(np.float32),
        "Q_rev_W": Q_rev.astype(np.float32),
        "q_tot_vol_W_m3": Q_vol.astype(np.float32),
        "Q_tot_norm": Q_tot_norm.astype(np.float32),
        "x_m": x.astype(np.float32),
        "x_norm": x_norm.astype(np.float32),
        "rel_energy_err": rel_energy_err,
        "E_gen": E_gen,
        "E_acc": E_acc,
        "E_rej": E_rej
    }


# ==============================================================================
# 3. COLLOCATION & SENSOR SAMPLING GENERATOR
# ==============================================================================

def sample_collocation_for_case(
    case_data: Dict[str, Any],
    n_interior: int = 2500,
    n_bc: int = 250,
    n_ic: int = 125,
    n_sensor: int = 250,
    seed: int = 42
) -> Dict[str, np.ndarray]:
    """
    Samples space-time collocation points for a single operating condition:
      - Interior points (70% Latin Hypercube across t* in (0, 0.85); 30% RAD in [0.85, 1.0])
      - Boundary points (x* = 0 and x* = 1)
      - Initial slice points (t* = 0)
      - Sparse surface thermocouple sensor observations (with sigma = 0.2K noise)
    """
    rng = np.random.default_rng(seed)
    
    t_raw = case_data["time_s"]
    t_end = float(case_data["t_end"])
    t_norm = case_data["t_norm"]
    T_norm = case_data["temperature_norm"]
    Q_tot = case_data["Q_tot_W"]
    Q_ohm = case_data["Q_ohm_W"]
    Q_rxn = case_data["Q_rxn_W"]
    Q_rev = case_data["Q_rev_W"]
    
    c_rate = case_data["c_rate"]
    I_norm = float(c_rate)  # Current in 1C units
    T_amb_norm = float(case_data["ambient_temp_norm"])
    
    # 1. Interior Collocation Sampling (Residual-Adaptive Density: 70% uniform/LHS, 30% knee)
    n_base = int(0.70 * n_interior)
    n_knee = n_interior - n_base
    
    t_base = rng.uniform(0.001, 0.85, size=n_base)
    x_base = rng.uniform(0.0, 1.0, size=n_base)
    
    t_knee = rng.uniform(0.85, 0.999, size=n_knee)
    x_knee = rng.uniform(0.0, 1.0, size=n_knee)
    
    t_int = np.concatenate([t_base, t_knee]).astype(np.float32)
    x_int = np.concatenate([x_base, x_knee]).astype(np.float32)
    
    # Sort interior points primarily by time for cache efficiency
    sort_idx = np.argsort(t_int)
    t_int, x_int = t_int[sort_idx], x_int[sort_idx]
    
    # Interpolate heat sources at collocation time points
    Q_tot_interp = np.interp(t_int, t_norm, Q_tot).astype(np.float32)
    Q_ohm_interp = np.interp(t_int, t_norm, Q_ohm).astype(np.float32)
    Q_rxn_interp = np.interp(t_int, t_norm, Q_rxn).astype(np.float32)
    Q_rev_interp = np.interp(t_int, t_norm, Q_rev).astype(np.float32)
    q_vol_interp = (Q_tot_interp / V_CELL).astype(np.float32)
    
    # Operating condition columns for interior: [t*, x*, I*, T_amb*]
    pde_features = np.column_stack([
        t_int,
        x_int,
        np.full_like(t_int, I_norm),
        np.full_like(t_int, T_amb_norm)
    ]).astype(np.float32)
    
    heat_features = np.column_stack([
        Q_tot_interp,
        Q_ohm_interp,
        Q_rxn_interp,
        Q_rev_interp
    ]).astype(np.float32)
    
    # 2. Boundary Collocation Points (x* = 0 left tab/casing, x* = 1 right cooling face)
    n_bc_half = n_bc // 2
    t_bc_left = np.linspace(0.0, 1.0, n_bc_half, dtype=np.float32)
    t_bc_right = np.linspace(0.0, 1.0, n_bc_half, dtype=np.float32)
    
    bc_left = np.column_stack([
        t_bc_left,
        np.zeros_like(t_bc_left),
        np.full_like(t_bc_left, I_norm),
        np.full_like(t_bc_left, T_amb_norm)
    ]).astype(np.float32)
    
    bc_right = np.column_stack([
        t_bc_right,
        np.ones_like(t_bc_right),
        np.full_like(t_bc_right, I_norm),
        np.full_like(t_bc_right, T_amb_norm)
    ]).astype(np.float32)
    
    bc_combined = np.vstack([bc_left, bc_right])
    
    # 3. Initial Condition Collocation Points (t* = 0, x* in [0, 1])
    x_ic = np.linspace(0.0, 1.0, n_ic, dtype=np.float32)
    ic_features = np.column_stack([
        np.zeros_like(x_ic),
        x_ic,
        np.full_like(x_ic, I_norm),
        np.full_like(x_ic, T_amb_norm)
    ]).astype(np.float32)
    ic_temp_norm = np.full(n_ic, T_amb_norm, dtype=np.float32)
    
    # 4. Sparse Sensor Measurement Points (Thermocouple on outer casing x* = 1.0)
    t_sensor = np.linspace(0.0, 1.0, n_sensor, dtype=np.float32)
    T_sensor_clean = np.interp(t_sensor, t_norm, T_norm).astype(np.float32)
    
    # Gaussian noise with sigma = 0.20 K -> dimensionless sigma = 0.20 / 55.0
    sigma_noise = 0.20 / DELTA_T_REF
    sensor_noise = rng.normal(0.0, sigma_noise, size=n_sensor).astype(np.float32)
    T_sensor_noisy = T_sensor_clean + sensor_noise
    
    sensor_features = np.column_stack([
        t_sensor,
        np.ones_like(t_sensor),  # Casing surface x* = 1.0
        np.full_like(t_sensor, I_norm),
        np.full_like(t_sensor, T_amb_norm),
        T_sensor_noisy
    ]).astype(np.float32)
    
    return {
        "collocation_interior": pde_features,
        "collocation_heat_sources": heat_features,
        "collocation_heat_volumetric": q_vol_interp,
        "collocation_boundary": bc_combined,
        "bc_left_coords": bc_left,
        "bc_right_coords": bc_right,
        "collocation_initial": ic_features,
        "ic_temp_norm": ic_temp_norm,
        "sensor_data": sensor_features,
        "sensor_temp_clean": T_sensor_clean,
        "sensor_temp_noisy": T_sensor_noisy
    }


# ==============================================================================
# 4. DATASET PACKAGING & EXPORT PIPELINE
# ==============================================================================

def assemble_split_dataset(
    processed_cases: List[Dict[str, Any]],
    n_interior_per_case: int,
    n_bc_per_case: int,
    n_ic_per_case: int,
    n_sensor_per_case: int,
    seed: int
) -> Dict[str, Any]:
    """
    Concatenates time series, generates collocation points, and structures
    both flat and hierarchical keys for neural network ingestion.
    """
    case_names = [c["case_name"] for c in processed_cases]
    case_boundaries = []
    case_indices = []
    
    # Concatenate time-series state arrays
    time_s_list = []
    t_norm_list = []
    T_K_list = []
    T_norm_list = []
    V_list = []
    I_list = []
    soc_list = []
    c_rate_list = []
    T_amb_K_list = []
    T_amb_norm_list = []
    
    Q_tot_list = []
    Q_ohm_list = []
    Q_rxn_list = []
    Q_rev_list = []
    q_vol_list = []
    Q_tot_norm_list = []
    
    coll_int_list = []
    coll_heat_list = []
    coll_qvol_list = []
    coll_bc_list = []
    coll_bc_left_list = []
    coll_bc_right_list = []
    coll_ic_list = []
    coll_ictemp_list = []
    sensor_data_list = []
    sensor_clean_list = []
    sensor_noisy_list = []
    
    current_idx = 0
    for idx, c in enumerate(processed_cases):
        n_t = len(c["time_s"])
        case_boundaries.append((current_idx, current_idx + n_t))
        case_indices.append(np.full(n_t, idx, dtype=np.int32))
        current_idx += n_t
        
        time_s_list.append(c["time_s"])
        t_norm_list.append(c["t_norm"])
        T_K_list.append(c["temperature_K"])
        T_norm_list.append(c["temperature_norm"])
        V_list.append(c["voltage_V"])
        I_list.append(c["current_A"])
        soc_list.append(c["soc_nominal"])
        c_rate_list.append(c["c_rate_arr"])
        T_amb_K_list.append(c["ambient_temp_K_arr"])
        T_amb_norm_list.append(c["ambient_temp_norm_arr"])
        
        Q_tot_list.append(c["Q_tot_W"])
        Q_ohm_list.append(c["Q_ohm_W"])
        Q_rxn_list.append(c["Q_rxn_W"])
        Q_rev_list.append(c["Q_rev_W"])
        q_vol_list.append(c["q_tot_vol_W_m3"])
        Q_tot_norm_list.append(c["Q_tot_norm"])
        
        # Collocation generation for this case
        coll = sample_collocation_for_case(
            c,
            n_interior=n_interior_per_case,
            n_bc=n_bc_per_case,
            n_ic=n_ic_per_case,
            n_sensor=n_sensor_per_case,
            seed=seed + idx * 101
        )
        coll_int_list.append(coll["collocation_interior"])
        coll_heat_list.append(coll["collocation_heat_sources"])
        coll_qvol_list.append(coll["collocation_heat_volumetric"])
        coll_bc_list.append(coll["collocation_boundary"])
        coll_bc_left_list.append(coll["bc_left_coords"])
        coll_bc_right_list.append(coll["bc_right_coords"])
        coll_ic_list.append(coll["collocation_initial"])
        coll_ictemp_list.append(coll["ic_temp_norm"])
        sensor_data_list.append(coll["sensor_data"])
        sensor_clean_list.append(coll["sensor_temp_clean"])
        sensor_noisy_list.append(coll["sensor_temp_noisy"])

    # Aggregate 1D arrays
    time_s = np.concatenate(time_s_list)
    t_norm = np.concatenate(t_norm_list)
    T_K = np.concatenate(T_K_list)
    T_norm = np.concatenate(T_norm_list)
    V = np.concatenate(V_list)
    I = np.concatenate(I_list)
    soc = np.concatenate(soc_list)
    c_rate = np.concatenate(c_rate_list)
    T_amb_K = np.concatenate(T_amb_K_list)
    T_amb_norm = np.concatenate(T_amb_norm_list)
    
    Q_tot = np.concatenate(Q_tot_list)
    Q_ohm = np.concatenate(Q_ohm_list)
    Q_rxn = np.concatenate(Q_rxn_list)
    Q_rev = np.concatenate(Q_rev_list)
    q_vol = np.concatenate(q_vol_list)
    Q_tot_norm = np.concatenate(Q_tot_norm_list)
    
    case_idx_arr = np.concatenate(case_indices)
    case_bounds_arr = np.array(case_boundaries, dtype=np.int32)
    case_names_arr = np.array(case_names, dtype=str)
    
    # 2D Tabular Feature Matrices for PINN Training
    # coords: [t*, x*, I*, T_amb*] where x* = 1.0 (casing surface for lumped cell state)
    coords_matrix = np.column_stack([
        t_norm,
        np.ones_like(t_norm),
        c_rate,
        T_amb_norm
    ]).astype(np.float32)
    
    op_cond_matrix = np.column_stack([I, T_amb_K]).astype(np.float32)
    states_matrix = np.column_stack([T_norm, T_K, V, soc]).astype(np.float32)
    heat_matrix = np.column_stack([Q_ohm, Q_rxn, Q_rev, Q_tot]).astype(np.float32)
    
    # Spatial mesh coordinate vectors
    x_m = processed_cases[0]["x_m"]
    x_norm = processed_cases[0]["x_norm"]
    
    # Aggregate collocation matrices
    coll_interior = np.vstack(coll_int_list).astype(np.float32)
    coll_heat = np.vstack(coll_heat_list).astype(np.float32)
    coll_qvol = np.concatenate(coll_qvol_list).astype(np.float32)
    coll_bc = np.vstack(coll_bc_list).astype(np.float32)
    coll_bc_left = np.vstack(coll_bc_left_list).astype(np.float32)
    coll_bc_right = np.vstack(coll_bc_right_list).astype(np.float32)
    coll_ic = np.vstack(coll_ic_list).astype(np.float32)
    coll_ictemp = np.concatenate(coll_ictemp_list).astype(np.float32)
    sensor_data = np.vstack(sensor_data_list).astype(np.float32)
    sensor_clean = np.concatenate(sensor_clean_list).astype(np.float32)
    sensor_noisy = np.concatenate(sensor_noisy_list).astype(np.float32)
    
    # Package dataset dictionary supporting both flat and hierarchical conventions
    dataset = {
        # Core Standard Matrices
        "coords": coords_matrix,
        "operating_conditions": op_cond_matrix,
        "states": states_matrix,
        "heat_sources": heat_matrix,
        
        # Collocation & Sensor Arrays
        "collocation_interior": coll_interior,
        "collocation_heat_sources": coll_heat,
        "collocation_heat_volumetric": coll_qvol,
        "collocation_boundary": coll_bc,
        "bc_left_coords": coll_bc_left,
        "bc_right_coords": coll_bc_right,
        "collocation_initial": coll_ic,
        "ic_temp_norm": coll_ictemp,
        "sensor_data": sensor_data,
        "sensor_temp_clean": sensor_clean,
        "sensor_temp_noisy": sensor_noisy,
        
        # Flat Time-Series Signals
        "time_s": time_s,
        "t_norm": t_norm,
        "temperature_K": T_K,
        "temperature_norm": T_norm,
        "voltage_V": V,
        "current_A": I,
        "soc_nominal": soc,
        "c_rate": c_rate,
        "ambient_temp_K": T_amb_K,
        "ambient_temp_norm": T_amb_norm,
        "Q_tot_W": Q_tot,
        "Q_ohm_W": Q_ohm,
        "Q_rxn_W": Q_rxn,
        "Q_rev_W": Q_rev,
        "q_tot_vol_W_m3": q_vol,
        "Q_tot_norm": Q_tot_norm,
        
        # Spatial Grid
        "x_m": x_m,
        "x_norm": x_norm,
        
        # Case Partitioning & Provenance
        "case_names": case_names_arr,
        "case_indices": case_idx_arr,
        "case_boundaries": case_bounds_arr,
        
        # Hierarchical Slash Aliases for Standard Compliance
        "coords/time_s": time_s,
        "coords/t_norm": t_norm,
        "coords/x_m": x_m,
        "coords/x_norm": x_norm,
        "operating_conditions/current_A": I,
        "operating_conditions/c_rate": c_rate,
        "operating_conditions/ambient_temp_K": T_amb_K,
        "operating_conditions/ambient_temp_norm": T_amb_norm,
        "states/temperature_K": T_K,
        "states/temperature_norm": T_norm,
        "states/voltage_V": V,
        "states/soc_nominal": soc,
        "heat_sources/Q_tot_W": Q_tot,
        "heat_sources/Q_ohm_W": Q_ohm,
        "heat_sources/Q_rxn_W": Q_rxn,
        "heat_sources/Q_rev_W": Q_rev,
        "heat_sources/q_tot_vol_W_m3": q_vol,
        "heat_sources/Q_tot_norm": Q_tot_norm,
        "collocation_grids/pde_coords": coll_interior[:, :2],
        "collocation_grids/bc_left_coords": coll_bc_left[:, :2],
        "collocation_grids/bc_right_coords": coll_bc_right[:, :2],
        "collocation_grids/ic_coords": coll_ic[:, :2],
        "sparse_sensors/sensor_coords": sensor_data[:, :2],
        "sparse_sensors/sensor_temp_clean": sensor_clean,
        "sparse_sensors/sensor_temp_noisy": sensor_noisy
    }
    
    return dataset


# ==============================================================================
# 5. AUTOMATED INTEGRITY & SCHEMA VALIDATION SUITE
# ==============================================================================

def validate_exported_datasets(output_dir: Path) -> bool:
    """
    Rigorously validates all generated .npz files:
      1. Non-emptiness and file presence.
      2. Float32 dtype assertion on all numerical feature arrays.
      3. Zero NaN and zero Inf assertion across every array.
      4. Shape consistency between coordinates, states, and heat sources.
      5. Physical range constraints (temperature in [250, 373.15 K], cutoff voltage 2.5V, etc.).
      6. Energy conservation invariant (Q_tot = Q_ohm + Q_rxn + Q_rev).
    """
    files_to_check = [
        "pinn_dataset_train.npz",
        "pinn_dataset_val.npz",
        "pinn_dataset_test.npz",
        "pinn_collocation.npz"
    ]
    
    print("\n" + "=" * 80)
    print("STARTING AUTOMATED PINN DATASET INTEGRITY & VALIDATION SUITE")
    print("=" * 80)
    
    all_passed = True
    
    for filename in files_to_check:
        filepath = output_dir / filename
        if not filepath.exists():
            print(f"FAILED: File missing: {filepath}")
            return False
            
        file_size_mb = filepath.stat().st_size / (1024 * 1024)
        print(f"\nAuditing: {filename:<26} (Size: {file_size_mb:.2f} MB)")
        
        data = np.load(filepath)
        keys = list(data.keys())
        
        # 1. Non-emptiness
        assert len(keys) > 5, f"{filename}: empty or insufficient keys ({len(keys)})"
        
        # 2. Strict Zero NaN / Inf & Float32 assertions
        checked_arrays = 0
        for k in keys:
            arr = data[k]
            if np.issubdtype(arr.dtype, np.floating):
                # Must be float32 for neural network efficiency
                assert arr.dtype == np.float32, f"{filename}:{k} is {arr.dtype}, expected float32"
                n_nan = int(np.isnan(arr).sum())
                n_inf = int(np.isinf(arr).sum())
                assert n_nan == 0, f"{filename}:{k} contains {n_nan} NaNs"
                assert n_inf == 0, f"{filename}:{k} contains {n_inf} Infs"
                checked_arrays += 1
                
        print(f"  [OK] Checked {checked_arrays} float32 arrays: 0 NaNs, 0 Infs.")
        
        # 3. Shape Invariants
        if "coords" in keys:
            n_samples = data["coords"].shape[0]
            assert data["states"].shape[0] == n_samples, f"{filename}: coords vs states shape mismatch"
            assert data["heat_sources"].shape[0] == n_samples, f"{filename}: coords vs heat_sources shape mismatch"
            assert data["operating_conditions"].shape[0] == n_samples, f"{filename}: op_cond shape mismatch"
            print(f"  [OK] Tabular shapes aligned across {n_samples:,} time samples.")
            
        if "collocation_interior" in keys:
            n_coll = data["collocation_interior"].shape[0]
            assert data["collocation_interior"].shape[1] == 4, f"{filename}: coll_interior feature dim != 4"
            assert data["collocation_boundary"].shape[1] == 4, f"{filename}: coll_bc feature dim != 4"
            assert data["collocation_initial"].shape[1] == 4, f"{filename}: coll_ic feature dim != 4"
            assert data["sensor_data"].shape[1] == 5, f"{filename}: sensor_data feature dim != 5"
            print(f"  [OK] Collocation grid shapes verified ({n_coll:,} interior points).")

        # 4. Physical Value Ranges
        if "temperature_K" in keys:
            T_k = data["temperature_K"]
            assert np.all(T_k >= 250.0) and np.all(T_k <= 373.15), f"{filename}: T_K out of range: [{T_k.min()}, {T_k.max()}]"
            T_norm = data["temperature_norm"]
            assert np.all(T_norm >= 0.0) and np.all(T_norm <= 1.25), f"{filename}: T_norm out of range: [{T_norm.min()}, {T_norm.max()}]"
            V = data["voltage_V"]
            assert np.all(V >= 2.49) and np.all(V <= 4.35), f"{filename}: voltage out of range: [{V.min()}, {V.max()}]"
            soc = data["soc_nominal"]
            assert np.all(soc >= 0.0) and np.all(soc <= 1.05), f"{filename}: SOC out of range: [{soc.min()}, {soc.max()}]"
            
            # Heat conservation: Q_tot = Q_ohm + Q_rxn + Q_rev
            Q_tot = data["Q_tot_W"]
            Q_ohm = data["Q_ohm_W"]
            Q_rxn = data["Q_rxn_W"]
            Q_rev = data["Q_rev_W"]
            heat_diff = np.max(np.abs(Q_tot - (Q_ohm + Q_rxn + Q_rev)))
            assert heat_diff < 1e-4, f"{filename}: heat conservation violated: diff = {heat_diff} W"
            assert np.all(Q_ohm >= 0), f"{filename}: negative ohmic heat"
            assert np.all(Q_rxn >= -1e-5), f"{filename}: negative reaction heat"
            print(f"  [OK] Physical bounds verified: T in [{T_k.min():.2f}, {T_k.max():.2f}] K, heat error max = {heat_diff:.2e} W.")

        # 5. Collocation Coordinate Boundedness
        if "collocation_interior" in keys:
            coll = data["collocation_interior"]
            assert np.all(coll[:, 0] >= 0.0) and np.all(coll[:, 0] <= 1.0), f"{filename}: interior t* out of [0, 1]"
            assert np.all(coll[:, 1] >= 0.0) and np.all(coll[:, 1] <= 1.0), f"{filename}: interior x* out of [0, 1]"
            bc = data["collocation_boundary"]
            assert np.all((bc[:, 1] == 0.0) | (bc[:, 1] == 1.0)), f"{filename}: boundary x* not 0 or 1"
            ic = data["collocation_initial"]
            assert np.all(ic[:, 0] == 0.0), f"{filename}: initial t* != 0"
            print(f"  [OK] Space-time boundary and initial conditions strictly conform to domain.")

    print("\n" + "=" * 80)
    print("ALL PINN DATASETS PASSED AUTOMATED INTEGRITY & VALIDATION TESTS")
    print("=" * 80)
    return True


# ==============================================================================
# 6. MAIN EXECUTION PIPELINE
# ==============================================================================

def main():
    repo_root = Path(__file__).resolve().parent
    dataset_dir = repo_root / "dataset"
    output_dir = repo_root / "pinn_dataset"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 80)
    print(f"PINN DATASET GENERATOR -- TARGET: {output_dir}")
    print("=" * 80)
    
    # 1. Ingest and Process All 12 Simulation Cases
    all_cases = TRAIN_CASES + VAL_CASES + TEST_CASES
    print(f"Ingesting {len(all_cases)} simulation cases from {dataset_dir}...")
    
    processed_case_map = {}
    for c_name in all_cases:
        case_path = dataset_dir / c_name
        case_dict = load_and_process_case(case_path)
        processed_case_map[c_name] = case_dict
        print(f"  Loaded {c_name:<12}: N_t={len(case_dict['time_s']):5d}, t_end={case_dict['t_end']:7.1f}s, E_err={case_dict['rel_energy_err']:.5f}%")
        
    # 2. Build Partitioned Datasets
    print("\nGenerating Partitioned PINN Datasets:")
    
    # Train Split: 8 cases (2,500 interior points per case -> 20,000 interior points total)
    train_cases = [processed_case_map[name] for name in TRAIN_CASES]
    train_dataset = assemble_split_dataset(
        train_cases,
        n_interior_per_case=2500,
        n_bc_per_case=250,
        n_ic_per_case=125,
        n_sensor_per_case=250,
        seed=1001
    )
    train_file = output_dir / "pinn_dataset_train.npz"
    np.savez_compressed(train_file, **train_dataset)
    print(f"  -> Saved Train: {train_file.name} ({len(train_cases)} cases, {train_dataset['coords'].shape[0]:,} samples, {train_dataset['collocation_interior'].shape[0]:,} collocation points)")
    
    # Val Split: 2 cases (2,500 interior points per case -> 5,000 interior points total)
    val_cases = [processed_case_map[name] for name in VAL_CASES]
    val_dataset = assemble_split_dataset(
        val_cases,
        n_interior_per_case=2500,
        n_bc_per_case=250,
        n_ic_per_case=125,
        n_sensor_per_case=250,
        seed=2001
    )
    val_file = output_dir / "pinn_dataset_val.npz"
    np.savez_compressed(val_file, **val_dataset)
    print(f"  -> Saved Val:   {val_file.name} ({len(val_cases)} cases, {val_dataset['coords'].shape[0]:,} samples, {val_dataset['collocation_interior'].shape[0]:,} collocation points)")

    # Test Split: 2 cases (2,500 interior points per case -> 5,000 interior points total)
    test_cases = [processed_case_map[name] for name in TEST_CASES]
    test_dataset = assemble_split_dataset(
        test_cases,
        n_interior_per_case=2500,
        n_bc_per_case=250,
        n_ic_per_case=125,
        n_sensor_per_case=250,
        seed=3001
    )
    test_file = output_dir / "pinn_dataset_test.npz"
    np.savez_compressed(test_file, **test_dataset)
    print(f"  -> Saved Test:  {test_file.name} ({len(test_cases)} cases, {test_dataset['coords'].shape[0]:,} samples, {test_dataset['collocation_interior'].shape[0]:,} collocation points)")

    # 3. Build Dedicated Master Collocation File across Training Cases
    collocation_dict = {
        "collocation_interior": train_dataset["collocation_interior"],
        "pde_coords": train_dataset["collocation_interior"][:, :2],
        "pde_heat_sources": train_dataset["collocation_heat_sources"],
        "pde_heat_volumetric": train_dataset["collocation_heat_volumetric"],
        "collocation_boundary": train_dataset["collocation_boundary"],
        "bc_left_coords": train_dataset["bc_left_coords"],
        "bc_right_coords": train_dataset["bc_right_coords"],
        "collocation_initial": train_dataset["collocation_initial"],
        "ic_temp_norm": train_dataset["ic_temp_norm"],
        "sensor_data": train_dataset["sensor_data"],
        "sensor_temp_clean": train_dataset["sensor_temp_clean"],
        "sensor_temp_noisy": train_dataset["sensor_temp_noisy"],
        "x_m": train_dataset["x_m"],
        "x_norm": train_dataset["x_norm"]
    }
    colloc_file = output_dir / "pinn_collocation.npz"
    np.savez_compressed(colloc_file, **collocation_dict)
    print(f"  -> Saved Colloc: {colloc_file.name} ({collocation_dict['collocation_interior'].shape[0]:,} interior points, {collocation_dict['collocation_boundary'].shape[0]:,} boundary points)")

    # 4. Generate Metadata Manifest
    metadata = {
        "title": "Battery Thermal Fully-Homogenized Macroscale (TFHM) PINN Dataset",
        "format_version": "1.0.0",
        "created_by": "generate_pinn_dataset.py",
        "cell_model": "LG INR21700-M50 (5.0 Ah NMC811/Si-Graphite)",
        "thermal_parameters": {
            "density_kg_m3": RHO,
            "specific_heat_J_kg_K": CP,
            "cell_volume_m3": V_CELL,
            "heat_transfer_area_m2": A_HT,
            "convective_h_W_m2_K": H_EXT,
            "thermal_mass_C_th_J_K": C_TH,
            "conductance_U_th_W_K": U_TH,
            "thermal_time_constant_s": TAU_TH,
            "contact_resistance_ohm": R_CONTACT
        },
        "normalization_constants": {
            "T_min_K": T_MIN,
            "T_max_K": T_MAX,
            "delta_T_ref_K": DELTA_T_REF,
            "Q_ref_W": Q_REF,
            "L_total_m": L_TOTAL,
            "R_cyl_m": R_CYL,
            "I_1C_A": I_1C
        },
        "partition_splits": {
            "train": {
                "count": len(TRAIN_CASES),
                "cases": TRAIN_CASES,
                "file": "pinn_dataset_train.npz",
                "total_time_samples": int(train_dataset["coords"].shape[0]),
                "interior_collocation_points": int(train_dataset["collocation_interior"].shape[0]),
                "boundary_collocation_points": int(train_dataset["collocation_boundary"].shape[0]),
                "initial_collocation_points": int(train_dataset["collocation_initial"].shape[0]),
                "sparse_sensor_points": int(train_dataset["sensor_data"].shape[0])
            },
            "validation": {
                "count": len(VAL_CASES),
                "cases": VAL_CASES,
                "file": "pinn_dataset_val.npz",
                "total_time_samples": int(val_dataset["coords"].shape[0]),
                "interior_collocation_points": int(val_dataset["collocation_interior"].shape[0]),
                "boundary_collocation_points": int(val_dataset["collocation_boundary"].shape[0]),
                "initial_collocation_points": int(val_dataset["collocation_initial"].shape[0]),
                "sparse_sensor_points": int(val_dataset["sensor_data"].shape[0])
            },
            "test": {
                "count": len(TEST_CASES),
                "cases": TEST_CASES,
                "file": "pinn_dataset_test.npz",
                "total_time_samples": int(test_dataset["coords"].shape[0]),
                "interior_collocation_points": int(test_dataset["collocation_interior"].shape[0]),
                "boundary_collocation_points": int(test_dataset["collocation_boundary"].shape[0]),
                "initial_collocation_points": int(test_dataset["collocation_initial"].shape[0]),
                "sparse_sensor_points": int(test_dataset["sensor_data"].shape[0])
            }
        },
        "file_checksums": {
            "pinn_dataset_train.npz": hashlib.sha256(train_file.read_bytes()).hexdigest(),
            "pinn_dataset_val.npz": hashlib.sha256(val_file.read_bytes()).hexdigest(),
            "pinn_dataset_test.npz": hashlib.sha256(test_file.read_bytes()).hexdigest(),
            "pinn_collocation.npz": hashlib.sha256(colloc_file.read_bytes()).hexdigest()
        }
    }
    
    meta_out = output_dir / "metadata.json"
    with open(meta_out, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  -> Saved Metadata: {meta_out.name}")

    # 5. Run Automated Validation Suite
    success = validate_exported_datasets(output_dir)
    if not success:
        print("ERROR: Dataset validation failed!")
        sys.exit(1)
        
    print("\nDataset generation and automated verification successfully completed.")


if __name__ == "__main__":
    main()

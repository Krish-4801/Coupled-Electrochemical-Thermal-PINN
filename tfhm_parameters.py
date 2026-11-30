"""Ayush et al. LG M50 parameter table for the TFHM model.

Values are transcribed from the user-provided paper. The `notes` mapping records
where the paper does not provide enough information to define a temperature law.
"""

from __future__ import annotations

import math
import numpy as np
import pybamm


PARAMETERS = {
    # Geometry and cell-level properties (Ayush et al., Table 2)
    "cell_area_m2": 0.1027,
    "negative_thickness_m": 8.52e-5,
    "separator_thickness_m": 1.20e-5,
    "positive_thickness_m": 7.56e-5,
    "cell_volume_m3": 2.40e-5,
    "heat_transfer_area_m2": 0.007,
    "contact_resistance_ohm": 0.0268,
    "capacity_Ah": 5.0,
    # Active material and electrolyte fractions
    "negative_active_fraction": 0.75,
    "positive_active_fraction": 0.665,
    "negative_electrolyte_fraction": 0.25,
    "separator_electrolyte_fraction": 0.47,
    "positive_electrolyte_fraction": 0.335,
    # Concentrations and initial stoichiometries
    "negative_cmax_mol_m3": 29583.0,
    "positive_cmax_mol_m3": 51765.0,
    "electrolyte_c0_mol_m3": 1000.0,
    "negative_theta0": 0.9758,
    "positive_theta0": 0.2700,
    # Solid conductivities (used as K_s in the printed FHM equations)
    "negative_sigma_S_m": 215.0,
    "positive_sigma_S_m": 0.847,
    # TFHM-specific calibrated values (Ayush et al., Table 3)
    "negative_Ds_ref_m2_s": 1.75e-12,
    "positive_Ds_ref_m2_s": 5.00e-11,
    "negative_k_ref_A_mol": 130.06,
    "positive_k_ref_A_mol": 547.00,
    "density_kg_m3": 2719.95,
    "heat_capacity_J_kg_K": 1093.65,
    "heat_transfer_W_m2_K": 12.15,
    # Constants and temperature references
    "F_C_mol": 96485.0,
    "R_J_mol_K": 8.314,
    "transference_number": 0.363,
    "reference_temperature_K": 296.0,
    # Activation energies (Table 2)
    "negative_E_diffusion_J_mol": 30e3,
    "positive_E_diffusion_J_mol": 15e3,
    "negative_E_conduction_J_mol": 10e3,
    "positive_E_conduction_J_mol": 10e3,
    "negative_E_reaction_J_mol": 45e3,
    "positive_E_reaction_J_mol": 30e3,
    "lower_voltage_cutoff_V": 2.5,
    "notes": {
        "electrolyte_temperature_dependence": (
            "No electrolyte-specific activation energy is reported in Ayush et al.; "
            "the printed concentration functions are used without an added T law."
        ),
        "effective_transport_closures": (
            "The paper gives no separate FHM closure multipliers for effective "
            "solid/electrolyte conductivities or electrolyte transport. Reported "
            "conductivity and concentration functions are used directly."
        ),
        "thermal_reference_temperature": (
            "296 K is transcribed from Table 2, although the paper describes the "
            "parameter tables as being at 25 C."
        ),
    },
}


def _exp(x):
    """Evaluate exp for either PyBaMM symbols or NumPy arrays / numbers."""
    if isinstance(x, pybamm.Symbol) or hasattr(x, "_domains"):
        return pybamm.exp(x)
    return np.exp(x)


def _tanh(x):
    """Evaluate tanh for either PyBaMM symbols or NumPy arrays / numbers."""
    if isinstance(x, pybamm.Symbol) or hasattr(x, "_domains"):
        return pybamm.tanh(x)
    return np.tanh(x)


def arrhenius(value_ref: float, activation_energy: float, temperature_K):
    """Return the paper's Arrhenius law, evaluated numerically or symbolically."""
    return value_ref * _exp(
        activation_energy
        / (PARAMETERS["R_J_mol_K"])
        * (1 / PARAMETERS["reference_temperature_K"] - 1 / temperature_K)
    )


def negative_ocp(theta):
    """Graphite OCP U_n(theta), Ayush et al. Table 2."""
    return (
        1.9793 * _exp(-39.3631 * theta)
        + 0.2482
        - 0.0909 * _tanh(29.8538 * (theta - 0.1234))
        - 0.04478 * _tanh(14.9159 * (theta - 0.2769))
        - 0.0205 * _tanh(30.4444 * (theta - 0.6103))
    )


def positive_ocp(theta):
    """NMC OCP U_p(theta), Ayush et al. Table 2."""
    return (
        -0.8090 * theta
        + 4.4875
        - 0.0428 * _tanh(18.5138 * (theta - 0.5542))
        - 17.7326 * _tanh(15.789 * (theta - 0.3117))
        + 17.5842 * _tanh(15.9308 * (theta - 0.3120))
    )


def negative_entropic(theta):
    """dU_n/dT(theta), V/K (paper fit is in mV/K)."""
    return 1e-3 * (
        -0.111 * theta
        + 0.02901
        + 0.3562 * _exp(-((theta - 0.08308) ** 2) / 0.004621)
    )


def positive_entropic(theta):
    """dU_p/dT(theta), V/K (paper fit is in mV/K)."""
    return 1e-3 * (
        0.04006 * _exp(-((theta - 0.2828) ** 2) / 0.0009855)
        - 0.06656 * _exp(-((theta - 0.8032) ** 2) / 0.02179)
    )


# Standard canonical aliases for downstream pipelines and diagnostics
open_circuit_potential_negative = negative_ocp
open_circuit_potential_positive = positive_ocp
entropic_coefficient_negative = negative_entropic
entropic_coefficient_positive = positive_entropic



def electrolyte_conductivity(concentration):
    """Ayush et al. electrolyte conductivity function, S/m."""
    c = concentration / 1000
    return 0.1297 * c**3 - 2.51 * c**1.5 + 3.329 * c


def electrolyte_diffusivity(concentration):
    """Ayush et al. electrolyte diffusivity function, m^2/s."""
    c = concentration / 1000
    return 8.794e-11 * c**2 - 3.972e-10 * c + 4.862e-10


def initial_voltage() -> float:
    """Evaluate initial OCV from Ayush's initial electrode stoichiometries."""
    n = PARAMETERS["negative_theta0"]
    p = PARAMETERS["positive_theta0"]
    # Evaluate the same expressions using math for a simple provenance check.
    un = (
        1.9793 * math.exp(-39.3631 * n) + 0.2482
        - 0.0909 * math.tanh(29.8538 * (n - 0.1234))
        - 0.04478 * math.tanh(14.9159 * (n - 0.2769))
        - 0.0205 * math.tanh(30.4444 * (n - 0.6103))
    )
    up = (
        -0.8090 * p + 4.4875
        - 0.0428 * math.tanh(18.5138 * (p - 0.5542))
        - 17.7326 * math.tanh(15.789 * (p - 0.3117))
        + 17.5842 * math.tanh(15.9308 * (p - 0.3120))
    )
    return up - un

import pybamm
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import math

from tfhm_parameters import (
    PARAMETERS as P,
    arrhenius,
    electrolyte_conductivity,
    electrolyte_diffusivity,
    negative_entropic,
    negative_ocp,
    positive_entropic,
    positive_ocp,
)

DOMAINS = ["negative electrode", "separator", "positive electrode"]

def _by_region(negative, separator, positive):
    return pybamm.concatenation(
        pybamm.FullBroadcast(negative, DOMAINS[0], {"secondary": "current collector"}),
        pybamm.FullBroadcast(separator, DOMAINS[1], {"secondary": "current collector"}),
        pybamm.FullBroadcast(positive, DOMAINS[2], {"secondary": "current collector"}),
    )

def build_model(resolution=1):
    model = pybamm.BaseModel("Fixed TFHM")
    F, R = P["F_C_mol"], P["R_J_mol_K"]
    tp = P["transference_number"]
    Ln, Lp = P["negative_thickness_m"], P["positive_thickness_m"]
    Tref = pybamm.Scalar(P["reference_temperature_K"])

    aux = {"secondary": "current collector"}
    cs = pybamm.Variable("Solid lithium concentration [mol.m-3]", domain=DOMAINS, auxiliary_domains=aux)
    ce = pybamm.Variable("Electrolyte concentration [mol.m-3]", domain=DOMAINS, auxiliary_domains=aux)
    log_ce = pybamm.Variable("Log electrolyte concentration [-]", domain=DOMAINS, auxiliary_domains=aux)
    phis = pybamm.Variable("Solid potential [V]", domain=DOMAINS, auxiliary_domains=aux)
    phie = pybamm.Variable("Electrolyte potential [V]", domain=DOMAINS, auxiliary_domains=aux)
    temperature = pybamm.Variable("Cell temperature [K]")
    current = pybamm.InputParameter("Applied current [A]")
    ambient = pybamm.InputParameter("Ambient temperature [K]")

    one, zero = pybamm.Scalar(1), pybamm.Scalar(0)
    mask_n = _by_region(one, zero, zero)
    mask_s = _by_region(zero, one, zero)
    mask_p = _by_region(zero, zero, one)
    active = mask_n + mask_p

    cmax = _by_region(
        pybamm.Scalar(P["negative_cmax_mol_m3"]), pybamm.Scalar(100000.0),
        pybamm.Scalar(P["positive_cmax_mol_m3"]),
    )
    eps_e = _by_region(
        pybamm.Scalar(P["negative_electrolyte_fraction"]),
        pybamm.Scalar(P["separator_electrolyte_fraction"]),
        pybamm.Scalar(P["positive_electrolyte_fraction"]),
    )
    eps_s = _by_region(
        pybamm.Scalar(P["negative_active_fraction"]), one,
        pybamm.Scalar(P["positive_active_fraction"]),
    )
    Ds = _by_region(
        arrhenius(P["negative_Ds_ref_m2_s"], P["negative_E_diffusion_J_mol"], temperature),
        pybamm.Scalar(1e-20),
        arrhenius(P["positive_Ds_ref_m2_s"], P["positive_E_diffusion_J_mol"], temperature),
    )
    Ks = _by_region(
        arrhenius(P["negative_sigma_S_m"], P["negative_E_conduction_J_mol"], temperature),
        pybamm.Scalar(1e-20),
        arrhenius(P["positive_sigma_S_m"], P["positive_E_conduction_J_mol"], temperature),
    )
    k = _by_region(
        arrhenius(P["negative_k_ref_A_mol"], P["negative_E_reaction_J_mol"], temperature),
        zero,
        arrhenius(P["positive_k_ref_A_mol"], P["positive_E_reaction_J_mol"], temperature),
    )

    theta = cs / cmax
    U_ref = mask_n * negative_ocp(theta) + mask_p * positive_ocp(theta)
    dUdT_local = mask_n * negative_entropic(theta) + mask_p * positive_entropic(theta)
    U = U_ref + dUdT_local * (temperature - Tref)
    eta = phis - phie - U
    j = active * 2 * k * pybamm.sqrt(ce * cs * (1 - theta)) * pybamm.sinh(
        F * eta / (2 * R * temperature)
    )

    De = electrolyte_diffusivity(ce)
    Ke = electrolyte_conductivity(ce)

    electrolyte_mass_flux = (
        De * pybamm.grad(ce)
        + R * temperature * tp**2 / (F**2 * Ke) * pybamm.grad(log_ce)
        + tp / (F * Ke) * pybamm.grad(phie)
    )
    dce = (j / F + pybamm.div(electrolyte_mass_flux)) / eps_e

    # Proper solid lithium conservation:
    # eps_s * d(cs)/dt = div(Ds * grad(cs)) - j / F
    solid_mass = active * (pybamm.div(Ds * pybamm.grad(cs)) - j / F) / eps_s

    x = pybamm.standard_spatial_vars
    theta0_n = pybamm.Scalar(P["negative_theta0"])
    theta0_p = pybamm.Scalar(P["positive_theta0"])
    U_n_init = negative_ocp(theta0_n) + negative_entropic(theta0_n) * (ambient - Tref)
    U_p_init = positive_ocp(theta0_p) + positive_entropic(theta0_p) * (ambient - Tref)
    U_init = U_p_init - U_n_init

    # For solid charge:
    # in electrodes: div(Ks * grad(phis)) - j = 0
    # in separator: phis is an auxiliary variable. We can define:
    # phis in separator = phie (or linear between boundary of n and p)
    # To avoid dragging phis in the positive electrode, set separator equation to:
    # phis - phie = 0 (or phis - boundary value)
    solid_charge = active * (pybamm.div(Ks * pybamm.grad(phis)) - j) + mask_s * (phis - phie)

    electrolyte_charge = (
        pybamm.div(R * temperature * tp / F * Ke * pybamm.grad(log_ce))
        + pybamm.div(Ke * pybamm.grad(phie))
        + j
    )

    theta_n_avg = pybamm.Integral(mask_n * theta, x.x) / Ln
    theta_p_avg = pybamm.Integral(mask_p * theta, x.x) / Lp
    U_n_avg = negative_ocp(theta_n_avg) + negative_entropic(theta_n_avg) * (temperature - Tref)
    U_p_avg = positive_ocp(theta_p_avg) + positive_entropic(theta_p_avg) * (temperature - Tref)
    terminal_voltage = (
        pybamm.boundary_value(phis, "right")
        - pybamm.boundary_value(phis, "left")
        - current * P["contact_resistance_ohm"]
    )
    dUdT = positive_entropic(theta_p_avg) - negative_entropic(theta_n_avg)
    heat_generation = -(
        current * (terminal_voltage - (U_p_avg - U_n_avg))
        + current * temperature * dUdT
    )

    model.rhs = {
        cs: solid_mass,
        ce: dce,
        temperature: (
            heat_generation
            - P["heat_transfer_W_m2_K"] * P["heat_transfer_area_m2"] * (temperature - ambient)
        ) / (P["density_kg_m3"] * P["heat_capacity_J_kg_K"] * P["cell_volume_m3"]),
    }
    model.algebraic = {
        phis: solid_charge,
        phie: electrolyte_charge,
        log_ce: log_ce - pybamm.log(ce),
    }

    model.boundary_conditions = {
        cs: {"left": (zero, "Neumann"), "right": (zero, "Neumann")},
        ce: {"left": (zero, "Neumann"), "right": (zero, "Neumann")},
        log_ce: {
            "left": (pybamm.log(pybamm.boundary_value(ce, "left")), "Dirichlet"),
            "right": (pybamm.log(pybamm.boundary_value(ce, "right")), "Dirichlet"),
        },
        phis: {
            "left": (zero, "Dirichlet"),
            "right": (-current / (P["cell_area_m2"] * arrhenius(
                P["positive_sigma_S_m"], P["positive_E_conduction_J_mol"], temperature
            )), "Neumann"),
        },
        phie: {"left": (zero, "Neumann"), "right": (zero, "Neumann")},
    }

    csn0 = P["negative_theta0"] * P["negative_cmax_mol_m3"]
    csp0 = P["positive_theta0"] * P["positive_cmax_mol_m3"]
    cs0 = pybamm.concatenation(
        pybamm.FullBroadcast(pybamm.Scalar(csn0), DOMAINS[0], aux),
        pybamm.FullBroadcast(pybamm.Scalar(20000.0), DOMAINS[1], aux),
        pybamm.FullBroadcast(pybamm.Scalar(csp0), DOMAINS[2], aux),
    )
    phis0 = pybamm.concatenation(
        pybamm.FullBroadcast(zero, DOMAINS[0], aux),
        pybamm.FullBroadcast(U_init * 0.5, DOMAINS[1], aux),
        pybamm.FullBroadcast(U_init, DOMAINS[2], aux),
    )
    ce0 = pybamm.FullBroadcast(pybamm.Scalar(P["electrolyte_c0_mol_m3"]), DOMAINS, aux)
    phie0 = pybamm.FullBroadcast(-U_n_init, DOMAINS, aux)

    model.initial_conditions = {
        cs: cs0,
        ce: ce0,
        phis: phis0,
        phie: phie0,
        log_ce: pybamm.FullBroadcast(pybamm.Scalar(math.log(P["electrolyte_c0_mol_m3"])), DOMAINS, aux),
        temperature: ambient,
    }

    model.variables = {
        "Terminal voltage [V]": terminal_voltage,
        "Cell temperature [K]": temperature,
        "Solid lithium concentration [mol.m-3]": cs,
        "Electrolyte concentration [mol.m-3]": ce,
        "Solid potential [V]": phis,
        "Electrolyte potential [V]": phie,
        "Intercalation current density [A.m-3]": j,
        "Negative electrode average stoichiometry [-]": theta_n_avg,
        "Positive electrode average stoichiometry [-]": theta_p_avg,
    }
    model.events.append(
        pybamm.Event("Lower voltage cut-off", terminal_voltage - P["lower_voltage_cutoff_V"])
    )
    return model

if __name__ == "__main__":
    from tfhm_model import make_geometry_and_mesh
    print("Building model...")
    model = build_model(resolution=1)
    geometry, submesh, var_pts, spatial = make_geometry_and_mesh(1)
    mesh = pybamm.Mesh(geometry, submesh, var_pts)
    pybamm.Discretisation(mesh, spatial).process_model(model)
    solver = pybamm.IDAKLUSolver(atol=1e-7, rtol=1e-5)
    print("Solving 1C 25C case...")
    sol = solver.solve(
        model,
        np.arange(0, 3600, 10),
        inputs={"Applied current [A]": 5.0, "Ambient temperature [K]": 298.15}
    )
    t = sol.t
    v = sol["Terminal voltage [V]"].entries
    T = sol["Cell temperature [K]"].entries - 273.15
    th_n = sol["Negative electrode average stoichiometry [-]"].entries
    th_p = sol["Positive electrode average stoichiometry [-]"].entries
    print(f"Solved successfully! Final time: {t[-1]:.1f}s ({t[-1]/3600:.2f}h), V_final: {v[-1]:.3f}V, T_final: {T[-1]:.2f}C")
    print(f"Stoichiometries: theta_n = {th_n[0]:.3f} -> {th_n[-1]:.3f}, theta_p = {th_p[0]:.3f} -> {th_p[-1]:.3f}")
    for idx in [0, int(len(t)*0.25), int(len(t)*0.5), int(len(t)*0.75), -1]:
        print(f"t={t[idx]:6.1f}s: V={v[idx]:.3f}V, T={T[idx]:.2f}C")

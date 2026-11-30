"""Custom one-dimensional thermal-FHM model assembled in PyBaMM."""

from __future__ import annotations

import math
import pybamm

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
    """Broadcast three region-specific expressions to the composite cell domain."""
    return pybamm.concatenation(
        pybamm.FullBroadcast(negative, DOMAINS[0], {"secondary": "current collector"}),
        pybamm.FullBroadcast(separator, DOMAINS[1], {"secondary": "current collector"}),
        pybamm.FullBroadcast(positive, DOMAINS[2], {"secondary": "current collector"}),
    )


class TFHMLithiumIonModel(pybamm.BaseModel):
    """Ayush LG M50 FHM electrochemistry plus a lumped thermal state.

    All through-thickness fields use PyBaMM's composite electrode/separator/
    electrode domain. This lets finite-volume operators conserve electrolyte
    flux across region interfaces. Solid material coefficients and reactions
    are set to zero in the separator, where no active material exists.
    """

    def __init__(self, ambient_temperature_K: float = 298.15, resolution: int = 1):
        super().__init__("Ayush LG M50 TFHM")
        self.ambient_temperature_K = float(ambient_temperature_K)
        F, R = P["F_C_mol"], P["R_J_mol_K"]
        tp = P["transference_number"]
        Ln, Lp = P["negative_thickness_m"], P["positive_thickness_m"]
        nn, ns, np_ = 71 * resolution, 10 * resolution, 63 * resolution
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

        # Region selectors and material-property fields. A unit-valued cmax in
        # the separator avoids division by zero; the kinetic multiplier there
        # is exactly zero.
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
            # As with solid conductivity, keep the inactive separator
            # coefficient strictly positive for PyBaMM's harmonic interface
            # interpolation; its concentration is an auxiliary field only.
            pybamm.Scalar(1e-20),
            arrhenius(P["positive_Ds_ref_m2_s"], P["positive_E_diffusion_J_mol"], temperature),
        )
        Ks = _by_region(
            arrhenius(P["negative_sigma_S_m"], P["negative_E_conduction_J_mol"], temperature),
            # PyBaMM's finite-volume coefficient interpolation divides by
            # neighbouring coefficients at composite-domain interfaces. A
            # zero separator solid conductivity makes that interpolation
            # singular; this tiny numerical value is suppressed by the
            # algebraic separator potential constraint below.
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
        # An algebraic log-concentration field avoids applying a nonlinear
        # unary function inside the composite-domain gradient operator.
        lap_ce = pybamm.div(pybamm.grad(ce))
        lap_log_ce = pybamm.div(pybamm.grad(log_ce))
        lap_phie = pybamm.div(pybamm.grad(phie))

        # FHM porous-electrolyte mass balance and charge balance, regionwise.
        electrolyte_mass_flux = (
            De * pybamm.grad(ce)
            + (R * temperature * tp**2 * Ke / F**2) * pybamm.grad(log_ce)
            + (tp * Ke / F) * pybamm.grad(phie)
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
        # Solid charge conservation: div(Ks * grad(phis)) - j across all domains.
        # Ks is regularized to 1e-20 S/m and j=0 in the separator, yielding a smooth
        # Laplacian transition (div(Ks * grad(phis)) = 0) with zero leakage current (~1e-15 A/m2),
        # eliminating unphysical artificial potential discontinuities.
        solid_charge = pybamm.div(Ks * pybamm.grad(phis)) - j
        electrolyte_charge = (
            pybamm.div(R * temperature * tp / F * Ke * pybamm.grad(log_ce))
            + pybamm.div(Ke * pybamm.grad(phie))
            + j
        )

        # Terminal voltage and OCPs use through-thickness electrode averages.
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
        heat_contact = current**2 * P["contact_resistance_ohm"]
        heat_rev = - current * temperature * dUdT
        heat_irrev = - current * (terminal_voltage - (U_p_avg - U_n_avg))
        heat_rxn = heat_irrev - heat_contact

        self.rhs = {
            cs: solid_mass,
            ce: dce,
            temperature: (
                heat_generation
                - P["heat_transfer_W_m2_K"] * P["heat_transfer_area_m2"] * (temperature - ambient)
            ) / (P["density_kg_m3"] * P["heat_capacity_J_kg_K"] * P["cell_volume_m3"]),
        }
        self.algebraic = {
            phis: solid_charge,
            phie: electrolyte_charge,
            log_ce: log_ce - pybamm.log(ce),
        }

        self.boundary_conditions = {
            cs: {"left": (zero, "Neumann"), "right": (zero, "Neumann")},
            ce: {"left": (zero, "Neumann"), "right": (zero, "Neumann")},
            log_ce: {
                "left": (zero, "Neumann"),
                "right": (zero, "Neumann"),
            },
            phis: {
                "left": (zero, "Dirichlet"),
                "right": (-current / (P["cell_area_m2"] * arrhenius(
                    P["positive_sigma_S_m"], P["positive_E_conduction_J_mol"], temperature
                )), "Neumann"),
            },
            phie: {"left": (zero, "Neumann"), "right": (zero, "Neumann")},
        }

        theta0_n = pybamm.Scalar(P["negative_theta0"])
        theta0_p = pybamm.Scalar(P["positive_theta0"])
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
        ce0 = _by_region(
            pybamm.Scalar(P["electrolyte_c0_mol_m3"]),
            pybamm.Scalar(P["electrolyte_c0_mol_m3"]),
            pybamm.Scalar(P["electrolyte_c0_mol_m3"]),
        )
        # With phi_s,n=0 and phi_s,p=U_p-U_n, setting phi_e=0 would leave
        # both electrodes at a nonzero Butler-Volmer overpotential. Use the
        # equivalent reference shift phi_e=-U_n(theta_n,0) so the initial
        # open-circuit state has zero reaction current.
        phie0 = _by_region(-U_n_init, -U_n_init, -U_n_init)
        self.initial_conditions = {
            cs: cs0,
            ce: ce0,
            phis: phis0,
            phie: phie0,
            log_ce: pybamm.FullBroadcast(pybamm.Scalar(math.log(P["electrolyte_c0_mol_m3"])), DOMAINS, aux),
            temperature: ambient,
        }

        self.variables = {
            "Solid lithium concentration [mol.m-3]": cs,
            "Electrolyte concentration [mol.m-3]": ce,
            "Log electrolyte concentration [-]": log_ce,
            "Solid potential [V]": phis,
            "Electrolyte potential [V]": phie,
            "Intercalation current density [A.m-3]": j,
            "Negative integrated reaction current [A]": P["cell_area_m2"] * pybamm.Integral(mask_n * j, x.x),
            "Positive integrated reaction current [A]": P["cell_area_m2"] * pybamm.Integral(mask_p * j, x.x),
            "Local equilibrium potential [V]": U,
            "Local reaction overpotential [V]": eta,
            "Local solid stoichiometry [-]": theta,
            "Negative region mask [-]": mask_n,
            "Positive region mask [-]": mask_p,
            "Cell temperature [K]": temperature,
            "Terminal voltage [V]": terminal_voltage,
            "Applied current [A]": current,
            "Heat generation [W]": heat_generation,
            "Reversible entropic heat [W]": heat_rev,
            "Irreversible heat [W]": heat_irrev,
            "Contact resistance heat [W]": heat_contact,
            "Reaction overpotential heat [W]": heat_rxn,
            "Entropic temperature derivative [V.K-1]": dUdT,
            "Negative electrode average stoichiometry [-]": theta_n_avg,
            "Positive electrode average stoichiometry [-]": theta_p_avg,
            "SOC by nominal-capacity coulomb count [-]": 1 - current * pybamm.t / (3600 * P["capacity_Ah"]),
            "Negative electrode coordinate [m]": x.x_n,
            "Separator coordinate [m]": x.x_s,
            "Positive electrode coordinate [m]": x.x_p,
        }
        self.events.append(
            pybamm.Event("Lower voltage cut-off", terminal_voltage - P["lower_voltage_cutoff_V"])
        )


def make_geometry_and_mesh(resolution: int = 1):
    """Return geometry and discretisation objects for the TFHM cell."""
    x = pybamm.standard_spatial_vars
    geometry = {
        "negative electrode": {x.x_n: {"min": 0, "max": P["negative_thickness_m"]}},
        "separator": {
            x.x_s: {
                "min": P["negative_thickness_m"],
                "max": P["negative_thickness_m"] + P["separator_thickness_m"],
            }
        },
        "positive electrode": {
            x.x_p: {
                "min": P["negative_thickness_m"] + P["separator_thickness_m"],
                "max": P["negative_thickness_m"] + P["separator_thickness_m"] + P["positive_thickness_m"],
            }
        },
        "current collector": {x.z: {"position": 1}},
    }
    submesh_types = {domain: pybamm.Uniform1DSubMesh for domain in DOMAINS}
    submesh_types["current collector"] = pybamm.SubMesh0D
    var_pts = {
        x.x_n: 71 * resolution,
        x.x_s: 10 * resolution,
        x.x_p: 63 * resolution,
        x.z: 1,
    }
    spatial_methods = {domain: pybamm.FiniteVolume() for domain in DOMAINS}
    spatial_methods["current collector"] = pybamm.ZeroDimensionalSpatialMethod()
    return geometry, submesh_types, var_pts, spatial_methods


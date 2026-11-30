# Mathematical Specification: Physics-Informed Neural Networks (PINN) for Battery Thermal Management

**Document Version**: 1.0.0  
**Target Architecture**: LG INR21700-M50 (5.0 Ah NMC811 / Si-Graphite Cylindrical Cell)  
**Coupled Modeling Baseline**: Thermal Fully-Homogenized Macroscale (TFHM) Model & COMSOL Reference  
**Author**: Milestone 3 Lead Engineer (`worker_m3`)  
**Status**: APPROVED & ACTIVE  

---

## 1. Executive Summary & Problem Scope

Automotive Battery Management Systems (BMS) require high-fidelity, real-time transient temperature estimation across demanding fast-charging and dynamic drive cycles. While full electrochemical-thermal models (e.g., Newman P2D or Thermal Fully-Homogenized Macroscale TFHM) capture detailed physical phenomena, their stiff Differential-Algebraic Equations (DAEs) require seconds to minutes of CPU time per discharge cycle, making them unsuitable for onboard edge microcontrollers (typical cycle budget: $< 10\,\text{ms}$). Conversely, purely empirical equivalent circuit models (ECMs) or black-box neural networks lack physical guarantees, extrapolate poorly outside test conditions, and risk violating fundamental conservation laws.

Physics-Informed Neural Networks (PINNs) bridge this gap by embedding the governing thermal conservation laws directly into the loss function via automatic differentiation. This specification establishes the comprehensive mathematical foundation, non-dimensionalized residual formulations, boundary/initial condition operators, adaptive loss weighting algorithms, and space-time collocation architectures required to train PINNs for automotive battery thermal digital twins.

```
+---------------------------------------------------------------------------------------------------+
|                                      PINN INPUT FEATURES                                          |
|   Coordinates: (t*, x*) in [0,1]^2   |   Operating Conditions: Current I*, Ambient Temp T_amb*     |
+---------------------------------------------------------------------------------------------------+
                                                  │
                                                  ▼
                        +───────────────────────────────────────────────────+
                        |      DEEP NEURAL NETWORK: T_PINN*(t*, x*; theta)  |
                        |      (MLP with Modified Tanh / Fourier Features)  |
                        +───────────────────────────────────────────────────+
                                                  │
                                                  ▼
                         AUTOMATIC DIFFERENTIATION ENGINE (Backpropagation)
                        dT*/dt*,   dT*/dx*,   d^2T*/dx^2,   dT*/dr*,   d^2T*/dr^2
                                                  │
             ┌─────────────────────────┬──────────┴──────────────┬─────────────────────────┐
             ▼                         ▼                         ▼                         ▼
   +───────────────────+     +───────────────────+     +───────────────────+     +───────────────────+
   |   PDE / ODE LOSS  |     |   BOUNDARY LOSS   |     |   INITIAL LOSS    |     |    DATA LOSS      |
   | R_pde(t*, x*) = 0 |     | R_bc,0 = 0        |     | R_ic(x*) = 0      |     | (Huber / MSE)     |
   | R_ode(t*) = 0     |     | R_bc,1 = 0        |     | at t* = 0         |     | Sparse Sensors    |
   +───────────────────+     +───────────────────+     +───────────────────+     +───────────────────+
             │                         │                         │                         │
             └─────────────────────────┼─────────────────────────┼─────────────────────────┘
                                       ▼
                       +─────────────────────────────────────────+
                       |   ADAPTIVE LOSS BALANCING OPTIMIZER     |
                       |   (GradNorm / LR Annealing / SAPINN)    |
                       +─────────────────────────────────────────+
```

---

## 2. Dimensionless Coordinate & State Normalization

Direct optimization of neural networks on unscaled physical quantities induces ill-conditioned Hessians and severe gradient pathologies due to vast disparities in physical magnitudes:
- Physical time: $t \in [0, 33160\,\text{s}]$ ($\sim 10^4\,\text{s}$)
- Microscopic cell thickness: $L = 1.728 \times 10^{-4}\,\text{m}$ ($\sim 10^{-4}\,\text{m}$)
- Macro radial dimension: $R_{cyl} = 0.0105\,\text{m}$ ($\sim 10^{-2}\,\text{m}$)
- Thermodynamic temperature: $T \in [273.15, 333.0\,\text{K}]$ ($\sim 10^2\,\text{K}$)
- Volumetric heat source: $\dot{q}_{vol} \in [-10^3, 2 \times 10^5\,\text{W/m}^3]$ ($\sim 10^5\,\text{W/m}^3$)

To ensure optimal gradient flow through activation functions, all space-time coordinates, operating parameters, and state fields are mapped to dimensionless intervals $[0, 1]$.

### 2.1 Normalization Scales & Transformation Equations

| Physical Variable | Symbol | SI Units | Reference Scale | Dimensionless Variable | Definition & Range |
|---|---|---|---|---|---|
| **Time** | $t$ | $\text{s}$ | $t_{ref} = \tau_{th} = 839.41\,\text{s}$ or $t_{end}$ | $t^*$ | $t^* = \frac{t}{t_{ref}} \in [0, 1]$ |
| **Spatial Coordinate** | $x$ | $\text{m}$ | $L = 1.728 \times 10^{-4}\,\text{m}$ | $x^*$ | $x^* = \frac{x}{L} \in [0, 1]$ |
| **Radial Coordinate** | $r$ | $\text{m}$ | $R_{cyl} = 0.0105\,\text{m}$ | $r^*$ | $r^* = \frac{r}{R_{cyl}} \in [0, 1]$ |
| **Temperature** | $T$ | $\text{K}$ | $T_{min}=270.0\,\text{K}, T_{max}=325.0\,\text{K}$ | $T^*$ | $T^* = \frac{T - T_{min}}{T_{max} - T_{min}} \in [0.05, 1.15]$ (nominal $[0, 1]$) |
| **Ambient Temperature** | $T_{amb}$ | $\text{K}$ | $\Delta T_{ref} = T_{max} - T_{min} = 55.0\,\text{K}$ | $T_{amb}^*$ | $T_{amb}^* = \frac{T_{amb} - T_{min}}{\Delta T_{ref}} \in [0.057, 0.512]$ |
| **Applied Current** | $I$ | $\text{A}$ | $I_{1C} = 5.0\,\text{A}$ (1.0 C-rate) | $I^*$ | $I^* = \frac{I}{I_{1C}} \in [0.1, 2.0]$ |
| **Total Heat Generation** | $\dot{Q}_{tot}$ | $\text{W}$ | $Q_{ref} = 5.0\,\text{W}$ | $Q^*$ | $Q^* = \frac{\dot{Q}_{tot}}{Q_{ref}} \in [-0.01, 1.2]$ |
| **Volumetric Heat Source** | $\dot{q}_{vol}$ | $\text{W/m}^3$ | $q_{ref} = \frac{Q_{ref}}{V_{cell}} = 2.083 \times 10^5\,\text{W/m}^3$ | $\dot{q}^*$ | $\dot{q}^* = \frac{\dot{q}_{vol}}{q_{ref}}$ |

### 2.2 Global Temperature Bounds Rationale

A fixed global reference temperature window:
$$T_{min} = 270.0\,\text{K} \quad (-3.15^\circ\text{C}), \quad T_{max} = 325.0\,\text{K} \quad (51.85^\circ\text{C}), \quad \Delta T_{ref} = 55.0\,\text{K}$$
is strictly required rather than per-case normalization $\Delta T_{case} = T_{max,case} - T_{min,case}$. In gentle discharge scenarios (such as $0.1\text{C}$ at $25^\circ\text{C}$), the temperature rise across the entire discharge is merely $\Delta T \approx 0.57\,\text{K}$. Normalizing by $\Delta T_{case}$ would amplify numerical noise by $1 / 0.57 \approx 1.75\times$ and cause catastrophic division-by-zero or gradient explosion when testing constant-temperature relaxation regimes. The global scale $\Delta T_{ref} = 55.0\,\text{K}$ spans the entire automotive operational envelope while guaranteeing well-behaved derivatives across all C-rates.

---

## 3. Governing Thermal Differential Equations & PINN Residual Formulations

Depending on the automotive modeling hierarchy (lumped cell-level pack state vs. detailed through-thickness / radial thermal gradient modeling), three complementary thermal differential equations are formulated.

### 3.1 Formulation A: 0D Lumped Thermal ODE Residual ($\mathcal{R}_{ode}$)

#### Physical Conservation Law
For an automotive cylindrical cell operating in a moderate Biot number regime ($Bi < 0.1$ across the microscopic electrode layers), the cell temperature is governed by the 0D lumped thermal capacitance energy balance:
$$C_{th} \frac{dT(t)}{dt} = \dot{Q}_{tot}(t) - h A_{ht} \left( T(t) - T_{amb} \right)$$
where:
- Cell effective thermal heat capacity: $C_{th} = \rho C_p V_{cell} = 2719.95 \times 1093.65 \times 2.40 \times 10^{-5} = 71.3917\,\text{J/K}$
- Convective heat transfer conductance: $U_{th} = h A_{ht} = 12.15 \times 0.007 = 0.08505\,\text{W/K}$
- Characteristic thermal relaxation time constant: $\tau_{th} = \frac{C_{th}}{U_{th}} = \frac{71.3917}{0.08505} = 839.408\,\text{s} \approx 14.0\,\text{min}$
- Total heat generation: $\dot{Q}_{tot}(t) = Q_{ohm}(t) + Q_{rxn}(t) + Q_{rev}(t)$

#### Non-Dimensional Transformation
Using the chain rule with $T(t) = T_{min} + \Delta T_{ref} T^*(t^*)$ and $t = t_{ref} t^*$:
$$\frac{dT}{dt} = \frac{\Delta T_{ref}}{t_{ref}} \frac{dT^*}{dt^*}$$
Substituting into the physical ODE:
$$C_{th} \frac{\Delta T_{ref}}{t_{ref}} \frac{dT^*}{dt^*} = \dot{Q}_{tot}(t_{ref} t^*) - U_{th} \Delta T_{ref} \left( T^*(t^*) - T_{amb}^* \right)$$
Dividing both sides by $\frac{C_{th} \Delta T_{ref}}{t_{ref}}$:
$$\frac{dT^*}{dt^*} = \frac{t_{ref} \dot{Q}_{tot}(t_{ref} t^*)}{C_{th} \Delta T_{ref}} - \left( \frac{t_{ref}}{\tau_{th}} \right) \left( T^*(t^*) - T_{amb}^* \right)$$

#### Dimensionless ODE Residual
$$\mathcal{R}_{ode}(t^*) \equiv \frac{dT^*}{dt^*} + \left( \frac{t_{ref}}{\tau_{th}} \right) \left( T^*(t^*) - T_{amb}^* \right) - \frac{t_{ref} \dot{Q}_{tot}(t)}{C_{th} \Delta T_{ref}} = 0$$

**Canonical Form (with $t_{ref} = \tau_{th}$)**:
When time is normalized by the thermal time constant $\tau_{th}$:
$$\mathcal{R}_{ode}(t^*) = \frac{dT^*}{dt^*} + \left( T^*(t^*) - T_{amb}^* \right) - \frac{\dot{Q}_{tot}(t)}{U_{th} \Delta T_{ref}} = 0$$

**Unit Interval Form (with $t_{ref} = t_{end}$)**:
When time is scaled to $t^* \in [0, 1]$ via $t_{ref} = t_{end}$:
$$\mathcal{R}_{ode}(t^*) = \frac{dT^*}{dt^*} + \left( \frac{t_{end}}{\tau_{th}} \right) \left( T^*(t^*) - T_{amb}^* \right) - \frac{t_{end} \dot{Q}_{tot}(t^*)}{C_{th} \Delta T_{ref}} = 0$$

#### Neural Network Loss Term
Over $N_{ode}$ temporal collocation points $\{t_i^*\}_{i=1}^{N_{ode}}$:
$$\mathcal{L}_{ode}(\boldsymbol{\theta}) = \frac{1}{N_{ode}} \sum_{i=1}^{N_{ode}} \left| \mathcal{R}_{ode}(t_i^*) \right|^2$$

---

### 3.2 Formulation B: 1D Distributed Through-Thickness Thermal PDE Residual ($\mathcal{R}_{pde}$)

#### Physical Conservation Law
Across the composite micro-sandwich $x \in [0, L]$ ($L = 172.8\,\mu\text{m}$ comprising anode, separator, and cathode):
$$\rho C_p \frac{\partial T(t, x)}{\partial t} = \frac{\partial}{\partial x} \left( k_{th}(x) \frac{\partial T(t, x)}{\partial x} \right) + \dot{q}_{vol}(t, x)$$
where:
- Average density: $\rho = 2719.95\,\text{kg/m}^3$
- Specific heat capacity: $C_p = 1093.65\,\text{J/(kg}\cdot\text{K)}$
- Effective thermal conductivity: $k_{th} \approx 1.04\,\text{W/(m}\cdot\text{K)}$
- Thermal diffusivity: $\alpha_{th} = \frac{k_{th}}{\rho C_p} = \frac{1.04}{2719.95 \times 1093.65} \approx 3.496 \times 10^{-7}\,\text{m}^2/\text{s}$

#### Non-Dimensional Transformation
Using $t = t_{ref} t^*$, $x = L x^*$, and $T = T_{min} + \Delta T_{ref} T^*$:
$$\frac{\partial T}{\partial t} = \frac{\Delta T_{ref}}{t_{ref}} \frac{\partial T^*}{\partial t^*}, \quad \frac{\partial^2 T}{\partial x^2} = \frac{\Delta T_{ref}}{L^2} \frac{\partial^2 T^*}{\partial (x^*)^2}$$
Substituting into the conduction PDE and dividing by $\frac{\rho C_p \Delta T_{ref}}{t_{ref}}$:
$$\frac{\partial T^*}{\partial t^*} = \left( \frac{\alpha_{th} t_{ref}}{L^2} \right) \frac{\partial^2 T^*}{\partial (x^*)^2} + \frac{t_{ref}}{\rho C_p \Delta T_{ref}} \dot{q}_{vol}(t, x)$$

#### Dimensionless Numbers
- **Thermal Fourier Number**:
  $$Fo \equiv \frac{\alpha_{th} t_{ref}}{L^2} = \frac{k_{th} t_{ref}}{\rho C_p L^2}$$
  For $L = 1.728 \times 10^{-4}\,\text{m}$ and $t_{ref} = \tau_{th} = 839.41\,\text{s}$:
  $$Fo = \frac{3.496 \times 10^{-7} \times 839.41}{(1.728 \times 10^{-4})^2} \approx 9.82 \times 10^3$$
  *(Note: The large Fourier number over the microscopic $172.8\,\mu\text{m}$ sandwich confirms that thermal equilibrium across the layer occurs virtually instantaneously within $\tau_{diff} \approx L^2 / \alpha_{th} \approx 85\,\text{ms}$, verifying the physical validity of the lumped formulation).*
- **Dimensionless Volumetric Heat Source**:
  $$\dot{q}^*(t^*, x^*) \equiv \frac{t_{ref}}{\rho C_p \Delta T_{ref}} \dot{q}_{vol}(t_{ref} t^*, L x^*)$$

#### Dimensionless PDE Residual
$$\mathcal{R}_{pde}(t^*, x^*) \equiv \frac{\partial T^*}{\partial t^*} - Fo \frac{\partial^2 T^*}{\partial (x^*)^2} - \dot{q}^*(t^*, x^*) = 0$$

#### Neural Network Loss Term
Over $N_{pde}$ spatio-temporal interior collocation points $\{(t_i^*, x_i^*)\}_{i=1}^{N_{pde}}$:
$$\mathcal{L}_{pde}(\boldsymbol{\theta}) = \frac{1}{N_{pde}} \sum_{i=1}^{N_{pde}} \left| \mathcal{R}_{pde}(t_i^*, x_i^*) \right|^2$$

---

### 3.3 Formulation C: Cylindrical / Radial 21700 Jelly-Roll PDE Residual ($\mathcal{R}_{radial}$)

#### Physical Conservation Law
In an automotive 21700 cylindrical cell, radial thermal gradients between the cell core ($r = 0$) and the outer casing ($r = R_{cyl} = 0.0105\,\text{m}$) dominate during fast charging. In cylindrical coordinates with azimuthal symmetry:
$$\rho C_p \frac{\partial T(t, r)}{\partial t} = \frac{1}{r} \frac{\partial}{\partial r} \left( k_r r \frac{\partial T(t, r)}{\partial r} \right) + \dot{q}_{vol}(t)$$
Expanding the radial derivative:
$$\rho C_p \frac{\partial T}{\partial t} = k_r \left( \frac{\partial^2 T}{\partial r^2} + \frac{1}{r} \frac{\partial T}{\partial r} \right) + \dot{q}_{vol}(t)$$
where $k_r \approx 0.85 - 1.15\,\text{W/(m}\cdot\text{K)}$ is the cross-plane radial thermal conductivity of the wound jelly-roll.

#### Non-Dimensional Transformation
Using $r^* = \frac{r}{R_{cyl}}$ and radial Fourier number $Fo_r \equiv \frac{k_r t_{ref}}{\rho C_p R_{cyl}^2}$:
$$\mathcal{R}_{radial}(t^*, r^*) \equiv \frac{\partial T^*}{\partial t^*} - Fo_r \left( \frac{\partial^2 T^*}{\partial (r^*)^2} + \frac{1}{r^*} \frac{\partial T^*}{\partial r^*} \right) - \dot{q}^*(t^*) = 0 \quad (\text{for } r^* > 0)$$

#### Centerline Singularity Regularization ($r^* \to 0$)
At the cell axis ($r^* = 0$), the geometric term $\frac{1}{r^*} \frac{\partial T^*}{\partial r^*}$ evaluates to the indeterminate form $0/0$. By radial symmetry of the cylinder, the centerline temperature gradient must vanish:
$$\left. \frac{\partial T^*}{\partial r^*} \right|_{r^*=0} = 0$$
Applying L'Hôpital's rule:
$$\lim_{r^* \to 0} \frac{1}{r^*} \frac{\partial T^*}{\partial r^*} = \lim_{r^* \to 0} \frac{\frac{\partial}{\partial r^*} \left( \frac{\partial T^*}{\partial r^*} \right)}{\frac{\partial}{\partial r^*} (r^*)} = \left. \frac{\partial^2 T^*}{\partial (r^*)^2} \right|_{r^*=0}$$
Substituting this limit into the radial Laplacian yields the **exact regularized centerline PDE residual**:
$$\mathbf{\mathcal{R}_{radial}(t^*, 0) = \frac{\partial T^*}{\partial t^*} - 2 Fo_r \left. \frac{\partial^2 T^*}{\partial (r^*)^2} \right|_{r^*=0} - \dot{q}^*(t^*) = 0}$$

This regularization prevents numerical NaN errors during automatic differentiation at $r^* = 0$ while enforcing true cylindrical symmetry.

---

## 4. Boundary Condition Residual Formulations ($\mathcal{R}_{bc}$)

Thermal boundary conditions model the convective and conductive heat transfer between the cell surfaces and the thermal management system (liquid cooling jacket, bottom cold-plate, or ambient air).

### 4.1 Convective Robin Boundary Conditions

Convective heat flux follows Newton's Law of Cooling:
$$- k_{th} \left. \frac{\partial T}{\partial \mathbf{n}} \right|_{\partial \Omega} = h_{ext} \left( T_{surface} - T_{amb} \right)$$
where $\mathbf{n}$ is the outward surface unit normal and $h_{ext}$ is the convective heat transfer coefficient.

#### 1. Negative Surface / Tab Boundary ($x^* = 0$)
Outward normal points in the $-x$ direction ($\mathbf{n} = -\mathbf{e}_x$):
$$k_{th} \left. \frac{\partial T}{\partial x} \right|_{x=0} = h_0 \left( T(t, 0) - T_{amb,0} \right)$$
Non-dimensionalizing:
$$\frac{k_{th} \Delta T_{ref}}{L} \left. \frac{\partial T^*}{\partial x^*} \right|_{x^*=0} = h_0 \Delta T_{ref} \left( T^*(t^*, 0) - T_{amb,0}^* \right)$$
Dividing by $\frac{k_{th} \Delta T_{ref}}{L}$ defines the left-boundary Biot number $Bi_0 \equiv \frac{h_0 L}{k_{th}}$:
$$\mathcal{R}_{bc,0}(t^*) \equiv \left. \frac{\partial T^*}{\partial x^*} \right|_{x^*=0} - Bi_0 \left( T^*(t^*, 0) - T_{amb,0}^* \right) = 0$$

- **Adiabatic Limit ($h_0 \to 0$, insulated end)**: $Bi_0 = 0 \implies \left. \frac{\partial T^*}{\partial x^*} \right|_{x^*=0} = 0$ (Neumann BC).
- **Isothermal Limit ($h_0 \to \infty$, infinite heat sink)**: $T^*(t^*, 0) = T_{amb,0}^*$ (Dirichlet BC).

#### 2. Positive Surface / Tab Boundary ($x^* = 1$)
Outward normal points in the $+x$ direction ($\mathbf{n} = +\mathbf{e}_x$):
$$- k_{th} \left. \frac{\partial T}{\partial x} \right|_{x=L} = h_L \left( T(t, L) - T_{amb,L} \right)$$
Non-dimensionalizing with $Bi_L \equiv \frac{h_L L}{k_{th}}$:
$$\mathcal{R}_{bc,1}(t^*) \equiv \left. \frac{\partial T^*}{\partial x^*} \right|_{x^*=1} + Bi_L \left( T^*(t^*, 1) - T_{amb,L}^* \right) = 0$$

#### 3. Cylindrical Casing Boundary ($r^* = 1$)
For radial heat transfer to casing cooling fluid ($Bi_r \equiv \frac{h R_{cyl}}{k_r}$):
$$\mathcal{R}_{bc,cyl}(t^*) \equiv \left. \frac{\partial T^*}{\partial r^*} \right|_{r^*=1} + Bi_r \left( T^*(t^*, 1) - T_{amb}^* \right) = 0$$

### 4.2 Boundary Loss Functional
Over $N_{bc}$ boundary collocation points:
$$\mathcal{L}_{bc}(\boldsymbol{\theta}) = \frac{1}{N_{bc}} \sum_{i=1}^{N_{bc}/2} \left| \mathcal{R}_{bc,0}(t_i^*) \right|^2 + \frac{1}{N_{bc}} \sum_{j=1}^{N_{bc}/2} \left| \mathcal{R}_{bc,1}(t_j^*) \right|^2$$

---

## 5. Initial Condition Residual Formulations ($\mathcal{R}_{ic}$)

At start of vehicle operation ($t^* = 0$), the cell is in thermal equilibrium with its environment or has a known initial temperature field $T_{init}(x)$:
$$T(0, x) = T_{init}(x)$$

### 5.1 Dimensionless Initial Residual
$$T^*(0, x^*) = T_{init}^*(x^*) \equiv \frac{T_{init}(L x^*) - T_{min}}{\Delta T_{ref}}$$
$$\mathcal{R}_{ic}(x^*) \equiv T_{PINN}^*(0, x^*) - T_{init}^*(x^*) = 0$$

For uniform ambient soaking prior to drive cycle start:
$$T_{init}^*(x^*) = T_{amb}^* = \frac{T_{amb} - T_{min}}{\Delta T_{ref}}$$

### 5.2 Initial Loss Functional
Over $N_{ic}$ initial spatial collocation points $\{x_k^*\}_{k=1}^{N_{ic}}$:
$$\mathcal{L}_{ic}(\boldsymbol{\theta}) = \frac{1}{N_{ic}} \sum_{k=1}^{N_{ic}} \left| T_{PINN}^*(0, x_k^*) - T_{init}^*(x_k^*) \right|^2$$

---

## 6. Sparse Sensor Measurement Data Loss ($\mathcal{L}_{data}$)

Automotive battery packs are instrumented with sparse Negative Temperature Coefficient (NTC) thermistors or thermocouples located at module busbars and casing surfaces.

### 6.1 Mean Squared Error (MSE) Loss
Given $N_{data}$ sensor readings $\{(t_k^*, x_k^*, T_{meas,k}^*)\}_{k=1}^{N_{data}}$:
$$\mathcal{L}_{data,MSE}(\boldsymbol{\theta}) = \frac{1}{N_{data}} \sum_{k=1}^{N_{data}} \left( T_{PINN}^*(t_k^*, x_k^*) - T_{meas,k}^* \right)^2$$

### 6.2 Huber Robust Loss Formulation
In automotive operational environments, sensor signals suffer from electromagnetic interference (EMI) from inverter switching, CAN bus dropouts, and analog-to-digital converter (ADC) quantization noise. The Huber loss smoothly transitions from quadratic error for small residuals to linear penalty for outliers, preventing spurious spikes from destabilizing network training:

$$\mathcal{L}_{data,Huber}(\boldsymbol{\theta}) = \frac{1}{N_{data}} \sum_{k=1}^{N_{data}} \ell_\delta \left( T_{PINN}^*(t_k^*, x_k^*) - T_{meas,k}^* \right)$$
where the thresholded Huber kernel is defined by:
$$\ell_\delta(e) = \begin{cases} \frac{1}{2} e^2, & |e| \le \delta \\ \delta \left( |e| - \frac{1}{2} \delta \right), & |e| > \delta \end{cases}$$
The dimensionless transition threshold is set to:
$$\delta = \frac{\Delta T_{threshold}}{\Delta T_{ref}} = \frac{0.55\,\text{K}}{55.0\,\text{K}} = 0.010$$
corresponding to a physical temperature threshold of $0.55\,\text{K}$.

---

## 7. Composite Loss Functional & Adaptive Weighting Strategies

The total PINN training objective combines the physics residual, boundary conditions, initial condition, and sparse data observations:
$$\mathcal{L}_{total}(\boldsymbol{\theta}) = \lambda_{pde} \mathcal{L}_{pde}(\boldsymbol{\theta}) + \lambda_{bc} \mathcal{L}_{bc}(\boldsymbol{\theta}) + \lambda_{ic} \mathcal{L}_{ic}(\boldsymbol{\theta}) + \lambda_{data} \mathcal{L}_{data}(\boldsymbol{\theta})$$

Because second-order differential operators ($\frac{\partial^2 T^*}{\partial (x^*)^2}$) exhibit vastly different spectral and gradient properties than zero-order data losses, static weights often lead to gradient vanishing or physics dominance. Four loss balancing algorithms are formulated below.

### 7.1 Strategy 1: Static Baseline Empirical Weighting
Provides a stable, battle-tested starting point:
$$\lambda_{data} = 1.0, \quad \lambda_{ic} = 20.0, \quad \lambda_{bc} = 10.0, \quad \lambda_{pde} = 1.0$$
*Rationale*: High initial and boundary weights enforce rigorous anchoring to known physical constraints during early epochs before refining the interior PDE residual.

### 7.2 Strategy 2: GradNorm Dynamic Gradient Balancing (Wang et al., 2021)
GradNorm dynamically reweights loss terms such that all objectives train at balanced gradient magnitudes.

1. Compute backpropagated Euclidean gradient norms for each loss component with respect to shared network weights $\boldsymbol{\theta}$ (specifically the final hidden layer $\boldsymbol{\theta}_{last}$):
   $$G_k(m) = \left\| \nabla_{\boldsymbol{\theta}_{last}} \left( \lambda_k(m) \mathcal{L}_k(m) \right) \right\|_2, \quad k \in \{pde, bc, ic, data\}$$
2. Compute the mean gradient norm across all active terms:
   $$\bar{G}(m) = \frac{1}{K} \sum_{k=1}^K G_k(m)$$
3. Compute the relative training inverse rate $\hat{\lambda}_k(m) = \frac{\bar{G}(m)}{G_k(m) + \epsilon}$
4. Update weights via an Exponential Moving Average (EMA) with momentum $\beta = 0.1$:
   $$\lambda_k(m+1) = (1 - \beta) \lambda_k(m) + \beta \hat{\lambda}_k(m)$$
5. Renormalize weights such that $\sum_k \lambda_k(m+1) = K$.

### 7.3 Strategy 3: Learning Rate Annealing (Wang, Teng, Perdikaris)
Learning Rate Annealing adaptively scales the PDE loss weight using the ratio of maximum gradient norm of data loss to mean gradient norm of physics loss:

$$\hat{\lambda}_{pde}(m) = \frac{\max_{\boldsymbol{\theta}} \left\| \nabla_{\boldsymbol{\theta}} \mathcal{L}_{data} \right\|}{\overline{\left\| \nabla_{\boldsymbol{\theta}} \mathcal{L}_{pde} \right\|} + \epsilon}$$
$$\lambda_{pde}(m+1) = (1 - \alpha) \lambda_{pde}(m) + \alpha \hat{\lambda}_{pde}(m) \quad (\alpha = 0.1)$$

This guarantees that the physics regularization never overwhelms sensor measurements during parameter identification.

### 7.4 Strategy 4: Self-Adaptive PINN (SAPINN) Pointwise Residual Weighting
SAPINN assigns a trainable non-negative weight $w_i \in \mathbb{R}$ to each collocation point $i$:
$$\mathcal{L}_{pde,SAPINN}(\boldsymbol{\theta}, \mathbf{w}) = \frac{1}{N_{pde}} \sum_{i=1}^{N_{pde}} \sigma_s(w_i) \left| \mathcal{R}_{pde}(t_i^*, x_i^*) \right|^2$$
where $\sigma_s(w) = 2 \cdot \text{sigmoid}(w)$ maps weights to $(0, 2)$ with initial value $w_{i,0} = 0 \implies \sigma_s(0) = 1.0$.

- Network weights $\boldsymbol{\theta}$ are updated via **gradient descent**: $\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} - \eta_\theta \nabla_{\boldsymbol{\theta}} \mathcal{L}$
- Mask weights $\mathbf{w}$ are updated via **gradient ascent**: $\mathbf{w} \leftarrow \mathbf{w} + \eta_w \nabla_{\mathbf{w}} \mathcal{L}$

This min-max adversarial formulation automatically concentrates learning capacity on sharp-gradient spatio-temporal domains (such as the end-of-discharge knee and near phase-transition boundaries).

---

## 8. Space-Time Collocation Sampling Strategy

Standard uniform grid sampling fails to capture high-curvature thermal transients occurring at the end of battery discharge. A hybrid Latin Hypercube + Residual-Adaptive Density (RAD) sampling strategy is specified.

```
Time t*
  ▲
1.0 ┼─────────────────────────────────────────────────────────────┤
    │  *    *      *   *     *  *   *  *  *  *  *  *  *  *  *  *  │  30% points concentrated in
    │    *    *   *   *    *   *  *   *  *  *  *  *  *  *  *  *   │  discharge knee t* in [0.85, 1.0]
0.85┼─────────────────────────────────────────────────────────────┤
    │   *       *         *           *         *        *        │
    │        *         *         *         *         *            │  70% points sampled via
    │   *         *          *         *             *        *   │  Latin Hypercube Sampling
    │        *         *         *          *        *            │  across t* in (0, 0.85)
0.0 ┼─────────────────────────────────────────────────────────────┤
    0.0 (x* = 0, Anode)         Separator         1.0 (x* = 1, Cathode) ► Space x*
```

### 8.1 Collocation Point Distribution

| Grid Type | Notation | Point Count ($N$) | Coordinate Domain | Sampling Method | Target Evaluated |
|---|---|---|---|---|---|
| **Interior PDE** | $\mathcal{C}_{pde}$ | $20,000$ | $(t^*, x^*) \in (0, 1) \times (0, 1)$ | $70\%$ Latin Hypercube ($t^* < 0.85$); $30\%$ RAD focus ($t^* \ge 0.85$) | $\mathcal{R}_{pde}(t^*, x^*) = 0$ |
| **0D Lumped ODE** | $\mathcal{C}_{ode}$ | $5,000$ | $t^* \in (0, 1)$ | Stratified 1D LHS with end-of-discharge clustering | $\mathcal{R}_{ode}(t^*) = 0$ |
| **Left Boundary** | $\mathcal{C}_{bc,0}$ | $1,000$ | $(t^*, 0)$ with $t^* \in [0, 1]$ | Sobol low-discrepancy sequence | $\mathcal{R}_{bc,0}(t^*) = 0$ |
| **Right Boundary** | $\mathcal{C}_{bc,1}$ | $1,000$ | $(t^*, 1)$ with $t^* \in [0, 1]$ | Sobol low-discrepancy sequence | $\mathcal{R}_{bc,1}(t^*) = 0$ |
| **Initial Slice** | $\mathcal{C}_{ic}$ | $1,000$ | $(0, x^*)$ with $x^* \in [0, 1]$ | Uniform equidistant spatial grid | $T^*(0, x^*) = T_{amb}^*$ |
| **Sparse Sensor** | $\mathcal{C}_{data}$ | $100 - 300$ | $(t_s^*, 1.0)$ casing surface | Uniform $1\,\text{Hz}$ / $0.1\,\text{Hz}$ sampling | Huber loss vs $T_{meas}^*$ |

---

## 9. Neural Network Architecture Specification

To prevent high-frequency spectral bias (where standard MLPs fail to learn rapid heat spikes), a Fourier-Feature embedded Multi-Layer Perceptron (FF-MLP) is recommended.

### 9.1 Network Topology & Layer Dimensions

1. **Input Layer**: Dimension $D_{in} = 4$ for spatio-temporal modeling:
   $$\mathbf{z} = \begin{bmatrix} t^* & x^* & I^* & T_{amb}^* \end{bmatrix}^T$$
   (or $D_{in} = 3$ for lumped modeling: $\mathbf{z} = [t^*, I^*, T_{amb}^*]^T$).
2. **Random Fourier Feature (RFF) Embedding**:
   $$\gamma(\mathbf{z}) = \begin{bmatrix} \cos(2\pi \mathbf{B} \mathbf{z}) \\ \sin(2\pi \mathbf{B} \mathbf{z}) \end{bmatrix} \in \mathbb{R}^{2 M_{features}} \quad (M_{features} = 64)$$
   where $\mathbf{B} \sim \mathcal{N}(0, \sigma_B^2)$ with scale $\sigma_B = 1.5$.
3. **Hidden Layers**:
   - Depth: 4 hidden layers
   - Width: 128 neurons per layer
   - Non-linear Activation: Modified hyperbolic tangent $\psi(z) = \tanh(z) + 0.1 z$ or Swish / SiLU $z \cdot \sigma(z)$ (providing smooth second derivatives for automatic differentiation).
4. **Output Layer**:
   - Single linear scalar output $T^*(t^*, x^*)$ (or vector $[T^*, Q_{tot}^*]^T$ for dual thermal/heat inverse PINNs).

---

## 10. Automated Validation & Integrity Protocol

Every generated PINN dataset and trained model artifact must satisfy these verification invariants:

1. **Energy Balance Consistency**:
   The reconstructed integrated heat matches internal thermal accumulation plus convective rejection to within $< 2.0\%$ relative error (the TFHM simulation benchmark achieves $< 0.004\%$).
2. **Coordinate & Range Boundedness**:
   All normalized coordinates $t^*, x^*, T^*$ strictly belong to $[0, 1]$. Zero NaNs, Infs, or negative concentrations.
3. **Cutoff Regularity**:
   Terminal voltage matches cutoff criterion ($V_{cutoff} = 2.50\,\text{V} \pm 0.01\,\text{V}$).
4. **Centerline Regularity**:
   Cylindrical radial formulation satisfies $\left. \frac{\partial T^*}{\partial r^*} \right|_{r^*=0} = 0$ with finite second derivative.

---

## 11. Automotive Engineering References

1. Ayush et al. (2026), *"Thermal Fully-Homogenized Macroscale (TFHM) Battery Modeling"*, Journal of Power Sources.
2. Wang, S., Teng, Y., & Perdikaris, P. (2021), *"Understanding and mitigating gradient pathologies in physics-informed neural networks"*, SIAM Journal on Scientific Computing, 43(5), A3055-A3081.
3. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019), *"Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations"*, Journal of Computational Physics, 378, 686-707.
4. Chen, C. H. et al. (2020), *"Development of Experimental Techniques for Parameterization of Multi-scale Lithium-ion Battery Models"*, Journal of The Electrochemical Society, 167(8), 080534.

import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('visualizations', exist_ok=True)
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'lines.linewidth': 2.0,
    'grid.alpha': 0.3
})

# ==========================================
# Figure 2: Heat Source Decomposition
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

cases_to_plot = [
    ('1C_25degC', '(a) 1.0C at 25°C Ambient', axes[0, 0]),
    ('1C_0degC', '(b) 1.0C at 0°C Ambient (Cold Suppression)', axes[0, 1]),
    ('2C_25degC', '(c) 2.0C at 25°C Ambient (Contact Dominance)', axes[1, 0]),
    ('2C_0degC', '(d) 2.0C at 0°C Ambient (High Polarization)', axes[1, 1])
]

for case_name, title, ax in cases_to_plot:
    d = np.load(f'dataset/{case_name}/simulation.npz')
    t = d['time_s'] / 60.0
    Q_tot = d['heat_generation_W']
    Q_ct = d['heat_contact_W']
    Q_rxn = d['heat_reaction_W']
    Q_rev = d['heat_reversible_W']
    
    ax.plot(t, Q_tot, 'k-', linewidth=2.5, label=r'Total Heat $\dot{Q}_{tot}$')
    ax.plot(t, Q_ct, color='#d62728', linestyle='--', label=r'Contact Dissipation $Q_{contact} = I^2 R_{ct}$')
    ax.plot(t, Q_rxn, color='#ff7f0e', linestyle='-.', label=r'Reaction Overpotential $Q_{rxn}$')
    ax.plot(t, Q_rev, color='#1f77b4', linestyle=':', label=r'Reversible Entropic $Q_{rev}$')
    
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Discharge Time (min)')
    ax.set_ylabel('Heat Generation Rate (W)')
    ax.grid(True)
    ax.legend(loc='best')

plt.suptitle('Heat Generation Source Decomposition Trajectories Across Operating Conditions', fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('visualizations/heat_source_decomposition.png', dpi=300)
plt.close()
print("Saved visualizations/heat_source_decomposition.png")

# ==========================================
# Figure 3: Endothermic Cooling Deep Dive
# ==========================================
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

# (a) Total heat rate Q_tot around zero at 0.1C
ax_a = axes[0, 0]
for case, col, lbl in [('0.1C_25degC', '#d62728', '25°C (Endothermic Sub-Ambient)'),
                       ('0.1C_10degC', '#2ca02c', '10°C (Impedance Masked)'),
                       ('0.1C_0degC', '#1f77b4', '0°C (Impedance Suppressed)')]:
    d = np.load(f'dataset/{case}/simulation.npz')
    t = d['time_s'] / 60.0
    Q = d['heat_generation_W'] * 1000.0 # mW
    ax_a.plot(t, Q, color=col, label=lbl)

ax_a.axhline(0, color='black', linestyle='-', linewidth=1.2, alpha=0.7)
ax_a.set_xlim(0, 120)
ax_a.set_ylim(-10, 40)
ax_a.set_title('(a) Initial Heat Generation $\dot{Q}_{tot}$ at 0.1C (First 2 Hours)', fontweight='bold')
ax_a.set_xlabel('Time (min)')
ax_a.set_ylabel('Heat Generation Rate (mW)')
ax_a.grid(True)
ax_a.legend(loc='upper right')

# (b) Temperature deflection Delta T in mK
ax_b = axes[0, 1]
for case, col, lbl in [('0.1C_25degC', '#d62728', '25°C (Min: -52.01 mK)'),
                       ('0.1C_10degC', '#2ca02c', '10°C (Monotonic Rise)'),
                       ('0.1C_0degC', '#1f77b4', '0°C (Monotonic Rise)')]:
    d = np.load(f'dataset/{case}/simulation.npz')
    t = d['time_s'] / 60.0
    delta_T = (d['temperature_K'] - d['temperature_K'][0]) * 1000.0 # mK
    ax_b.plot(t, delta_T, color=col, label=lbl)

ax_b.axhline(0, color='black', linestyle='-', linewidth=1.2, alpha=0.7)
ax_b.annotate('Sub-ambient cooling dip:\n$\Delta T_{min} = -52.01\,$mK at 26.9 min',
             xy=(26.9, -52.01), xytext=(40, -40),
             arrowprops=dict(facecolor='black', shrink=0.08, width=1, headwidth=6))
ax_b.set_xlim(0, 120)
ax_b.set_ylim(-70, 80)
ax_b.set_title('(b) Transient Temperature Deflection $\Delta T(t)$ in mK', fontweight='bold')
ax_b.set_xlabel('Time (min)')
ax_b.set_ylabel('$\Delta T = T - T_{amb}$ (mK)')
ax_b.grid(True)
ax_b.legend(loc='upper right')

# (c) Decomposition at 0.1C 25degC
ax_c = axes[1, 0]
d25 = np.load('dataset/0.1C_25degC/simulation.npz')
t25 = d25['time_s'] / 60.0
ax_c.plot(t25, d25['heat_generation_W']*1000, 'k-', linewidth=2.5, label=r'Total $\dot{Q}_{tot}$')
ax_c.plot(t25, d25['heat_reversible_W']*1000, 'b--', label=r'Reversible $Q_{rev} = -IT \frac{dU}{dT}$ (Endothermic)')
ax_c.plot(t25, d25['heat_irreversible_W']*1000, 'r-.', label=r'Irreversible $Q_{irrev} = Q_{ct} + Q_{rxn}$')
ax_c.plot(t25, d25['heat_contact_W']*1000, 'm:', label=r'Contact $Q_{ct} = I^2 R_{ct}$ (6.7 mW)')
ax_c.plot(t25, d25['heat_reaction_W']*1000, 'orange', linestyle='--', label=r'Reaction Overpotential $Q_{rxn}$')
ax_c.axhline(0, color='gray', linestyle='-', alpha=0.5)
ax_c.set_xlim(0, 150)
ax_c.set_ylim(-20, 30)
ax_c.set_title('(c) Heat Decomposition for 0.1C at 25°C', fontweight='bold')
ax_c.set_xlabel('Time (min)')
ax_c.set_ylabel('Heat Rate (mW)')
ax_c.grid(True)
ax_c.legend(loc='center right')

# (d) Entropic derivative dU/dT over entire discharge
ax_d = axes[1, 1]
soc25 = d25['soc_nominal']
dudt25 = d25['entropic_derivative_V_K'] * 1e6 # uV/K
ax_d.plot(soc25, dudt25, 'b-', linewidth=2.2, label=r'$\frac{dU}{dT}(SOC) = \frac{dU_p}{dT} - \frac{dU_n}{dT}$')
ax_d.axhline(0, color='black', linestyle='--', alpha=0.7)
ax_d.annotate('Positive dU/dT > 0\n-> Q_rev < 0 (Endothermic)', xy=(0.95, 113), xytext=(0.65, 80),
             arrowprops=dict(facecolor='blue', shrink=0.08, width=1, headwidth=6))
ax_d.annotate('Negative dU/dT < 0\n-> Q_rev > 0 (Exothermic)', xy=(0.15, -350), xytext=(0.25, -200),
             arrowprops=dict(facecolor='red', shrink=0.08, width=1, headwidth=6))
ax_d.set_xlim(1.0, 0.0) # SOC discharge direction
ax_d.set_title(r'(d) Cell Entropic Temperature Derivative $dU/dT$ vs SOC', fontweight='bold')
ax_d.set_xlabel('State of Charge (SOC) [-]')
ax_d.set_ylabel(r'$dU/dT$ ($\mu$V/K)')
ax_d.grid(True)
ax_d.legend(loc='lower left')

plt.suptitle('Physics of Reversible Entropic Cooling and Low-Temperature Suppression', fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('visualizations/endothermic_cooling_0p1C.png', dpi=300)
plt.close()
print("Saved visualizations/endothermic_cooling_0p1C.png")

# ==========================================
# Figure 4: Biot Numbers and Radial Gradients
# ==========================================
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# (a) Biot numbers across scales
ax_biot = axes[0]
scales = ['Micro-Layer\nSandwich\n($L=173\,\mu$m)', '21700 Cell\nNatural Air\n($R=10.5\,$mm)', 'Module Pack\nLiquid Plate\n($h=500\,$W/m$^2$K)']
biots = [0.0021, 0.128, 5.25]
bar_colors = ['#2ca02c', '#ff7f0e', '#d62728']

bars = ax_biot.bar(scales, biots, color=bar_colors, width=0.5, edgecolor='black', linewidth=1.2)
ax_biot.set_yscale('log')
ax_biot.axhline(0.1, color='red', linestyle='--', linewidth=1.5, label='Lumped Validity Limit ($Bi = 0.1$)')
for bar, val in zip(bars, biots):
    yval = bar.get_height()
    ax_biot.text(bar.get_x() + bar.get_width()/2.0, yval * 1.3, f'Bi = {val}', ha='center', va='bottom', fontweight='bold')

ax_biot.set_ylim(1e-4, 50)
ax_biot.set_ylabel('Biot Number $Bi = h L_c / k$ [-]')
ax_biot.set_title('(a) Multi-Scale Biot Number Comparison', fontweight='bold')
ax_biot.grid(True, which='both', linestyle=':')
ax_biot.legend(loc='upper left')

# (b) Radial temperature profile in 21700 cell
ax_prof = axes[1]
R = 0.0105
r = np.linspace(0, R, 200)
k_r = 1.0

# Q_max across 25C cases: 0.1C: 0.072W, 0.5C: 0.559W, 1C: 1.528W, 2C: 4.420W
q_rates = {'0.1C': 0.0723 / 2.4e-5, '0.5C': 0.5591 / 2.4e-5, '1.0C': 1.5279 / 2.4e-5, '2.0C': 4.4196 / 2.4e-5}
colors_q = {'0.1C': '#1f77b4', '0.5C': '#2ca02c', '1.0C': '#ff7f0e', '2.0C': '#d62728'}

for crate, q_dot in q_rates.items():
    delta_T_r = (q_dot * R**2) / (4 * k_r) * (1 - (r / R)**2)
    ax_prof.plot(r * 1000.0, delta_T_r, color=colors_q[crate], label=f'{crate} (Peak $\Delta T_{{core-surf}} = {delta_T_r[0]:.2f}\,$K)')

ax_prof.set_xlabel('Radial Position $r$ from Centerline (mm)')
ax_prof.set_ylabel('Internal Temperature Rise $T(r) - T_{surf}$ (K)')
ax_prof.set_title('(b) Steady Radial Temperature Gradients in 21700 Cell', fontweight='bold')
ax_prof.grid(True)
ax_prof.legend(loc='upper right')

plt.suptitle('Multi-Scale Thermal Transport and Internal Gradients in Cylindrical Battery Cells', fontsize=15, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('visualizations/biot_number_and_radial_gradients.png', dpi=300)
plt.close()
print("Saved visualizations/biot_number_and_radial_gradients.png")

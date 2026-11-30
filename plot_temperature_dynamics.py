import os
import glob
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
    'figure.titlesize': 15,
    'lines.linewidth': 2.0,
    'grid.alpha': 0.3
})

# 1. Figure 1: Temperature Transients across 12 Cases
fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=False)
axes = axes.flatten()

c_rates = ['0.1C', '0.5C', '1C', '2C']
titles = ['(a) 0.1C Discharge (C/10)', '(b) 0.5C Discharge (C/2)', '(c) 1.0C Discharge (1C)', '(d) 2.0C Discharge (2C)']
colors = {'0degC': '#1f77b4', '10degC': '#2ca02c', '25degC': '#d62728'}
labels = {'0degC': '0°C Ambient', '10degC': '10°C Ambient', '25degC': '25°C Ambient'}

tau_th = 839.41

for i, crate in enumerate(c_rates):
    ax = axes[i]
    for temp in ['0degC', '10degC', '25degC']:
        case_path = f'dataset/{crate}_{temp}/simulation.npz'
        if os.path.exists(case_path):
            d = np.load(case_path)
            t = d['time_s']
            T = d['temperature_K']
            T_amb = T[0]
            delta_T = T - T_amb
            ax.plot(t / 60.0, delta_T, color=colors[temp], label=labels[temp])
    
    # Mark thermal time constant tau_th
    ax.axvline(tau_th / 60.0, color='gray', linestyle='--', alpha=0.7, label=r'$\tau_{th} = 14.0\,$min' if i==0 else "")
    ax.set_title(titles[i], fontweight='bold')
    ax.set_xlabel('Time (min)')
    ax.set_ylabel('Temperature Rise $\Delta T$ (K)')
    ax.grid(True)
    ax.legend(loc='upper left' if i != 0 else 'center right')

plt.suptitle('Transient Temperature Rise Profiles across 12 TFHM Operating Conditions', fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('visualizations/temperature_transients_all_cases.png', dpi=300)
plt.close()
print("Saved visualizations/temperature_transients_all_cases.png")

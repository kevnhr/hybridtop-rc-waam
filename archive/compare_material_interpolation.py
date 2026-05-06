import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Ensure we can import from the local directory
sys.path.append(os.getcwd())

try:
    from hybridtoppy import matIntFncBar
except ImportError:
    # Fallback if running from a different directory structure or if imports fail
    print("Could not import hybridtoppy.matIntFncBar directly. Attempting to add current directory to path.")
    sys.path.append('.')
    from hybridtoppy import matIntFncBar

# Generate density values
y = np.linspace(0, 1, 1000)

# Calculate SIMP properties (p=3)
E_simp, dEdy_simp, V_simp, dVdy_simp = matIntFncBar.simp_penalized(y, p=3)

# Calculate VTS properties (default values: m=0.3, c=100)
E_vts, dEdy_vts, V_vts, dVdy_vts = matIntFncBar.modified_vts_penalization(y, m=0.20, c=50)

# Additional VTS with different m
E_vts_m01, _, _, _ = matIntFncBar.modified_vts_penalization(y, m=0.20, c=100)
E_vts_m05, _, _, _ = matIntFncBar.modified_vts_penalization(y, m=0.24, c=150)


# Plotting Stiffness vs Density
plt.figure(figsize=(10, 6))
plt.plot(y, y, 'k--', label='Linear (E=y)', alpha=0.3)
plt.plot(y, E_simp, label='SIMP (p=3)', linewidth=2.5)
plt.plot(y, E_vts, label='VTS (m=0.20, c=150)', linewidth=2.5)
plt.plot(y, E_vts_m01, label='VTS (m=0.25, c=150)', linestyle='--', alpha=0.7)
plt.plot(y, E_vts_m05, label='VTS (m=0.30, c=150)', linestyle='--', alpha=0.7)

plt.xlabel('Densidad (y)', fontsize=12)
plt.ylabel('Rigidez Modificada (E)', fontsize=12)
plt.title('Comparación: SIMP vs VTS - Interpolación de Material', fontsize=14)
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.legend(fontsize=10)
plt.xlim([0, 1])
plt.ylim([0, 1.05])
plt.tight_layout()
output_path_stiffness = 'comparacion_simp_vts_rigidez.png'
plt.savefig(output_path_stiffness, dpi=300)
print(f"Gráfico de rigidez guardado en {output_path_stiffness}")

# Plotting Sensitivity vs Density
plt.figure(figsize=(10, 6))
plt.plot(y, np.ones_like(y), 'k--', label='Linear (dE/dy=1)', alpha=0.3)
plt.plot(y, dEdy_simp, label='SIMP (p=3)', linewidth=2.5)
plt.plot(y, dEdy_vts, label='VTS (m=0.3, c=100)', linewidth=2.5)
# plt.plot(y, dEdy_vts_m01, label='VTS (m=0.1)', linestyle='--')

plt.xlabel('Densidad (y)', fontsize=12)
plt.ylabel('Sensibilidad (dE/dy)', fontsize=12)
plt.title('Comparación: Sensibilidad SIMP vs VTS', fontsize=14)
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.legend(fontsize=10)
plt.xlim([0, 1])
plt.tight_layout()
output_path_sensitivity = 'comparacion_simp_vts_sensibilidad.png'
plt.savefig(output_path_sensitivity, dpi=300)
print(f"Gráfico de sensibilidad guardado en {output_path_sensitivity}")

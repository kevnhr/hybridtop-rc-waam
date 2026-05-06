"""
Script para comparar diferentes funciones de penalización de rigidez:
- Penalización modificada VTS (Variable Thickness Sheet)
- Penalización SIMP (Solid Isotropic Material with Penalization)
- Relación lineal VTS estándar
"""

import numpy as np
import matplotlib.pyplot as plt

def modified_vts_penalization(rho, m, c):
    """
    Implementa la función de penalización de rigidez modificada 
    de la Ecuación (51)[cite: 311, 329].
    
    Parameters:
    -----------
    rho : float or array
        Densidad del material (0 a 1)
    m : float
        Constante de umbral
    c : float
        Constante de pendiente (steepness)
    
    Returns:
    --------
    stiffness : float or array
        Rigidez penalizada
    """
    # E = rho / (1 + exp((-rho + m) * c))
    stiffness = rho / (1.0 + np.exp((-rho + m) * c))
    return stiffness

def simp_penalization(rho, p):
    """
    Implementa la penalización SIMP estándar (E = rho^p)[cite: 323].
    
    Parameters:
    -----------
    rho : float or array
        Densidad del material (0 a 1)
    p : float
        Exponente de penalización (típicamente 3)
    
    Returns:
    --------
    stiffness : float or array
        Rigidez penalizada
    """
    return rho**p

def linear_vts(rho):
    """
    Implementa la relación lineal estándar de VTS (E = rho)[cite: 321].
    
    Parameters:
    -----------
    rho : float or array
        Densidad del material (0 a 1)
    
    Returns:
    --------
    stiffness : float or array
        Rigidez (igual a la densidad)
    """
    return rho

def plot_penalization_comparison(m_threshold=0.2, c_steepness=100, p_simp=3):
    """
    Genera un gráfico comparando las tres funciones de penalización.
    
    Parameters:
    -----------
    m_threshold : float
        Constante 'm' (umbral) para la función modificada
    c_steepness : float
        Constante 'c' (pendiente) para la función modificada
    p_simp : float
        Exponente de penalización SIMP
    """
    # --- Generar Datos ---
    # Vector de densidades 'rho' de 0 a 1
    rho_values = np.linspace(0, 1, 400)
    
    # Calcular rigideces para cada función
    E_modified = modified_vts_penalization(rho_values, m_threshold, c_steepness)
    E_simp = simp_penalization(rho_values, p_simp)
    E_linear = linear_vts(rho_values)
    
    # --- Graficar los resultados ---
    plt.figure(figsize=(8, 6))
    plt.plot(rho_values, E_linear, 'c:', label=r'$E = \rho$ (VTS Lineal)', linewidth=2)
    plt.plot(rho_values, E_simp, 'm:', label=r'$E = \rho^3$ (SIMP)', linewidth=2)
    plt.plot(rho_values, E_modified, 'r-', 
             label=fr'$E = \frac{{\rho}}{{1 + e^{{(-\rho + {m_threshold}) \cdot {c_steepness}}}}}$ (Modificada)', 
             linewidth=3)
    
    # --- Estilo del gráfico (similar a la Figura 53) ---
    plt.title('Relación entre Densidad y Rigidez del Elemento', fontsize=14)
    plt.xlabel(r'$\rho$ (Densidad)', fontsize=12)
    plt.ylabel(r'$E(\rho)$ (Rigidez)', fontsize=12)
    plt.legend(fontsize=12, frameon=False)
    plt.grid(False)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    plt.tight_layout()
    plt.show()

def print_comparison_table(rho_points=[0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0],
                           m_threshold=0.2, c_steepness=100, p_simp=3):
    """
    Imprime una tabla comparativa de los valores de rigidez para diferentes densidades.
    
    Parameters:
    -----------
    rho_points : list
        Lista de puntos de densidad para evaluar
    m_threshold : float
        Constante 'm' (umbral) para la función modificada
    c_steepness : float
        Constante 'c' (pendiente) para la función modificada
    p_simp : float
        Exponente de penalización SIMP
    """
    print("\n" + "="*70)
    print("COMPARACIÓN DE FUNCIONES DE PENALIZACIÓN DE RIGIDEZ")
    print("="*70)
    print(f"\nParámetros:")
    print(f"  - Umbral (m): {m_threshold}")
    print(f"  - Pendiente (c): {c_steepness}")
    print(f"  - Exponente SIMP (p): {p_simp}")
    print("\n" + "-"*70)
    print(f"{'Densidad (ρ)':>15} | {'VTS Lineal':>15} | {'SIMP':>15} | {'VTS Modificada':>15}")
    print("-"*70)
    
    for rho in rho_points:
        E_linear = linear_vts(rho)
        E_simp = simp_penalization(rho, p_simp)
        E_modified = modified_vts_penalization(rho, m_threshold, c_steepness)
        print(f"{rho:>15.2f} | {E_linear:>15.6f} | {E_simp:>15.6f} | {E_modified:>15.6f}")
    
    print("="*70 + "\n")

if __name__ == "__main__":
    # --- Parámetros ---
    m_threshold = 0.2  # Constante 'm' (umbral) inferida del gráfico
    c_steepness = 100  # Constante 'c' (pendiente) inferida del gráfico
    p_simp = 1.5         # Penalización SIMP usada en el gráfico [cite: 323]
    
    print("\n" + "="*70)
    print(" ANÁLISIS DE FUNCIONES DE PENALIZACIÓN DE RIGIDEZ")
    print("="*70)
    
    # Imprimir tabla comparativa
    print_comparison_table(
        rho_points=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        m_threshold=m_threshold,
        c_steepness=c_steepness,
        p_simp=p_simp
    )
    
    # Generar gráfico comparativo
    print("Generando gráfico comparativo...")
    plot_penalization_comparison(m_threshold, c_steepness, p_simp)
    
    print("\n✓ Script completado exitosamente.\n")

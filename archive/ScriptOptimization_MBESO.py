"""
=== BARS-ONLY OPTIMIZATION - BESO / M-BESO METHOD ===
Script for topology optimization using BESO or M-BESO methods:
- BESO (Conventional): Bi-directional Evolutionary Structural Optimization
- M-BESO (Modified): Includes stress-based sensitivity modification

Both methods optimize only the bars while keeping continuous elements 
with fixed density (not removed).

Selection: Set USE_MBESO = True for M-BESO, False for conventional BESO
"""
# Fix encoding for Windows terminal
import sys
import io
# Standard imports
import numpy as np
import matplotlib.pyplot as plt

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_mbeso_optimizer import BarsOnlyTopMBESO, BarsOnlyTopMBESOSteelTarget
from hybridtoppy import matIntFncBar, matIntFnc
import pickle
import winsound
# Fix for pickle loading: compatibility import for old meshers
import sys
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

# ========================================
# METHOD SELECTION / SELECCIÓN DEL MÉTODO
# ========================================
# True = M-BESO (Modified BESO with stress-based sensitivity modification)
# False = BESO (Conventional BESO without stress modification)
USE_MBESO = True

# ========================================
method_name = "M-BESO" if USE_MBESO else "BESO"
print("=" * 60)
print(f"TOPOLOGY OPTIMIZATION - BARS ONLY ({method_name})")
print("=" * 60)
print("Problem description:")
print("- Continuous elements: FIXED DENSITY (not removed)")
print("- Bars: OPTIMIZED (can vary density)")
if USE_MBESO:
    print("- Method: M-BESO (Evolutionary + Stress-based modification)")
    print("- Modification: Sensitivity weighted by concrete stress state")
else:
    print("- Method: BESO (Conventional Evolutionary, discrete 0-1)")
    print("- Modification: None (standard sensitivity filtering only)")
print("- Application: structural reinforcement, bracing")

# ========================================
# CONFIGURATION PARAMETERS / PARÁMETROS DE CONFIGURACIÓN
# ========================================
penal = 3  # Penalization for MBESO (fixed)

# Mesh file identifier / Identificador del archivo de malla
base_mesh_file = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss8x8'
# base_mesh_file = 'HybridMesh_Clean_lvl_1 _300x100_300x80_e5_trss4x4'

# Geometry: Out-of-plane thickness / Geometría: Espesor fuera del plano
beam_thickness = 100  # [mm] - Beam width for 3D volume calculations
beam_length = 500.0  # [mm] - In-plane length (X-direction)
beam_depth = 100.0   # [mm] - In-plane depth (Y-direction)

# Output directory for BESO/MBESO results
output_dir = 'resultsHybridTop_MBESO'

# Output filename / Nombre del archivo de salida
method_suffix = "MBESO" if USE_MBESO else "BESO"
FileName = 'Two_load_'+ base_mesh_file + f'_{method_suffix}_p_'+ str(penal)

# ========================================
# OPTIMIZATION PARAMETERS / PARÁMETROS DE OPTIMIZACIÓN
# ========================================

# vol: Total volume fraction target / Fracción de volumen total objetivo
vol = 1.0  # Keep 100% of total structure volume

# continuous_density: FIXED density for continuous elements (concrete)
continuous_density = 1.0  # FIXED at 100% - concrete not removed

# max_steel_fraction: Maximum allowed steel volume as fraction of total volume
# Represents structural code limit: ρ_max (e.g., ACI 318: ρ ≤ 0.025-0.04)
max_steel_fraction = 2.5 / 100

# V_fs: Volume fraction steel factor / Factor de fracción de volumen de acero
# Reduction factor applied to maximum steel: V_target = V_fs × V_max
V_fs = 0.8

# initial_bar_density: Starting density for bars (OPTIMIZED parameter)
initial_density_factor = 1.0  # Start slightly below target for feasible initialization
initial_bar_density = initial_density_factor * (max_steel_fraction * V_fs)
initial_bar_density = max(0.001, min(0.50, initial_bar_density))
print(f"Initial density set to {initial_bar_density*100:.3f}% (target: {(max_steel_fraction * V_fs)*100:.2f}%)")


print("\nOptimization parameters:")
print(f"- Method: {method_name}")
print(f"- Total target volume fraction: {vol * 100}%")
print(f"- FIXED continuous elements density (CONCRETE): {continuous_density*100}%")
print(f"- Initial bars density: {initial_bar_density * 100:.2f}%")
print(f"- Target steel fraction: {(max_steel_fraction * V_fs) * 100:.2f}%")
print(f"- MAXIMUM steel restriction: {max_steel_fraction * 100:.1f}% of total volume")
print(f"- Target reduction factor: {V_fs * 100}% (V_fs = {V_fs})")
print(f"- Stress modification (M-BESO): {'ENABLED' if USE_MBESO else 'DISABLED'}")
print(f"- Result filename: {FileName}")


# Load existing hybrid mesh
print("\nStep 1: Loading hybrid mesh...")
hybrid_mesh_file = f'savedMeshersHybridMesher_new\\{base_mesh_file}.pickle'
try:
    pickle_in = open(hybrid_mesh_file, 'rb')   
    hybrid_result = pickle.load(pickle_in)  
    pickle_in.close()
    
    # Extract components from HybridMeshResult
    Node, Element, Supp, Load, Bars = hybrid_result.get()
    
    # Convert elements to numpy arrays if they're lists (for compatibility)
    if isinstance(Element, list):
        Element = [np.array(elem, dtype=int) for elem in Element]
    
    # Convert bars to numpy array if it's a list
    if isinstance(Bars, list):
        Bars = np.array(Bars, dtype=int)
    
    # Create a compatible mesh object
    class CompatibleMesh:
        def __init__(self, Node, Element, Supp, Load, Bars):
            self.Node = Node
            self.Element = Element
            self.Supp = Supp
            self.Load = Load
            self.Bars = Bars
        
        def get(self):
            return self.Node, self.Element, self.Supp, self.Load, self.Bars
    
    malha = CompatibleMesh(Node, Element, Supp, Load, Bars)
    
    print("[OK] Mesh loaded successfully")
    print(f"  - Object type: {type(malha)}")
    print(f"  - Elements: {len(malha.Element)}")
    if hasattr(malha, 'Bars'):
        print(f"  - Bars: {len(malha.Bars)}")
    else:
        print("  - Bars: Not available in this mesh")
except FileNotFoundError:
    print("[ERROR] Error: Mesh file not found")
    print(f"   File searched: {hybrid_mesh_file}")
    print("   Make sure a hybrid mesh is saved")
    exit()
except Exception as e:
    print(f"[ERROR] Error loading mesh: {e}")
    import traceback
    traceback.print_exc()
    exit()
# Check if the mesh has bars
if not hasattr(malha, 'Bars') or len(malha.Bars) == 0:
    print("[ERROR] Error: Mesh does not contain bars")
    print("   This script requires a hybrid mesh with elements and bars")
    exit()

print("\nStep 2: Configuring finite element structure...")
print("\n=== GEOMETRIC PARAMETERS ===")
print("Beam dimensions (REAL VALUES):")
print(f"  - Length (in-plane): {beam_length} mm")
print(f"  - Depth (in-plane): {beam_depth} mm")
print(f"  - Thickness (out-of-plane): {beam_thickness} mm")

# =======================================
# STEEL REINFORCEMENT BAR GEOMETRY / GEOMETRÍA DE BARRAS DE REFUERZO
# =======================================

bar_diameter = 10.0  # [mm] - Reinforcement bar diameter
bar_area = np.pi * (bar_diameter / 2) ** 2  # [mm^2]
num_equivalent_bars = 2  # [-] Dimensionless count
total_steel_area = bar_area * num_equivalent_bars  # [mm²]

print("\nReinforcement steel configuration (REAL VALUES):")
print(f"  - Bar diameter: phi{bar_diameter} mm")
print(f"  - Area per bar: {bar_area:.1f} mm²")
print(f"  - Number of equivalent bars: {num_equivalent_bars}")
print(f"  - Total steel area per truss: {total_steel_area:.1f} mm²")

# ========================================
# MATERIAL PROPERTIES / PROPIEDADES DE MATERIALES
# ========================================

print("\n=== MATERIAL PROPERTIES ===")
concrete_modulus = 22000 * ((40 + 8)/10) ** 0.3  # [MPa = N/mm²]
tension_modulus = 0.01 * concrete_modulus  # [MPa] - 2.5% of compression modulus
steel_modulus = 200 * 1000  # [MPa = N/mm²]
poisson = 0.2  # [-] Dimensionless

EA = steel_modulus * total_steel_area  # [N] = [MPa] × [mm²]

print("\nMaterial properties configured:")
print(f"  - Concrete modulus (Ec): {concrete_modulus} MPa")
print(f"  - Tension modulus (Et): {tension_modulus} MPa") 
print(f"  - Steel modulus (Es): {steel_modulus} MPa")
print(f"  - Total steel area: {total_steel_area:.1f} mm²")
print(f"  - Steel stiffness (EA total): {EA:.0f} N")
print(f"  - Poisson coefficient: {poisson}")
print(f"  - Stiffness ratio (steel/concrete): {steel_modulus/(concrete_modulus):.2f}")

# ========================================
# NUMERICAL STABILITY CHECK
# ========================================
stiffness_ratio = steel_modulus / concrete_modulus
if stiffness_ratio > 50:
    print(f"  [WARNING] WARNING: High stiffness ratio ({stiffness_ratio:.1f}) may cause numerical issues")
    print("  Consider reducing steel area or using relaxation in FEM solver")
elif stiffness_ratio < 0.1:
    print(f"  [WARNING] WARNING: Very low stiffness ratio ({stiffness_ratio:.2f}) - steel may be ineffective")
elif stiffness_ratio < 5:
    print(f"  [OK] Good stiffness ratio ({stiffness_ratio:.2f}) for numerical stability")
else:
    print(f"  [OK] Acceptable stiffness ratio ({stiffness_ratio:.2f})")

# ========================================
# APPLIED LOADS CONFIGURATION
# ========================================

print("\n=== CONFIGURACIÓN DE CARGAS REALES ===")

print("\n1. Cargas puntuales aplicadas:")
print(f"   Cargas en el mesh original: {len(Load)} cargas")

point_load_magnitude = 50.0 / 1 * 1000  # [N] - Real applied point load

Load_real = Load.copy()
for i in range(len(Load_real)):
    if Load_real[i, 1] != 0:  # X-direction force
        Load_real[i, 1] = Load_real[i, 1] * point_load_magnitude
    if Load_real[i, 2] != 0:  # Y-direction force
        Load_real[i, 2] = Load_real[i, 2] * point_load_magnitude
print(f"   Magnitud de carga puntual aplicada: {point_load_magnitude} N ({point_load_magnitude/1000:.1f} kN)")
print("   Cargas escaladas en el modelo:")
for i, load in enumerate(Load_real):
    node_id = int(load[0])
    fx = load[1]
    fy = load[2]
    print(f"     Nodo {node_id}: Fx = {fx:.1f} N, Fy = {fy:.1f} N")

print("\n2. Actualizando el mesh con cargas reales...")
malha.Load = Load_real

# ========================================
# FINITE ELEMENT STRUCTURE INITIALIZATION
# ========================================
fem = FiniteElementStructure(
    malha,
    Nu0=poisson,
    Ec=concrete_modulus,
    Et=tension_modulus,
    Es=steel_modulus,
    As=total_steel_area,
    thickness=beam_thickness
)

print("[OK] Cargas reales configuradas correctamente")
print("\n[STATS] RESUMEN DE CARGAS (cargas puntuales configuradas):")
print(f"   - Cargas puntuales: {len(Load_real)} cargas de {point_load_magnitude/1000:.1f} kN cada una")
total_point_loads = len(Load_real) * abs(point_load_magnitude)
print(f"   - Carga puntual total: {total_point_loads / 1000:.2f} kN")
print("\n[OK] FEM structure configured")
print(f"  - Continuous elements (NElem): {fem.NElem}")
print(f"  - Bars (NBars): {fem.NBars}")
print(f"  - Nodes (NNode): {fem.NNode}")
print(f"  - Free degrees of freedom: {len(fem.FreeDofs)}")
print(f"  - Concrete thickness (beam width): {beam_thickness} mm")

# ========================================
# VOLUME CALCULATIONS WITH 3D CONSIDERATION
# ========================================

total_area_continuous = sum(fem.ElemArea)  # [mm²]
total_length_bars = sum(fem.LenBars)  # [mm]
volume_continuous_3d = beam_length * beam_depth * beam_thickness  # [mm³]
volume_steel_max = volume_continuous_3d * max_steel_fraction  # [mm³]
target_steel_volume = volume_steel_max * V_fs  # [mm³]

print("\n=== VOLUME ANALYSIS (3D with beam width) ===")
print(f"  - Beam width for 3D volumes: {beam_thickness} mm")
print(f"  - Total 2D area (continuous): {total_area_continuous:.2f} mm²")
print(f"  - Total 3D volume (concrete): {volume_continuous_3d:.2f} mm³")
print(f"  - Total bar length: {total_length_bars:.2f} mm")
print(f"  - Steel area per unit length: {total_steel_area:.2f} mm²")
print(f"  - MAXIMUM STEEL allowed: {volume_steel_max:.2f} mm³ ({max_steel_fraction:.1%})")
print(f"  - TARGET STEEL (V_fs={V_fs}): {target_steel_volume:.2f} mm³")


print(f"\nStep 3: Configuring {method_name} optimizer for bars only...")

target_steel_fraction = max_steel_fraction * V_fs

print(f"[CONFIG] {method_name} evolutionary optimizer")
optimizer = BarsOnlyTopMBESOSteelTarget(
    VolFrac=vol,
    SteelTargetFrac=target_steel_fraction,
    zMin=0.001,
    zMax=1.0,
    Tol=0.01,
    MaxIter=200,
    tau=0.001,
    # BESO/M-BESO calibration:
    # - ER_add: fraction of CONCRETE volume → target_vol_add = V_concrete × ER_add
    # - ER_del: fraction of STEEL volume → target_vol_del = V_steel × ER_del
    ER_add=0.0003,  # Addition rate (0.03% of concrete vol → ~1500 mm³/iter)
    ER_del=0.015,   # Deletion rate (1.5% of steel vol)
    ARmax=0.01,     # Maximum addition rate (1.0%)
    rmin=30,        # Sensitivity filter radius (12.5 mm ≈ 2× element size)
    penal=penal,
)

# Configure stress modification based on method selection
if USE_MBESO:
    # M-BESO: Enable stress-based sensitivity modification
    # Stress filter ratio: Use 0.5 for more localized stress effects
    # Smaller stress filter radius captures local tension/compression zones more precisely
    optimizer._stress_filter_ratio = 0.5  # rmin_stress = 5 mm
    optimizer._use_stress_modification = True
    print("[M-BESO] Stress-based sensitivity modification ENABLED")
else:
    # BESO: Disable stress-based sensitivity modification
    # Use standard filtered sensitivity without stress weighting
    optimizer._stress_filter_ratio = 1.0  # Not used, but set for consistency
    optimizer._use_stress_modification = False
    print("[BESO] Using standard sensitivity (no stress modification)")

optimizer.set_fem_with_steel_params(fem, continuous_density, initial_bar_density, total_steel_area, volume_continuous_3d, beam_thickness)

print(f"[OK] Optimizer configured: {fem.NElem} elements (fixed), {fem.NBars} bars (optimized)")
print(f"  Target: {target_steel_fraction:.1%} steel, Initial density: {initial_bar_density:.3f}")
print(f"  Sensitivity filter rmin: {optimizer.rmin:.1f} mm")
if USE_MBESO:
    print(f"  Stress filter rmin: {optimizer.rmin * optimizer._stress_filter_ratio:.1f} mm (ratio={optimizer._stress_filter_ratio})")

print(f"\n{'='*60}\nRUNNING {method_name} OPTIMIZATION (V_fs = {V_fs})\n{'='*60}")

print(f"\n{method_name}: Binary element addition/removal")
if USE_MBESO:
    print("  Sensitivity modification: Weighted by concrete stress state")
else:
    print("  Sensitivity modification: None (standard filtering only)")
try:
    print(f"\n{'='*60}\n[STAGE p={optimizer.penal}]\n{'='*60}")
    optimizer.Opt(method=[1, 10, 5])
    print(f"[OK] {method_name} completed")

except Exception as e:
    print(f"[ERROR] Error: {e}")
    import traceback
    traceback.print_exc()
    exit()

final_bars = optimizer.x if hasattr(optimizer, 'x') else optimizer.z2


print(f"\n{'='*60}\n[RESULTS SUMMARY]\n{'='*60}")

HIGH_ACTIVITY_THRESHOLD = 0.5

if len(final_bars) > 0:
    print(f"Bars: min={np.min(final_bars):.3f}, max={np.max(final_bars):.3f}, avg={np.mean(final_bars):.3f}")
    highly_active = int(np.sum(final_bars > HIGH_ACTIVITY_THRESHOLD))
    print(f"Highly active bars (>{HIGH_ACTIVITY_THRESHOLD}): {highly_active}/{len(final_bars)} ({highly_active/len(final_bars):.1%})")
else:
    highly_active = 0

final_bars_volume = sum(fem.LenBars * np.array(final_bars)) * total_steel_area if len(final_bars) > 0 else 0.0
final_concrete_volume = sum(fem.ElemArea) * beam_thickness
final_steel_fraction = final_bars_volume / final_concrete_volume

fraction_of_target = final_steel_fraction / target_steel_fraction if target_steel_fraction > 0 else 0
fraction_of_max = final_steel_fraction / max_steel_fraction if max_steel_fraction > 0 else 0
error_vs_target = abs(final_steel_fraction - target_steel_fraction)
relative_error = abs(fraction_of_target - 1.0) * 100  # Percentage error from target

print("\n=== DEBUG: Volume Calculations ===")
print(f"  Final bars volume (V_steel): {final_bars_volume:.2f} mm³")
print(f"  Concrete volume (V_concrete): {final_concrete_volume:.2f} mm³")
print(f"  Steel fraction (V_steel/V_concrete): {final_steel_fraction:.6f} ({final_steel_fraction*100:.3f}%)")
print(f"  Max steel fraction allowed: {max_steel_fraction:.6f} ({max_steel_fraction*100:.3f}%)")
print(f"  Target steel fraction: {target_steel_fraction:.6f} ({target_steel_fraction*100:.3f}%)")
print(f"  Achievement vs target: {fraction_of_target:.3f} ({fraction_of_target*100:.1f}% of target)")
print(f"  Achievement vs max: {fraction_of_max:.3f} ({fraction_of_max*100:.1f}% of max)")

print(f"\nVolume: Target={target_steel_fraction*100:.2f}%, Achieved={final_steel_fraction*100:.2f}%, Relative Error={relative_error:.1f}%")
if relative_error <= 5.0:  # 5% tolerance
    print("[OK] Target achieved")
else:
    print("[WARNING]  Deviation from target")


print("\nStep 4: Visualizing results...")

# Create output directory if it doesn't exist
import os
os.makedirs(output_dir, exist_ok=True)

try:
    optimizer.polyPlot()
    
    title = f'{method_name} Optimization (V_fs={V_fs})\n' + \
            f'Concrete: {continuous_density:.0%} (fixed) | Steel: {target_steel_fraction:.1%} (target)\n' + \
            f'Active bars: {highly_active}/{len(final_bars)} ({highly_active/len(final_bars):.1%})'
    if USE_MBESO:
        title += '\n(Stress-modified sensitivity)'
    else:
        title += '\n(Standard sensitivity)'
    
    plt.suptitle(title, fontsize=11, y=0.98)
    
    filename_base = FileName
    
    plt.savefig(f'{output_dir}/{filename_base}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/{filename_base}.svg', format='svg', bbox_inches='tight')
    plt.show()
    
    print(f"[OK] Graphics saved: {output_dir}/{filename_base}.[png|svg]")

    # ========================================
    # Evolution History Graph
    # ========================================
    try:
        print("\nGenerating evolution history graphs...")
        if hasattr(optimizer, 'objective_history') and len(optimizer.objective_history) > 0:
            
            fig_hist, ax_hist = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
            iterations = range(1, len(optimizer.objective_history) + 1)
            
            # 1. Compliance Evolution
            ax_hist[0].plot(iterations, optimizer.objective_history, 'b-', linewidth=2)
            ax_hist[0].set_ylabel('Compliance (Objective)', fontsize=10)
            ax_hist[0].set_title(f'{method_name} Optimization History', fontsize=12, fontweight='bold')
            ax_hist[0].grid(True, linestyle='--', alpha=0.7)
            
            # 2. Volume Fraction Evolution
            if hasattr(optimizer, 'volume_history'):
                if hasattr(optimizer, 'concrete_volume'):
                    vol_base = optimizer.concrete_volume
                elif hasattr(optimizer, 'volume_continuous'):
                    vol_base = optimizer.volume_continuous
                else:
                    vol_base = 1.0
                
                vol_frac_history = np.array(optimizer.volume_history) / vol_base
                
                ax_hist[1].plot(iterations, vol_frac_history, 'g-', linewidth=2, label='Current')
                ax_hist[1].axhline(y=target_steel_fraction, color='r', linestyle='--', label=f'Target ({target_steel_fraction:.1%})')
                ax_hist[1].set_ylabel('Steel Volume Fraction', fontsize=10)
                ax_hist[1].legend(loc='upper right')
                ax_hist[1].grid(True, linestyle='--', alpha=0.7)
                
                import matplotlib.ticker as mtick
                ax_hist[1].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
            
            # 3. Design Change / Convergence
            if hasattr(optimizer, 'convergence_history'):
                change_hist = optimizer.convergence_history
                iter_change = range(1, len(change_hist) + 1)
                
                ax_hist[2].plot(iter_change, change_hist, 'm-', linewidth=2)
                ax_hist[2].set_ylabel('Design Change Ratio', fontsize=10)
                ax_hist[2].set_xlabel('Iteration', fontsize=10)
                ax_hist[2].set_yscale('log')
                ax_hist[2].grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            
            hist_filename = f'{output_dir}/{filename_base}_history'
            plt.savefig(f'{hist_filename}.png', dpi=300)
            plt.savefig(f'{hist_filename}.svg', format='svg')
            print(f"[OK] History graphs saved: {hist_filename}.[png|svg]")
            
    except Exception as e:
        print(f"[WARNING] History visualization error: {e}")
        import traceback
        traceback.print_exc()
    
except Exception as e:
    print(f"[WARNING] Visualization error: {e}")

print("\nStep 5: Saving results...")

try:
    result = optimizer.save_result()
    filename_pickle = f'{output_dir}/{filename_base}.pickle'
    with open(filename_pickle, 'wb') as file:
        pickle.dump(result, file)
    print(f"[OK] Results saved: {filename_pickle}")
except Exception as e:
    print(f"[WARNING] Save error: {e}")

print(f"\n{'='*60}\n{method_name} OPTIMIZATION COMPLETED\n{'='*60}")
print(f"Method: {method_name} {'(with stress modification)' if USE_MBESO else '(standard)'}")
print(f"Concrete: {continuous_density:.0%} (fixed) | Steel target: {target_steel_fraction:.1%}")
print(f"Target: {target_steel_fraction*100:.2f}% | Achieved: {final_steel_fraction*100:.2f}% | Relative Error: {relative_error:.1f}%")
print(f"Active bars: {highly_active}/{len(final_bars)} ({highly_active/len(final_bars):.1%})")

V_bars_final = sum(fem.LenBars * final_bars) * total_steel_area
g_final = V_bars_final / volume_continuous_3d - target_steel_fraction
print(f"\nConstraint: g={g_final:.6f} {'([OK] satisfied)' if abs(g_final) < 0.01 else '([WARNING] error)'}")

try:
    winsound.Beep(1000, 500)
except:
    pass

print(f"\n[OK] {method_name} Optimization completed successfully!")

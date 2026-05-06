"""
=== BARS-ONLY OPTIMIZATION - FIXED CONTINUOUS ELEMENTS ===
Script for topology optimization where only the bars are optimized
keeping the continuous elements with fixed density (not removed)
"""

# Fix encoding for Windows terminal
import sys
import io
# Standard imports
import numpy as np
import matplotlib.pyplot as plt

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_only_optimizer import BarsOnlyTop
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
print("=" * 60)
print("TOPOLOGY OPTIMIZATION - BARS ONLY")
print("=" * 60)
print("Problem description:")
print("- Continuous elements: FIXED DENSITY (not removed)")
print("- Bars: OPTIMIZED (can vary density)")
print("- Application: structural reinforcement, bracing")

# ========================================
# OPTIMIZATION METHOD SELECTION
# ========================================

# Choose optimization method: 'SIMP', 'MMA', or 'MBESO'
# SIMP: Density-based continuous optimization (gradient-based, smooth results)
# M-BESO: Evolutionary topology optimization (discrete 0-1, clearer results)
OPTIMIZATION_METHOD = 'MBESO'  # Options: 'SIMP', 'MMA', or 'MBESO'

print(f"\n[CONFIG] OPTIMIZATION METHOD: {OPTIMIZATION_METHOD}")


# ========================================
# CONFIGURATION PARAMETERS
# ========================================
# DECISION: p_end = 3 (RECOMMENDED for your problem)
# UPDATED: Based on Gaynor et al. (2012) - p=3 generates 0-1 discrete designs
penal_start = 1  # Starting penalization (convex)
penal_end = 3   # Final penalization (literature optimal, was 1)
penal = penal_start  # Initialize
# Mesh file identifier
base_mesh_file = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e5_trss4x4'

# Geometry: Out-of-plane thickness
beam_thickness = 100  # [mm] - Beam width for 3D volume calculations
beam_length = 500.0  # [mm] - In-plane length (X-direction)
beam_depth = 100.0   # [mm] - In-plane depth (Y-direction)
FileName = 'Two_load_'+ base_mesh_file + '_' + OPTIMIZATION_METHOD + '_p_'+ str(penal_end) + 'SIMP'

# ========================================
# OPTIMIZATION PARAMETERS
# ========================================

# vol: Total volume fraction target
vol = 1.0  # Keep 100% of total structure volume

# continuous_density: FIXED density for continuous elements (concrete)
continuous_density = 1.0  # FIXED at 100% - concrete not removed

# max_steel_fraction: Maximum allowed steel volume as fraction of total volume
# Represents structural code limit: rho_max (e.g., ACI 318: rho <= 0.025-0.04)
max_steel_fraction = 2.5 / 100

# V_fs: Volume fraction steel factor
# Reduction factor applied to maximum steel: V_target = V_fs x V_max
V_fs = 0.8

# initial_bar_density: Starting density for bars (OPTIMIZED parameter)
initial_density_factor = 1.0  # Start slightly below target for feasible initialization
initial_bar_density = initial_density_factor * (max_steel_fraction * V_fs)
initial_bar_density = max(0.001, min(0.50, initial_bar_density))
print(f"Initial density set to {initial_bar_density*100:.3f}% (target: {(max_steel_fraction * V_fs)*100:.2f}%)")


print("\nOptimization parameters:")
print(f"- Total target volume fraction: {vol * 100}%")
print(f"- FIXED continuous elements density (CONCRETE): {continuous_density*100}%")
print(f"- Initial bars density: {initial_bar_density * 100:.2f}%")
print(f"- Target steel fraction: {(max_steel_fraction * V_fs) * 100:.2f}%")
print(f"- MAXIMUM steel restriction: {max_steel_fraction * 100:.1f}% of total volume")
print(f"- Target reduction factor: {V_fs * 100}% (V_fs = {V_fs})")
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
    
    # Convert elements to numpy arrays if they're lists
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
    
    mesh = CompatibleMesh(Node, Element, Supp, Load, Bars)
    
    print("[OK] Mesh loaded successfully")
    print(f"  - Object type: {type(mesh)}")
    print(f"  - Elements: {len(mesh.Element)}")
    if hasattr(mesh, 'Bars'):
        print(f"  - Bars: {len(mesh.Bars)}")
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
if not hasattr(mesh, 'Bars') or len(mesh.Bars) == 0:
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
# STEEL REINFORCEMENT BAR GEOMETRY
# =======================================

# bar_diameter: Diameter of individual reinforcement bar
bar_diameter = 10.0  # [mm] - Reinforcement bar diameter

# bar_area: Cross-sectional area of one bar
bar_area = np.pi * (bar_diameter / 2) ** 2  # [mm^2]

# num_equivalent_bars: Number of bars per truss element
num_equivalent_bars = 2  # [-] Dimensionless count

# total_steel_area: Total steel area per truss element
total_steel_area = bar_area * num_equivalent_bars  # [mm^2]

print("\nReinforcement steel configuration (REAL VALUES):")
print(f"  - Bar diameter: phi{bar_diameter} mm")
print(f"  - Area per bar: {bar_area:.1f} mm^2")
print(f"  - Number of equivalent bars: {num_equivalent_bars}")
print(f"  - Total steel area per truss: {total_steel_area:.1f} mm^2")

# ========================================
# MATERIAL PROPERTIES
# ========================================

print("\n=== MATERIAL PROPERTIES ===")
# concrete_modulus (Ec): Concrete elastic modulus
concrete_modulus = 22000 * ((40 + 8)/10) ** 0.3  # [MPa = N/mm^2]

# tension_modulus (Et): Reduced modulus for concrete in tension
tension_modulus = 0.01 * concrete_modulus  # [MPa]
# steel_modulus (Es): Steel elastic modulus
steel_modulus = 200 * 1000  # [MPa = N/mm^2]
# poisson: Poisson's ratio
poisson = 0.2  # [-]

# ========================================
# AXIAL STIFFNESS OF STEEL BARS
# ========================================
# EA: Axial stiffness
EA = steel_modulus * total_steel_area  # [N] = [MPa] x [mm^2]

print("\nMaterial properties configured:")
print(f"  - Concrete modulus (Ec): {concrete_modulus} MPa")
print(f"  - Tension modulus (Et): {tension_modulus} MPa") 
print(f"  - Steel modulus (Es): {steel_modulus} MPa")
print(f"  - Total steel area: {total_steel_area:.1f} mm^2")
print(f"  - Steel stiffness (EA total): {EA:.0f} N")
print(f"  - Poisson coefficient: {poisson}")
print(f"  - Stiffness ratio (steel/concrete): {steel_modulus/(concrete_modulus):.2f}")

# ========================================
# NUMERICAL STABILITY CHECK
# ========================================
stiffness_ratio = steel_modulus / concrete_modulus
if stiffness_ratio > 50:
    print(f"  [WARNING] High stiffness ratio ({stiffness_ratio:.1f}) may cause numerical issues")
elif stiffness_ratio < 0.1:
    print(f"  [WARNING] Very low stiffness ratio ({stiffness_ratio:.2f}) - steel may be ineffective")
elif stiffness_ratio < 5:
    print(f"  [OK] Good stiffness ratio ({stiffness_ratio:.2f}) for numerical stability")
else:
    print(f"  [OK] Acceptable stiffness ratio ({stiffness_ratio:.2f})")

# ========================================
# APPLIED LOADS CONFIGURATION
# ========================================

print("\n=== REAL LOADS CONFIGURATION ===")

print("\n1. Applied point loads:")
print(f"   Loads in original mesh: {len(Load)} loads")

# point_load_magnitude: Scaling factor for loads
point_load_magnitude = 50.0 / 1 * 1000  # [N] - Real applied point load

Load_real = Load.copy()
for i in range(len(Load_real)):
    if Load_real[i, 1] != 0:  # X-direction force
        Load_real[i, 1] = Load_real[i, 1] * point_load_magnitude
    if Load_real[i, 2] != 0:  # Y-direction force
        Load_real[i, 2] = Load_real[i, 2] * point_load_magnitude
print(f"   Applied point load magnitude: {point_load_magnitude} N ({point_load_magnitude/1000:.1f} kN)")
print("   Scaled loads in model:")
for i, load in enumerate(Load_real):
    node_id = int(load[0])
    fx = load[1]
    fy = load[2]
    print(f"     Node {node_id}: Fx = {fx:.1f} N, Fy = {fy:.1f} N")
# Update mesh object with real loads
print("\n2. Updating mesh with real loads...")
mesh.Load = Load_real

# ========================================
# FINITE ELEMENT STRUCTURE INITIALIZATION
# ========================================
fem = FiniteElementStructure(
    mesh,                          # Mesh object
    Nu0=poisson,                    # Poisson's ratio
    Ec=concrete_modulus,            # Concrete compression modulus [MPa]
    Et=tension_modulus,             # Concrete tension modulus [MPa]
    Es=steel_modulus,
    As=total_steel_area,
    thickness=beam_thickness        # Out-of-plane thickness [mm]
)

print("[OK] Real loads configured correctly")
print("\n[STATS] LOADS SUMMARY:")
print(f"   - Point loads: {len(Load_real)} loads of {point_load_magnitude/1000:.1f} kN each")
total_point_loads = len(Load_real) * abs(point_load_magnitude)
print(f"   - Total point load: {total_point_loads / 1000:.2f} kN")
print("\n[OK] FEM structure configured")
print(f"  - Continuous elements (NElem): {fem.NElem}")
print(f"  - Bars (NBars): {fem.NBars}")
print(f"  - Nodes (NNode): {fem.NNode}")
print(f"  - Free degrees of freedom: {len(fem.FreeDofs)}")
print(f"  - Concrete thickness (beam width): {beam_thickness} mm")

# ========================================
# VOLUME CALCULATIONS WITH 3D CONSIDERATION
# ========================================

total_area_continuous = sum(fem.ElemArea)  # [mm^2]
total_length_bars = sum(fem.LenBars)  # [mm]

volume_continuous_3d = beam_length * beam_depth * beam_thickness  # [mm^3]
volume_steel_max = volume_continuous_3d * max_steel_fraction  # [mm^3]
target_steel_volume = volume_steel_max * V_fs  # [mm^3]

print("\n=== VOLUME ANALYSIS (3D with beam width) ===")
print(f"  - Beam width for 3D volumes: {beam_thickness} mm")
print(f"  - Total 2D area (continuous): {total_area_continuous:.2f} mm^2")
print(f"  - Total 3D volume (concrete): {volume_continuous_3d:.2f} mm^3")
print(f"  - Total bar length: {total_length_bars:.2f} mm")
print(f"  - Steel area per unit length: {total_steel_area:.2f} mm^2")
print(f"  - MAXIMUM STEEL allowed: {volume_steel_max:.2f} mm^3 ({max_steel_fraction:.1%})")
print(f"  - TARGET STEEL (V_fs={V_fs}): {target_steel_volume:.2f} mm^3")


print("\nStep 3: Configuring optimizer for bars only...")

def MatIntFncBar_Custom(z, p=1):
    return matIntFncBar.modified_vts_penalization(z, p=p)


# Define BarsOnlyTopSteelTarget class (used by SIMP and MMA)
if OPTIMIZATION_METHOD in ['SIMP', 'MMA']:
    class BarsOnlyTopSteelTarget(BarsOnlyTop):
        """Topology optimizer for bars only with steel volume target constraint"""
        
        def __init__(self, VolFrac, MatIntFncBar, SteelTargetFrac, **kwargs):
            super().__init__(VolFrac, MatIntFncBar, **kwargs)
            self.SteelTargetFrac = SteelTargetFrac
            
        def ConstraintFnc(self, E1, E2, V1, V2):
            """
            Volume constraint: g = (V_steel / V_concrete) - SteelTargetFrac <= 0
            """
            # Calculate 3D steel volume
            total_volume_bars = sum(fem.LenBars * V2) * total_steel_area  # [mm^3]
            
            # Calculate 3D concrete volume
            volume_continuous = sum(fem.ElemArea) * beam_thickness  # [mm^3]
            
            # Constraint: g = (V_steel / V_concrete) - target
            g = total_volume_bars / volume_continuous - self.SteelTargetFrac
            
            # Sensitivities
            dgdE1 = np.zeros(np.size(E1))
            dgdE2 = np.zeros(np.size(E2))
            dgdV1 = np.zeros(np.size(V1))
            
            # dg/dV2 = (L_bars * A_steel) / V_concrete
            dgdV2 = (fem.LenBars * total_steel_area) / volume_continuous
            
            return g, dgdE1, dgdV1, dgdV2, dgdE2

elif OPTIMIZATION_METHOD == 'MBESO':
    from hybridtoppy.bars_mbeso_optimizer import BarsOnlyTopMBESOSteelTarget
else:
    raise ValueError(f"Unknown optimization method: {OPTIMIZATION_METHOD}")

target_steel_fraction = max_steel_fraction * V_fs
ACTIVE_DENSITY_THRESHOLD = 0.01

if OPTIMIZATION_METHOD == 'SIMP':
    print("[CONFIG] SIMP optimizer with continuation method")
    optimizer = BarsOnlyTopSteelTarget(
        VolFrac=vol,
        MatIntFncBar=MatIntFncBar_Custom,
        SteelTargetFrac=target_steel_fraction,
        zMin=0.001,
        zMax=1.0,
        Tol=0.01,
        MaxIter=250,
        penal=penal,
        OCMove=0.05,
        OCEta=0.5,
        he=beam_thickness,
        As=total_steel_area,
        Threshold=ACTIVE_DENSITY_THRESHOLD
    )
    optimizer.set_fem(fem, continuous_density, initial_bar_density)

elif OPTIMIZATION_METHOD == 'MBESO':
    print("[CONFIG] M-BESO evolutionary optimizer")
    optimizer = BarsOnlyTopMBESOSteelTarget(
        VolFrac=vol,
        SteelTargetFrac=target_steel_fraction,
        zMin=0.001,
        zMax=1.0,
        Tol=0.01,
        MaxIter=200,
        tau=0.001,
        ER_add=0.0003,
        ER_del=0.015,
        ARmax=0.01,
        rmin=10.0,
        penal=3,
    )
    optimizer.set_fem_with_steel_params(fem, continuous_density, initial_bar_density, total_steel_area, volume_continuous_3d, beam_thickness)

elif OPTIMIZATION_METHOD == 'MMA':
    print("[CONFIG] MMA optimizer")
    optimizer = BarsOnlyTopSteelTarget(
        VolFrac=vol,
        MatIntFncBar=MatIntFncBar_Custom,
        SteelTargetFrac=target_steel_fraction,
        zMin=0.001,
        zMax=1.0,
        Tol=0.01,
        MaxIter=200,
        penal=penal,
        use_mma=True,
        he=beam_thickness,
        As=total_steel_area,
        Threshold=ACTIVE_DENSITY_THRESHOLD,
        rmin=12.5
    )
    optimizer.set_fem(fem, continuous_density, initial_bar_density)

print(f"[OK] Optimizer configured: {fem.NElem} elements (fixed), {fem.NBars} bars (optimized)")
print(f"  Target: {target_steel_fraction:.1%} steel, Initial density: {initial_bar_density:.3f}")

print(f"\n{'='*60}\nRUNNING {OPTIMIZATION_METHOD} OPTIMIZATION (V_fs = {V_fs})\n{'='*60}")

if OPTIMIZATION_METHOD == 'SIMP':
    print(f"\nContinuation method: p = {penal_start} -> {penal_end}")
    try:
        while penal <= penal_end:
            print(f"\n{'='*60}\n[STAGE p={penal}]\n{'='*60}")
            optimizer.penal = penal
            
            if penal > penal_start:
                optimizer.MatIntFncBar = matIntFncBar.simp_penalized
            
            optimizer.Opt(method=[1, 10, 5])
            print(f"[OK] Stage p={penal} completed")
            
            if hasattr(optimizer, 'convergence_history'):
                changes = np.array(optimizer.convergence_history)
                print(f"  Iterations: {len(changes)}, Final change: {changes[-1]:.6f}")
                
                if hasattr(optimizer, 'z2'):
                    z2 = optimizer.z2
                    n_high = np.sum(z2 >= 0.7)
                    print(f"  High density bars (>=0.7): {n_high}/{len(z2)} ({n_high/len(z2)*100:.1f}%)")
            
            penal += 1
        
        print(f"\n{'='*60}\n[OK] CONTINUATION COMPLETED\n{'='*60}")
    except Exception as e:
        print(f"\n[ERROR] Error at p={penal}: {e}")
        import traceback
        traceback.print_exc()
        exit()
    
    final_bars = optimizer.z2
    
elif OPTIMIZATION_METHOD == 'MBESO':
    print("\nM-BESO: Binary element addition/removal")
    try:
        optimizer.penal = penal_end
        print(f"\n{'='*60}\n[STAGE p={optimizer.penal}]\n{'='*60}")
        optimizer.Opt(method=[1, 10, 20])
        print("[OK] M-BESO completed")

    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        exit()
    
    final_bars = optimizer.x if hasattr(optimizer, 'x') else optimizer.z2

elif OPTIMIZATION_METHOD == 'MMA':
    print("\nMMA: Method of Moving Asymptotes")
    try:
        while penal <= penal_end:
            print(f"\n{'='*60}\n[STAGE p={penal}]\n{'='*60}")
            optimizer.penal = penal
            
            if penal > penal_start:
                optimizer.MatIntFncBar = matIntFncBar.simp_penalized
            
            optimizer.Opt(method=[1, 10, 20])
            print(f"[OK] Stage p={penal} completed")
            
            if hasattr(optimizer, 'convergence_history'):
                changes = np.array(optimizer.convergence_history)
                print(f"  Iterations: {len(changes)}, Final change: {changes[-1]:.6f}")
                
                if hasattr(optimizer, 'z2'):
                    z2 = optimizer.z2
                    n_high = np.sum(z2 >= 0.7)
                    print(f"  High density bars (>=0.7): {n_high}/{len(z2)} ({n_high/len(z2)*100:.1f}%)")
            
            penal += 1
        print("[OK] MMA completed")
        
    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        exit()
    
    final_bars = optimizer.z2


print(f"\n{'='*60}\n[RESULTS SUMMARY]\n{'='*60}")

HIGH_ACTIVITY_THRESHOLD = 0.5 if OPTIMIZATION_METHOD == 'MBESO' else 0.3

if len(final_bars) > 0:
    print(f"Bars: min={np.min(final_bars):.3f}, max={np.max(final_bars):.3f}, avg={np.mean(final_bars):.3f}")
    highly_active = int(np.sum(final_bars > HIGH_ACTIVITY_THRESHOLD))
    print(f"Highly active bars (>{HIGH_ACTIVITY_THRESHOLD}): {highly_active}/{len(final_bars)} ({highly_active/len(final_bars):.1%})")
else:
    highly_active = 0

final_bars_volume = sum(fem.LenBars * np.array(final_bars)) * total_steel_area if len(final_bars) > 0 else 0.0
final_concrete_volume = sum(fem.ElemArea) * beam_thickness
final_steel_fraction = final_bars_volume / final_concrete_volume

# Calculate achievement vs target
fraction_of_target = final_steel_fraction / target_steel_fraction if target_steel_fraction > 0 else 0
fraction_of_max = final_steel_fraction / max_steel_fraction if max_steel_fraction > 0 else 0
error_vs_target = abs(final_steel_fraction - target_steel_fraction)
relative_error = abs(fraction_of_target - 1.0) * 100  # Percentage error from target

# DEBUG: Print detailed volume calculations
print("\n=== DEBUG: Volume Calculations ===")
print(f"  Final bars volume (V_steel): {final_bars_volume:.2f} mm^3")
print(f"  Concrete volume (V_concrete): {final_concrete_volume:.2f} mm^3")
print(f"  Steel fraction (V_steel/V_concrete): {final_steel_fraction:.6f} ({final_steel_fraction*100:.3f}%)")
print(f"  Max steel fraction allowed: {max_steel_fraction:.6f} ({max_steel_fraction*100:.3f}%)")
print(f"  Target steel fraction: {target_steel_fraction:.6f} ({target_steel_fraction*100:.3f}%)")
print(f"  Achievement vs target: {fraction_of_target:.3f} ({fraction_of_target*100:.1f}% of target)")
print(f"  Achievement vs max: {fraction_of_max:.3f} ({fraction_of_max*100:.1f}% of max)")

print(f"\nVolume: Target={target_steel_fraction*100:.2f}%, Achieved={final_steel_fraction*100:.2f}%, Relative Error={relative_error:.1f}%")
if relative_error <= 5.0:  # 5% tolerance
    print("[OK] Target achieved")
else:
    print("[WARNING] Deviation from target")


print("\nStep 4: Visualizing results...")

try:
    optimizer.polyPlot()
    
    title = f'{OPTIMIZATION_METHOD} Optimization (V_fs={V_fs})\n' + \
            f'Concrete: {continuous_density:.0%} (fixed) | Steel: {target_steel_fraction:.1%} (target)\n' + \
            f'Active bars: {highly_active}/{len(final_bars)} ({highly_active/len(final_bars):.1%})'
    
    plt.suptitle(title, fontsize=11, y=0.98)
    
    output_dir = 'resultsHybridTop_two_loads_beams_new'
    filename_base = f'{FileName}_{OPTIMIZATION_METHOD}'
    
    plt.savefig(f'{output_dir}/{filename_base}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/{filename_base}.svg', format='svg', bbox_inches='tight')
    plt.show()
    
    print(f"[OK] Graphics saved: {output_dir}/{filename_base}.[png|svg]")

    # ========================================
    # NEW: Evolution History Graph (Compliance, Volume, etc.)
    # ========================================
    try:
        print("\nGenerating evolution history graphs...")
        if hasattr(optimizer, 'objective_history') and len(optimizer.objective_history) > 0:
            
            # Setup figure with 3 subplots
            fig_hist, ax_hist = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
            iterations = range(1, len(optimizer.objective_history) + 1)
            
            # 1. Compliance Evolution
            ax_hist[0].plot(iterations, optimizer.objective_history, 'b-', linewidth=2)
            ax_hist[0].set_ylabel('Compliance (Objective)', fontsize=10)
            ax_hist[0].set_title('Optimization History', fontsize=12, fontweight='bold')
            ax_hist[0].grid(True, linestyle='--', alpha=0.7)
            
            # 2. Volume Fraction Evolution
            if hasattr(optimizer, 'volume_history'):
                # Convert raw volume to fraction of concrete volume
                if hasattr(optimizer, 'concrete_volume'):
                    vol_base = optimizer.concrete_volume
                elif hasattr(optimizer, 'volume_continuous'):
                    vol_base = optimizer.volume_continuous
                else:
                    vol_base = 1.0 # Fallback if base volume unknown
                
                vol_frac_history = np.array(optimizer.volume_history) / vol_base
                
                ax_hist[1].plot(iterations, vol_frac_history, 'g-', linewidth=2, label='Current')
                ax_hist[1].axhline(y=target_steel_fraction, color='r', linestyle='--', label=f'Target ({target_steel_fraction:.1%})')
                ax_hist[1].set_ylabel('Steel Volume Fraction', fontsize=10)
                ax_hist[1].legend(loc='upper right')
                ax_hist[1].grid(True, linestyle='--', alpha=0.7)
                
                # Add percentage ticks to Y axis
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
            
            # Save history plot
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

print(f"\n{'='*60}\n{OPTIMIZATION_METHOD} OPTIMIZATION COMPLETED\n{'='*60}")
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

print("\n[OK] Optimization completed successfully!")

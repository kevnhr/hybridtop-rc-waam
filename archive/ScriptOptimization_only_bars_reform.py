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
# OPTIMIZATION METHOD SELECTION / SELECCIÓN DE MÉTODO
# ========================================

# Choose optimization method: 'SIMP' or 'MBESO'
# SIMP: Density-based continuous optimization (gradient-based, smooth results)
# M-BESO: Evolutionary topology optimization (discrete 0-1, clearer results)
OPTIMIZATION_METHOD = 'MBESO'  # Options: 'SIMP', 'MMA', or 'MBESO' - SIMP uses OC which works better for linear volume constraints

print(f"\n[CONFIG] OPTIMIZATION METHOD: {OPTIMIZATION_METHOD}")


# ========================================
# CONFIGURATION PARAMETERS / PARÁMETROS DE CONFIGURACIÓN
# ========================================
# DECISION: p_end = 3 (RECOMMENDED for your problem)
# ACTUALIZADO: Basado en Gaynor et al. (2012) - p=3 genera diseños 0-1 discretos
penal_start = 1  # Starting penalization (convex)
penal_end = 1   # Final penalization (literature optimal, was 1)
penal = penal_start  # Initialize
# Mesh file identifier / Identificador del archivo de malla
# base_mesh_file = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e5_trss4x4'
base_mesh_file = 'HybridMesh_Clean_lvl_1_300x100_300x80_e5_trss4x4'

# Geometry: Out-of-plane thickness / Geometría: Espesor fuera del plano
beam_thickness = 100  # [mm] - Beam width for 3D volume calculations
# Beam dimensions in 2D plane / Dimensiones de la viga en el plano 2D
beam_length = 300.0  # [mm] - In-plane length (X-direction)
beam_depth = 100.0   # [mm] - In-plane depth (Y-direction)
# beam_thickness already defined: Out-of-plane width (Z-direction)
# Output filename / Nombre del archivo de salida
FileName = 'Two_load_'+ base_mesh_file + '_' + OPTIMIZATION_METHOD + '_p_'+ str(penal_end) + 'SIMP'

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
# CORRECTED: Start at 80% of target to ensure feasibility (was 5.0 = 5x over target!)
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

# bar_diameter: Diameter of individual reinforcement bar / Diámetro de barra individual
# Typical values: phi8, phi10, phi12, phi16, phi20, phi25 mm (standard rebar sizes)
bar_diameter = 10.0  # [mm] - Reinforcement bar diameter

# bar_area: Cross-sectional area of one bar / Area transversal de una barra
# Calculation: A = pi * (d/2)^2 = pi * r^2
bar_area = np.pi * (bar_diameter / 2) ** 2  # [mm^2]

# num_equivalent_bars: Number of bars per truss element / Número de barras por elemento
# Represents multiple bars distributed across beam width
# Adjust based on actual bar spacing in design
num_equivalent_bars = 2  # [-] Dimensionless count

# total_steel_area: Total steel area per truss element / Área total de acero por elemento
# A_total = A_bar × n_bars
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
# concrete_modulus (Ec): Concrete elastic modulus / Módulo elástico del hormigón
# For concrete class C40/50: Ec ≈ 35 GPa (Eurocode formula)
# Ec = 22000 × (fcm/10)^0.3, where fcm ≈ fck + 8 MPa
concrete_modulus = 22000 * ((40 + 8)/10) ** 0.3  # [MPa = N/mm²]

# tension_modulus (Et): Reduced modulus for concrete in tension
tension_modulus = 0.01 * concrete_modulus  # [MPa] - 2.5% of compression modulus
# steel_modulus (Es): Steel elastic modulus / Módulo elástico del acero
# Standard value for structural steel: Es ≈ 200 GPa
steel_modulus = 200 * 1000  # [MPa = N/mm²]
# poisson: Poisson's ratio
# Typical values: concrete ≈ 0.15-0.20-0.25, steel ≈ 0.30
poisson = 0.2  # [-] Dimensionless

# ========================================
# AXIAL STIFFNESS OF STEEL BARS / RIGIDEZ AXIAL DE BARRAS DE ACERO
# ========================================
# EA: Axial stiffness (force required for unit elongation)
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
# NUMERICAL STABILITY CHECK / VERIFICACIÓN DE ESTABILIDAD NUMÉRICA
# ========================================
# stiffness_ratio: Es/Ec ratio - affects conditioning of FEM matrix
# High ratio (>50) can cause ill-conditioning and convergence issues
# Low ratio (<0.1) means steel contributes little to stiffness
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
# APPLIED LOADS CONFIGURATION / CONFIGURACIÓN DE CARGAS APLICADAS
# ========================================

print("\n=== CONFIGURACIÓN DE CARGAS REALES ===")

# Point loads from mesh are scaled to real engineering values
# Original mesh typically has unit loads (±1 N) as placeholders
print("\n1. Cargas puntuales aplicadas:")
print(f"   Cargas en el mesh original: {len(Load)} cargas")

# point_load_magnitude: Scaling factor for loads / Factor de escala para cargas
# Converts unit loads to actual service loads
# Typical range: 5-50 kN (5,000 - 50,000 N) for structural applications
point_load_magnitude = 50.0 / 1 * 1000  # [N] - Real applied point load Typical values: 5000-50000 N (5-50 kN)

# Load_real: Scaled load vector / Vector de cargas escaladas
# Format: [node_id, Fx, Fy] for each load
# Scale only force components (columns 1 and 2), not node ID (column 0)
Load_real = Load.copy()
for i in range(len(Load_real)):
    # Apply scaling to non-zero force components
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
# Update mesh object with real loads / Actualizar objeto de malla con cargas reales
print("\n2. Actualizando el mesh con cargas reales...")
malha.Load = Load_real

# ========================================
# FINITE ELEMENT STRUCTURE INITIALIZATION / INICIALIZACIÓN ESTRUCTURA FEM
# ========================================
# fem: FEM object containing stiffness matrices, analysis methods, etc.
fem = FiniteElementStructure(
    malha,                          # Mesh object (nodes, elements, bars, supports, loads)
    Nu0=poisson,                    # ν: Poisson's ratio for plane stress formulation
    Ec=concrete_modulus,            # Ec: Concrete compression modulus [MPa]
    Et=tension_modulus,             # Et: Concrete tension modulus [MPa]
    Es=steel_modulus,
    As=total_steel_area,
    thickness=beam_thickness        # t: Out-of-plane thickness for 3D calculations [mm]
)
# fem.Load = Load_real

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
# VOLUME CALCULATIONS WITH 3D CONSIDERATION / CÁLCULOS DE VOLUMEN EN 3D
# ========================================

# total_area_continuous: Sum of all 2D element areas in XY plane
total_area_continuous = sum(fem.ElemArea)  # [mm²]
# total_length_bars: Sum of all bar lengths (1D elements)
total_length_bars = sum(fem.LenBars)  # [mm]

# volume_continuous_3d: Total 3D concrete volume
# V_concrete = Σ(A_elem × thickness)
volume_continuous_3d = beam_length * beam_depth * beam_thickness  # [mm³]

# volume_steel_max: Maximum allowed steel volume (constraint)
# V_steel_max = max_steel_fraction × V_concrete
volume_steel_max = volume_continuous_3d * max_steel_fraction  # [mm³]

# target_steel_volume: Target steel volume based on V_fs factor
target_steel_volume = volume_steel_max * V_fs  # [mm³]

print("\n=== VOLUME ANALYSIS (3D with beam width) ===")
print(f"  - Beam width for 3D volumes: {beam_thickness} mm")
print(f"  - Total 2D area (continuous): {total_area_continuous:.2f} mm²")
print(f"  - Total 3D volume (concrete): {volume_continuous_3d:.2f} mm³")
print(f"  - Total bar length: {total_length_bars:.2f} mm")
print(f"  - Steel area per unit length: {total_steel_area:.2f} mm²")
print(f"  - MAXIMUM STEEL allowed: {volume_steel_max:.2f} mm³ ({max_steel_fraction:.1%})")
print(f"  - TARGET STEEL (V_fs={V_fs}): {target_steel_volume:.2f} mm³")


print("\nStep 3: Configuring optimizer for bars only...")

def MatIntFncBar_Custom(z, p=1):
    return matIntFncBar.modified_vts_penalization(z, p=p)
    # return matIntFncBar.simp_penalized(z, p=p)



# Define BarsOnlyTopSteelTarget class (used by SIMP and MMA)
if OPTIMIZATION_METHOD in ['SIMP', 'MMA']:
    class BarsOnlyTopSteelTarget(BarsOnlyTop):
        """Topology optimizer for bars only with steel volume target constraint"""
        
        def __init__(self, VolFrac, MatIntFncBar, SteelTargetFrac, **kwargs):
            super().__init__(VolFrac, MatIntFncBar, **kwargs)
            self.SteelTargetFrac = SteelTargetFrac
            
        def ConstraintFnc(self, E1, E2, V1, V2):
            """
            Volume constraint: g = (V_steel / V_concrete) - SteelTargetFrac ≤ 0
            
            CORRECTED: Uses consistent 3D volumes with beam thickness
            V_steel = sum(L_bars * V2) * A_steel
            V_concrete = sum(A_elem) * thickness
            g = (V_steel / V_concrete) - target <= 0
            """
            # Calculate 3D steel volume
            total_volume_bars = sum(fem.LenBars * V2) * total_steel_area  # [mm³]
            
            # Calculate 3D concrete volume
            volume_continuous = sum(fem.ElemArea) * beam_thickness  # [mm³]
            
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
        # M-BESO calibration (corrected):
        # - ER_add: fraction of CONCRETE volume → target_vol_add = V_concrete × ER_add
        # - ER_del: fraction of STEEL volume → target_vol_del = V_steel × ER_del
        # Example: V_concrete=5M, V_steel_target=100k
        #   ER_add=0.0003 → 5M × 0.0003 = 1500 mm³/iter added
        #   ER_del=0.02   → 100k × 0.02 = 2000 mm³/iter deleted (at target)
        # Net change at target: add≈del → volume stable
        ER_add=0.0003,  # Addition rate (0.03% of concrete vol → ~1500 mm³/iter)
        ER_del=0.015,   # Deletion rate (1.5% of steel vol)
        ARmax=0.01,     # Maximum addition rate (1.0%)
        rmin=10.0,      # Filter radius (10.0 mm)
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
        MaxIter=200,  # Increased from 100 for better convergence
        penal=penal,
        use_mma=True,
        he=beam_thickness,
        As=total_steel_area,
        Threshold=ACTIVE_DENSITY_THRESHOLD,
        rmin=12.5  # Filter radius (2.5x element size of 5mm)
    )
    optimizer.set_fem(fem, continuous_density, initial_bar_density)

print(f"[OK] Optimizer configured: {fem.NElem} elements (fixed), {fem.NBars} bars (optimized)")
print(f"  Target: {target_steel_fraction:.1%} steel, Initial density: {initial_bar_density:.3f}")

print(f"\n{'='*60}\nRUNNING {OPTIMIZATION_METHOD} OPTIMIZATION (V_fs = {V_fs})\n{'='*60}")

if OPTIMIZATION_METHOD == 'SIMP':
    print(f"\nContinuation method: p = {penal_start} → {penal_end}")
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
            
            penal += 1  # Finer increments for SIMP
        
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
            
            optimizer.Opt(method=[1, 10, 20])  # More iterations for MMA
            print(f"[OK] Stage p={penal} completed")
            
            if hasattr(optimizer, 'convergence_history'):
                changes = np.array(optimizer.convergence_history)
                print(f"  Iterations: {len(changes)}, Final change: {changes[-1]:.6f}")
                
                if hasattr(optimizer, 'z2'):
                    z2 = optimizer.z2
                    n_high = np.sum(z2 >= 0.7)
                    print(f"  High density bars (>=0.7): {n_high}/{len(z2)} ({n_high/len(z2)*100:.1f}%)")
            
            penal += 1  # Finer increments for MMA
        print("[OK] MMA completed")
        
    except Exception as e:
        print(f"[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
        exit()
    
    final_bars = optimizer.z2

# ... existing code ...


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

# Calculate achievement vs target (corrected calculation)
fraction_of_target = final_steel_fraction / target_steel_fraction if target_steel_fraction > 0 else 0
fraction_of_max = final_steel_fraction / max_steel_fraction if max_steel_fraction > 0 else 0
error_vs_target = abs(final_steel_fraction - target_steel_fraction)
relative_error = abs(fraction_of_target - 1.0) * 100  # Percentage error from target

# DEBUG: Print detailed volume calculations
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
                # convergence_history might be shorter by 1 if stored after change calculation
                # Adjust length to match iterations
                change_hist = optimizer.convergence_history
                iter_change = range(1, len(change_hist) + 1)
                
                ax_hist[2].plot(iter_change, change_hist, 'm-', linewidth=2)
                ax_hist[2].set_ylabel('Design Change Ratio', fontsize=10)
                ax_hist[2].set_xlabel('Iteration', fontsize=10)
                ax_hist[2].set_yscale('log') # Log scale often better for convergence
                ax_hist[2].grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            
            # Save history plot
            hist_filename = f'{output_dir}/{filename_base}_history'
            plt.savefig(f'{hist_filename}.png', dpi=300)
            plt.savefig(f'{hist_filename}.svg', format='svg')
            # plt.show() # Optional: Show if interactive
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

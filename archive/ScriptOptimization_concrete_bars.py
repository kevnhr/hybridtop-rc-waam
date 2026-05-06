"""
=== BARS-ONLY OPTIMIZATION - FIXED CONTINUOUS ELEMENTS ===
Script for topology optimization where only the bars are optimized
keeping the continuous elements with fixed density (not removed)
"""
import numpy as np
import matplotlib.pyplot as plt

from hybridtoppy.finiteElement import FiniteElementStructure
# from hybridtoppy.bars_only_optimizer import BarsOnlyTop
from hybridtoppy.concrete_steel_optimizer import ConcreteSteelTop
from hybridtoppy.polyFilter import PolyFilter
from hybridtoppy import matIntFncBar, matIntFnc
import pickle
import winsound

# Fix for pickle loading: compatibility import for old meshers
import sys
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

print("=" * 60)
print("TOPOLOGY OPTIMIZATION - BARS ONLY")
print("=" * 60)
print("Problem description:")
print("- Continuous elements: FIXED DENSITY (not removed)")
print("- Bars: OPTIMIZED (can vary density)")
print("- Application: structural reinforcement, bracing")

# Problem parameters
FileName = 'HybridMesh_Clean_lvl_1_300x100_300x80_e5_trss4x4'
vol = 0.80  # Total volume fraction (100%)
continuous_density = 1.0  # FIXED density for continuous elements (100% - CONCRETE FIXED)
initial_bar_density = 1.0  # Initial density for bars (50%)
max_steel_fraction = 0.016  # RESTRICTION: Maximum 1.6% steel of total volume
target_reduction_factor = 1.0  # TARGET: Reduce to 80% of maximum steel

print("\nOptimization parameters:")
print(f"- Total target volume fraction: {vol*100}%")
print(f"- FIXED continuous elements density (CONCRETE): {continuous_density*100}%")
print(f"- Initial bars density: {initial_bar_density*100}%")
print(f"- MAXIMUM steel restriction: {max_steel_fraction*100}% of total volume")
print(f"- Target reduction factor: {target_reduction_factor*100}% (V_fs = {target_reduction_factor})")
print(f"- Result filename: {FileName}")
print("\n⚠️  NEW CONFIGURATION - 100% FIXED CONCRETE, 6.4% MAXIMUM STEEL:")
print(f"  - Total structure volume: {vol*100}%")
print(f"  - Concrete (fixed at 100%): {continuous_density*100}%")
print(f"  - Available steel: maximum {max_steel_fraction*100}% of total volume")
print(f"  - Objective: optimize steel to achieve V_fs = {target_reduction_factor}")
print(f"  - Goal: reduce steel consumption to {target_reduction_factor*100}% of maximum")


# Load existing hybrid mesh
print("\nStep 1: Loading hybrid mesh...")
base_mesh_file = 'HybridMesh_Clean_lvl_2_300x100_300x80_e5'  # Use existing base mesh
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
    
    print("✓ Mesh loaded successfully")
    print(f"  - Object type: {type(malha)}")
    print(f"  - Elements: {len(malha.Element)}")
    if hasattr(malha, 'Bars'):
        print(f"  - Bars: {len(malha.Bars)}")
    else:
        print("  - Bars: Not available in this mesh")
except FileNotFoundError:
    print("❌ Error: Mesh file not found")
    print(f"   File searched: {hybrid_mesh_file}")
    print("   Make sure a hybrid mesh is saved")
    exit()
except Exception as e:
    print(f"❌ Error loading mesh: {e}")
    import traceback
    traceback.print_exc()
    exit()

# Check if the mesh has bars
if not hasattr(malha, 'Bars') or len(malha.Bars) == 0:
    print("❌ Error: Mesh does not contain bars")
    print("   This script requires a hybrid mesh with elements and bars")
    exit()

print("\nStep 2: Configuring finite element structure...")

# ========================================
# GEOMETRIC PARAMETERS OF THE STRUCTURE
# ========================================

print("\n=== GEOMETRIC PARAMETERS ===")

# Beam thickness (for continuous elements)
beam_thickness = 100.0          # mm - Beam/slab thickness
print(f"Beam thickness: {beam_thickness} mm")

# Steel cross-sectional area (for bars)
bar_diameter = 10.0         # mm - Diameter of reinforcement bars
bar_area = np.pi * (bar_diameter / 2) ** 2  # mm² - Area of one bar
# bar_area = 2  # mm² - Area of one bar

num_equivalent_bars = 2    # Number of equivalent bars per element
total_steel_area = bar_area * num_equivalent_bars  # mm² - Total steel area

print("Reinforcement steel configuration:")
print(f"  - Bar diameter: φ{bar_diameter} mm")
print(f"  - Area per bar: {bar_area:.1f} mm²")
print(f"  - Number of equivalent bars: {num_equivalent_bars}")
print(f"  - Total steel area: {total_steel_area:.1f} mm²")

# ========================================
# MATERIAL PROPERTIES
# ========================================

print("\n=== MATERIAL PROPERTIES ===")

# Elasticity moduli of materials
concrete_modulus = 35000.0     # MPa - Concrete Young's modulus for class C40/50
tension_modulus = 0.01 * concrete_modulus       # MPa - Concrete tension modulus
steel_modulus = 210000.0       # MPa - Steel Young's modulus
poisson = 0.2                 # Poisson's ratio

# Calculate axial stiffness considering the real cross-sectional area
# EA = E_steel × steel_area
steel_area_effective = bar_area * num_equivalent_bars  # use steel area per width of element
steel_stiffness = steel_modulus * steel_area_effective  # N = MPa × mm²

print("Material properties configured:")
print(f"  - Concrete modulus (Ec): {concrete_modulus} MPa")
print(f"  - Tension modulus (Et): {tension_modulus} MPa") 
print(f"  - Steel modulus (Es): {steel_modulus} MPa")
print(f"  - Steel stiffness (EA): {steel_stiffness:.0f} N")
print(f"  - Poisson coefficient: {poisson}")

# Typical range: 5-50 kN (5,000 - 50,000 N) for structural applications
point_load_magnitude = 45.0 / 1 * 1000  # [N] - Real applied point load Typical values: 5000-50000 N (5-50 kN)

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
# Note: The thickness is implicitly considered in 2D elements
# If you need variable thickness, it can be implemented as a property per element

fem = FiniteElementStructure(
    malha,
    Nu0=poisson,           # Poisson's ratio
    Ec=concrete_modulus,    # Concrete Young's modulus
    Et=tension_modulus,     # Concrete tension modulus
    EA=steel_stiffness       # Axial steel stiffness (already includes area)
)

P = PolyFilter(fem)

print("✓ FEM structure configured")
print(f"  - Continuous elements (NElem): {fem.NElem}")
print(f"  - Bars (NBars): {fem.NBars}")
print(f"  - Nodes (NNode): {fem.NNode}")
print(f"  - Free degrees of freedom: {len(fem.FreeDofs)}")

# Calculate volumes to check feasibility
total_area_continuous = sum(fem.ElemArea)
total_length_bars = sum(fem.LenBars)

# NEW APPROACH: Target steel volume based on reduction factor V_fs = 0.75
volume_continuous_fixed = total_area_continuous * continuous_density
volume_total_target = total_area_continuous * vol
volume_steel_max = total_area_continuous * max_steel_fraction  # STEEL LIMIT 6.4%
target_steel_volume = volume_steel_max * target_reduction_factor  # 75% of maximum steel


# Check if configuration is feasible
volume_available_bars = target_steel_volume

max_bar_density = volume_available_bars / total_length_bars

print(f"  - Target density for bars (V_fs=0.75): {max_bar_density:.3f}")

if max_bar_density > 1.0:
    print("✓ Feasible: Bars can achieve target density")
else:
    print(f"✓ Target achievable: Bar density will be {max_bar_density:.1%}")

print("\nStep 3: Configuring optimizer for bars only...")


# Custom material interpolation function for bars
def MatIntFncBar_Custom(z):
    """
    Custom material interpolation function for bars
    using the project's existing functions
    """
    return matIntFncBar.simp(z)
    # return matIntFnc_personalizado.simp_acero(z)


# Custom material interpolation function for continuous elements
def MatIntFncEl_Custom(z, penal):
    """
    Custom material interpolation function for continuous elements
    using the project's existing functions
    """
    return matIntFnc.simp(z, penal)
    # return matIntFnc_personalizado.simp_concreto(z, penal)


# Create optimizer for bars only with specific steel target based on V_fs = 0.75
class ConcreteSteelTopSeparate(ConcreteSteelTop):
    """
    Optimizer with SEPARATE volume constraints for concrete and steel
    - Concrete constraint: V_concrete = VolFrac - SteelTargetFrac (fixed)
    - Steel constraint: V_steel = SteelTargetFrac (optimized)
    """
    def __init__(self, VolFrac, P, MatIntFncEl, MatIntFncBar, SteelTargetFrac, ConcreteVolFrac=None, **kwargs):
        super().__init__(VolFrac, P, MatIntFncEl, MatIntFncBar, **kwargs)
        self.SteelTargetFrac = SteelTargetFrac  # Target steel fraction
        # If concrete volume fraction is not specified, calculate it
        self.ConcreteVolFrac = VolFrac
        
    def ConstraintFnc(self, E1, E2, V1, V2):
        """
        SEPARATE volume constraints for concrete and steel materials
        
        Returns:
        - Primary constraint (g): Steel volume constraint (for optimization)
        - Secondary constraint: Concrete volume constraint (informative)
        """
        
        fem = self.fem
        # Volume calculations
        total_volume_continuous = sum(fem.ElemArea * V1) * self.he # Current continuous volume
        total_volume_bars = sum(fem.LenBars * V2) * steel_area_effective # Current bars volume
        total_area = sum(fem.ElemArea) * self.he
        
        # Current fractions
        current_concrete_frac = total_volume_continuous / total_area
        current_steel_frac = total_volume_bars / total_area
        
        # SEPARATE CONSTRAINTS:
        
        # 1. CONCRETE CONSTRAINT 
        g_concrete = current_concrete_frac - self.ConcreteVolFrac
        
        # 2. STEEL CONSTRAINT
        g_steel = current_steel_frac - self.SteelTargetFrac
        
        
        # g = (sum(fem.ElemArea*V1)+sum(fem.LenBars * V2))/sum(fem.ElemArea) - self.VolFrac
        
        # Generate the global "g" for the structure as both constraints
        # Here we prioritize the steel constraint for optimization
        # g = g_steel + g_concrete * .25  # Concrete constraint is monitored but not optimized

        # SENSITIVITIES:
        
        # For concrete elements (fixed density case)
        dgdE1 = np.zeros(np.size(E1))
        dgdV1 = (fem.ElemArea * self.he) / total_area  # Sensitivity for concrete constraint
        
        # For steel bars (optimization variables)
        dgdE2 = np.zeros(np.size(E2))
        dgdV2 = (fem.LenBars * steel_area_effective) / total_area  # Sensitivity for steel constraint
        
        # Use steel constraint as primary constraint
        # g = g_steel + g_concrete * 0.0  # Concrete constraint is monitored but not optimized
        
        # return g, dgdE1, dgdV1, dgdE2, dgdV2
        return g_concrete, g_steel, dgdE1, dgdV1, dgdV2, dgdE2


# Calculate target steel fraction based on V_fs = 0.8
target_steel_fraction = max_steel_fraction * target_reduction_factor  # 6.4% * 0.8 = 5.12%

ACTIVE_DENSITY_THRESHOLD = 0.3  # 30% - threshold to consider bars as active
# Use the separate constraints optimizer
optimizer = ConcreteSteelTopSeparate(
    VolFrac=vol,
    P=P,
    MatIntFncEl=MatIntFncEl_Custom,
    MatIntFncBar=MatIntFncBar_Custom,
    SteelTargetFrac=target_steel_fraction,  # TARGET: 5.1% steel (80% of 6.4% max)
    ConcreteVolFrac=continuous_density,     # FIXED: 80% concrete
    zMin=0.001,    # Minimum density (avoid singularities)
    zMax=1.0,      # Maximum density
    Tol=0.01,      # Convergence tolerance
    MaxIter=100,   # Maximum number of iterations
    OCMove=0.2,    # Optimality criterion move limit
    OCEta=0.5,      # Optimality criterion eta parameter,
    penal=1.0,      # SIMP penalty factor (start with 3.0, can be increased later)
    he=beam_thickness,  # Element characteristic size (for filtering, if used)
    As=total_steel_area,  # Cross-sectional area for bars
    Threshold=ACTIVE_DENSITY_THRESHOLD  # Density threshold for removing bars (30%)
)

# Set the FEM model in the optimizer
optimizer.set_fem(
    fem=fem,
    continuous_density=continuous_density,  # FIXED density for continuous elements
    initial_bar_density=initial_bar_density # Initial density for bars
)

try:
    penal = optimizer.penal
    while penal <= 3.0:
        print(f'\\n--- PENALTY: {penal} ---')
        optimizer.penal = penal
        # optimizer.Opt()
        optimizer.OptWithSeparatedConstraints()
        
        penal += 1.0  # Increase penalty
    print("✓ Optimization completed")
    # remove bars with very low density
    # optimizer.remove_low_density_bars(threshold=0.1)

except Exception as e:
    print("❌ Optimization error:")
    print(e)
    exit()
    
# Results analysis
final_continuous_elements = optimizer.V1
final_bars = optimizer.V2

print("\\nFinal density analysis:")
print("Continuous elements (FIXED):")
print(f"  - Density: {np.mean(final_continuous_elements):.3f} (constant)")
print(f"  - All elements maintain density: {continuous_density}")

print("\\nBars (OPTIMIZED):")
print(f"  - Minimum density: {np.min(final_bars):.3f}")
print(f"  - Maximum density: {np.max(final_bars):.3f}")
print(f"  - Average density: {np.mean(final_bars):.3f}")

# show only bars actual values density, min and max
max_bar_density = np.max(final_bars)
min_bar_density = np.min(final_bars)
print(f"  - Bars density range: {min_bar_density:.3f} - {max_bar_density:.3f}")

# Reescale bar densities for visualization
scaled_bars = (final_bars - min_bar_density) / (max_bar_density - min_bar_density) if max_bar_density > min_bar_density else final_bars
optimizer.V2 = scaled_bars
final_bars = optimizer.V2  # Update final bars for visualization

# Define density threshold to consider bars as active
ACTIVE_DENSITY_THRESHOLD = 0.1  # 10% - threshold to consider bars as active

# Count active/inactive bars based on threshold
active_bars = np.sum(final_bars > ACTIVE_DENSITY_THRESHOLD)
inactive_bars = np.sum(final_bars <= ACTIVE_DENSITY_THRESHOLD)

print(f"\\n📊 BAR ANALYSIS (density threshold > {ACTIVE_DENSITY_THRESHOLD:.1f}):")
print(f"  - ACTIVE bars (>{ACTIVE_DENSITY_THRESHOLD:.1f}): {active_bars}/{len(final_bars)} ({active_bars/len(final_bars):.1%})")
print(f"  - Inactive bars (≤{ACTIVE_DENSITY_THRESHOLD:.1f}): {inactive_bars}/{len(final_bars)} ({inactive_bars/len(final_bars):.1%})")

# Additional analysis of active bars
if active_bars > 0:
    active_densities = final_bars[final_bars > ACTIVE_DENSITY_THRESHOLD]
    print(f"  - Average density ACTIVE bars: {np.mean(active_densities):.3f}")
    print(f"  - Minimum density ACTIVE bars: {np.min(active_densities):.3f}")
    print(f"  - Maximum density ACTIVE bars: {np.max(active_densities):.3f}")
    
    # Steel volume contribution only from active bars
    active_indices = final_bars > ACTIVE_DENSITY_THRESHOLD
    active_lengths = np.array(fem.LenBars)[active_indices]
    active_steel_volume = sum(active_lengths * active_densities)
    active_steel_fraction = active_steel_volume / sum(fem.ElemArea)
    
    print(f"  - Steel volume from ACTIVE bars: {active_steel_volume:.2f}")
    print(f"  - Steel fraction only ACTIVE bars: {active_steel_fraction:.1%}")
    
    # Density distribution in active bars
    density_ranges = [
        (0.1, 0.3, "Low"),
        (0.3, 0.6, "Medium"), 
        (0.6, 0.9, "High"),
        (0.9, 1.0, "Maximum")
    ]
    
    print("\\n📈 DENSITY DISTRIBUTION IN ACTIVE BARS:")
    for min_den, max_den, category in density_ranges:
        count = np.sum((active_densities >= min_den) & (active_densities < max_den))
        if min_den == 0.9:  # For the last range include 1.0
            count = np.sum((active_densities >= min_den) & (active_densities <= max_den))
        percentage = count / len(active_densities) * 100 if len(active_densities) > 0 else 0
        print(f"  - {category} density ({min_den:.1f}-{max_den:.1f}): {count} bars ({percentage:.1f}%)")

else:
    print(f"  ⚠️  No active bars with density > {ACTIVE_DENSITY_THRESHOLD:.1f}")
    print("     All bars have very low density - check configuration")

# Final volume verification vs V_fs = 0.75 target
final_continuous_volume = sum(fem.ElemArea * np.array(final_continuous_elements))
final_bars_volume = sum(fem.LenBars * np.array(final_bars))
final_total_volume = final_continuous_volume + final_bars_volume
final_volume_fraction = final_total_volume / sum(fem.ElemArea)
final_steel_fraction = final_bars_volume / sum(fem.ElemArea)

# Calculate achieved V_fs factor
vfs_achieved = final_steel_fraction / max_steel_fraction if max_steel_fraction > 0 else 0

print("\\nVolume verification (target V_fs = 0.75):")
print(f"  - Final continuous volume: {final_continuous_volume:.2f}")
print(f"  - Final bars volume (STEEL): {final_bars_volume:.2f}")
print(f"  - Final total volume: {final_total_volume:.2f}")
print(f"  - Total volume fraction: {final_volume_fraction:.3f}")
print(f"  - Final STEEL fraction: {final_steel_fraction:.3f}")
print(f"  - TARGET STEEL (V_fs=0.75): {target_steel_fraction:.3f}")
print(f"  - V_fs ACHIEVED: {vfs_achieved:.3f} (target: {target_reduction_factor:.3f})")

# V_fs target verification
vfs_error = abs(vfs_achieved - target_reduction_factor)
if vfs_error <= 0.05:  # 5% tolerance
    print(f"✅ TARGET ACHIEVED: V_fs = {vfs_achieved:.3f} (error: {vfs_error:.1%})")
else:
    print(f"⚠️  DEVIATION: V_fs = {vfs_achieved:.3f}, target = {target_reduction_factor:.3f} (error: {vfs_error:.1%})")
    if vfs_achieved < target_reduction_factor:
        print("   Final steel is lower than target - increase iterations or adjust tolerance")
    else:
        print("   Final steel is higher than target - check constraints")

print("\\nStep 4: Visualizing results...")

# Create visualization
try:
    
    # Use density threshold for visualization
    
    optimizer.polyPlot_2(tol=0.1)
    plt.suptitle(f'Bars-Only Optimization - Target V_fs = {target_reduction_factor}\\nFixed concrete ({continuous_density:.1%}) + Optimized steel ({target_steel_fraction:.1%})\\nActive bars (>{ACTIVE_DENSITY_THRESHOLD:.1f}): {active_bars}/{len(final_bars)}', 
                 fontsize=12, y=0.98)
    
    # Save figure
    output_dir = 'resultsHybridTop_only_bars'
    plt.savefig(f'{output_dir}/{FileName}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/{FileName}.svg', format='svg', bbox_inches='tight')
    
    print("✓ Graphics saved")
    print(f"  - PNG: {output_dir}/{FileName}.png")
    print(f"  - SVG: {output_dir}/{FileName}.svg")
    
    plt.show()
    
except Exception as e:
    print(f"⚠ Error creating visualization: {e}")

print("\\nStep 5: Saving results...")

# Save result
try:
    result = optimizer.save_result()
    
    # Save with pickle
    with open(f'resultsHybridTop_only_bars/{FileName}.pickle', 'wb') as file:
        pickle.dump(result, file)
    
    print("✓ Result saved")
    print(f"  - File: resultsHybridTop_only_bars/{FileName}.pickle")

except Exception as e:
    print(f"⚠ Error saving result: {e}")

print("\\n" + "="*60)
print("OPTIMIZATION COMPLETED - TARGET V_fs = 0.75")
print("="*60)
print("\\nSummary:")
print(f"✓ Concrete: fixed density {continuous_density:.1%}")
print(f"✓ Maximum steel allowed: {max_steel_fraction:.1%}")
print(f"✓ TARGET V_fs = {target_reduction_factor}: {target_steel_fraction:.1%}")
print(f"✓ V_fs ACHIEVED: {vfs_achieved:.3f}")
print(f"✓ ACTIVE bars (>{ACTIVE_DENSITY_THRESHOLD:.1f}): {active_bars}/{len(final_bars)} ({active_bars/len(final_bars):.1%})")
print(f"✓ Final steel fraction: {final_steel_fraction:.1%}")
if active_bars > 0:
    print(f"✓ Steel fraction ACTIVE bars: {active_steel_fraction:.1%}")
print(f"✓ Files saved in: resultsHybridTop/{FileName}.*")

# Conceptual comparison
print("\\n" + "="*60)
print("COMPARISON WITH COMPLETE OPTIMIZATION")
print("="*60)
print("\\nCOMPLETE optimization (traditional):")
print("  - Continuous elements: OPTIMIZED (can be removed)")
print("  - Bars: OPTIMIZED")
print("  - Result: completely optimized structure")
print("\\nBARS-ONLY optimization (this script - V_fs = 0.75):")
print("  - Continuous elements: FIXED DENSITY AT 100% (NOT removed)")
print("  - Bars: OPTIMIZED")
print(f"  - TARGET: Steel at {target_reduction_factor*100}% of maximum allowed")
print(f"  - GOAL: {target_steel_fraction:.1%} steel of total volume")
print("  - Result: optimized reinforcement with specific V_fs target")
print("\\nUse cases with V_fs = 0.75:")
print("  - Economic optimization: use 75% of maximum allowed steel")
print("  - Sustainable design: controlled material reduction")
print("  - Efficient reinforcement: maximum performance with less steel")
print("  - Specification compliance with target reduction factor")

# ADDITIONAL REPORT OF ACTIVE BARS
print("\\n" + "="*60)
print("DETAILED ACTIVE BARS REPORT")
print("="*60)

if active_bars > 0:
    print(f"\\n🔍 DETAILED ANALYSIS (threshold > {ACTIVE_DENSITY_THRESHOLD:.1f}):")
    print(f"  - Total bars in mesh: {len(final_bars)}")
    print(f"  - ACTIVE bars: {active_bars} ({active_bars/len(final_bars):.1%})")
    print(f"  - Inactive bars: {inactive_bars} ({inactive_bars/len(final_bars):.1%})")
    
    print(f"\\n📊 ACTIVE BARS STATISTICS:")
    print(f"  - Average density: {np.mean(active_densities):.3f}")
    print(f"  - Standard deviation: {np.std(active_densities):.3f}")
    print(f"  - Density range: {np.min(active_densities):.3f} - {np.max(active_densities):.3f}")
    
    print(f"\\n⚖️  STEEL VOLUME CONTRIBUTION:")
    print(f"  - Total steel volume: {final_bars_volume:.2f}")
    print(f"  - ACTIVE bars volume: {active_steel_volume:.2f}")
    print(f"  - ACTIVE bars contribution: {active_steel_volume/final_bars_volume:.1%} of total steel")
    
    # Design efficiency
    bars_efficiency = active_bars / len(final_bars)
    if bars_efficiency >= 0.7:
        print(f"\\n✅ HIGH EFFICIENCY: {bars_efficiency:.1%} of bars are active")
        print("   Design efficiently uses most available bars")
    elif bars_efficiency >= 0.4:
        print(f"\\n⚠️  MEDIUM EFFICIENCY: {bars_efficiency:.1%} of bars are active")
        print("   Bar distribution could be optimized")
    else:
        print(f"\\n❌ LOW EFFICIENCY: {bars_efficiency:.1%} of bars are active")
        print("   Consider reviewing mesh or optimization parameters")

else:
    print(f"\\n❌ PROBLEM: No active bars with density > {ACTIVE_DENSITY_THRESHOLD:.1f}")
    print("\\n🔧 SUGGESTIONS:")
    print(f"  - Reduce active density threshold (current: {ACTIVE_DENSITY_THRESHOLD:.1f})")
    print("  - Increase number of optimization iterations")
    print("  - Check steel constraint configuration")
    print("  - Review if mesh has sufficient available bars")

# Completion sound (optional)
try:
    winsound.Beep(1000, 500)  # 1000 Hz beep for 500 ms
except Exception:
    pass

print("\\nOptimization completed successfully!")

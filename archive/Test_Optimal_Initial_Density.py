"""
TEST: Find optimal initial bar density for faster convergence
Tests multiple initial densities and compares:
- Number of iterations to convergence
- Final objective value
- Convergence stability

Goal: Minimize total iterations while maintaining solution quality
"""

import numpy as np
import matplotlib.pyplot as plt
from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_only_optimizer import BarsOnlyTop
from hybridtoppy import matIntFncBar
import pickle
import time

# Fix for pickle loading
import sys
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridmesherpy.regular_hybrid_mesher import HybridMeshResult

print("="*70)
print("TEST: OPTIMAL INITIAL BAR DENSITY")
print("="*70)

# ========================================
# LOAD MESH (same as main script)
# ========================================
base_mesh_file = 'HybridMesh_Clean_lvl_3_300x100_300x80_e5_trss4x4'
beam_thickness = 100.0
vol = 1.0
continuous_density = 1.0
max_steel_fraction = 0.031
V_fs = 1.0

print("\nLoading mesh...")
hybrid_mesh_file = f'savedMeshersHybridMesher_new\\{base_mesh_file}.pickle'

try:
    pickle_in = open(hybrid_mesh_file, 'rb')   
    hybrid_result = pickle.load(pickle_in)  
    pickle_in.close()
    
    Node, Element, Supp, Load, Bars = hybrid_result.get()
    
    if isinstance(Element, list):
        Element = [np.array(elem, dtype=int) for elem in Element]
    if isinstance(Bars, list):
        Bars = np.array(Bars, dtype=int)
    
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
    print(f"✓ Mesh loaded: {len(malha.Element)} elements, {len(malha.Bars)} bars")
except Exception as e:
    print(f"❌ Error loading mesh: {e}")
    exit()

# ========================================
# GEOMETRIC AND MATERIAL PARAMETERS
# ========================================
beam_length = 300.0
beam_depth = 100.0
bar_diameter = 10.0
bar_area = np.pi * (bar_diameter / 2) ** 2
num_equivalent_bars = 2
total_steel_area = bar_area * num_equivalent_bars

concrete_modulus = 35000.0
tension_modulus = 0.01 * concrete_modulus
steel_modulus = 210000.0
poisson = 0.20
EA = steel_modulus * total_steel_area

# Scale loads
point_load_magnitude = 45.0 * 1000
Load_real = Load.copy()
for i in range(len(Load_real)):
    if Load_real[i, 1] != 0:
        Load_real[i, 1] = Load_real[i, 1] * point_load_magnitude
    if Load_real[i, 2] != 0:
        Load_real[i, 2] = Load_real[i, 2] * point_load_magnitude
malha.Load = Load_real

print(f"\n✓ Configuration: V_fs={V_fs}, max_steel={max_steel_fraction:.1%}")

# ========================================
# TEST DIFFERENT INITIAL DENSITIES
# ========================================

# Define test range: from very low to high
# Based on target (3.1%), test multiples from 0.5x to 5x
target_density = max_steel_fraction * V_fs

test_densities = [
    0.01,   # Very low (1%)
    0.02,   # Low (2%)
    0.03,   # Near target (3%)
    0.05,   # Above target (5%)
    0.10,   # 3x target (10%)
    0.20,   # 6x target (20%)
    0.30,   # 10x target (30%)
    0.50,   # 16x target (50%)
    0.70,   # Current setting (70%)
]

print(f"\n{'='*70}")
print(f"TESTING {len(test_densities)} INITIAL DENSITIES")
print(f"Target steel fraction: {target_density:.3f} ({target_density*100:.1f}%)")
print(f"{'='*70}")

results = []

for idx, init_density in enumerate(test_densities):
    print(f"\n{'─'*70}")
    print(f"TEST {idx+1}/{len(test_densities)}: Initial density = {init_density:.3f} ({init_density*100:.1f}%)")
    print(f"{'─'*70}")
    
    # Create fresh FEM for each test
    fem = FiniteElementStructure(
        malha,
        Nu0=poisson,
        Ec=concrete_modulus,
        Et=tension_modulus,
        EA=EA,
        thickness=beam_thickness
    )
    
    # Material interpolation function
    def MatIntFncBar_Custom(z, p=3):
        return matIntFncBar.simp_penalized(z, p=p)
    
    # Custom optimizer class (same as main script)
    class BarsOnlyTopSteelTarget(BarsOnlyTop):
        def __init__(self, VolFrac, MatIntFncBar, SteelTargetFrac, **kwargs):
            super().__init__(VolFrac, MatIntFncBar, **kwargs)
            self.SteelTargetFrac = SteelTargetFrac
            
        def ConstraintFnc(self, E1, E2, V1, V2):
            total_volume = sum(self.fem.ElemArea) * beam_thickness
            volume_continuous_3d = beam_length * beam_depth * beam_thickness
            total_volume_bars = sum(self.fem.LenBars * V2 * total_steel_area)
            g_steel = total_volume_bars / volume_continuous_3d - self.SteelTargetFrac
            g = g_steel
            dgdE1 = np.zeros(np.size(E1))
            dgdV1 = np.zeros(np.size(V1))
            dgdE2 = np.zeros(np.size(E2))
            dgdV2 = (self.fem.LenBars * total_steel_area) / volume_continuous_3d
            return g, dgdE1, dgdV1, dgdV2, dgdE2
    
    # Create optimizer
    target_steel_fraction = max_steel_fraction * V_fs
    
    optimizer = BarsOnlyTopSteelTarget(
        VolFrac=vol,
        MatIntFncBar=MatIntFncBar_Custom,
        SteelTargetFrac=target_steel_fraction,
        zMin=0.001,
        zMax=1.0,
        Tol=0.01,
        MaxIter=300,  # Same as main script
        penal=1,  # Start with p=1
        OCMove=0.05,
        OCEta=0.5,
        he=beam_thickness,
        As=total_steel_area,
        Threshold=0.29
    )
    
    optimizer.set_fem(
        fem=fem,
        continuous_density=continuous_density,
        initial_bar_density=init_density
    )
    
    # Run optimization with continuation
    total_iterations = 0
    start_time = time.time()
    
    try:
        for penal in [1, 2, 3]:
            print(f"\n  Stage p={penal}:")
            optimizer.penal = penal
            optimizer.Opt(method=[1, 10, 5])
            
            stage_iters = len(optimizer.convergence_history)
            total_iterations += stage_iters
            print(f"    Iterations: {stage_iters}")
        
        elapsed_time = time.time() - start_time
        
        # Get final results
        final_objective = optimizer.objective_history[-1]
        final_constraint = optimizer.constraint_history[-1]
        converged = optimizer.convergence_history[-1] <= optimizer.Tol * (optimizer.zMax - optimizer.zMin)
        
        # Count active bars
        active_bars = np.sum(optimizer.z2 > 0.7)
        
        # Store results
        result = {
            'initial_density': init_density,
            'total_iterations': total_iterations,
            'elapsed_time': elapsed_time,
            'final_objective': final_objective,
            'final_constraint': abs(final_constraint),
            'converged': converged,
            'active_bars': active_bars,
        }
        results.append(result)
        
        print(f"\n  ✓ COMPLETED:")
        print(f"    Total iterations: {total_iterations}")
        print(f"    Time: {elapsed_time:.1f}s")
        print(f"    Objective: {final_objective:.4e}")
        print(f"    Active bars: {active_bars}")
        print(f"    Converged: {'Yes' if converged else 'No'}")
        
    except Exception as e:
        print(f"\n  ❌ FAILED: {e}")
        result = {
            'initial_density': init_density,
            'total_iterations': -1,
            'elapsed_time': -1,
            'final_objective': np.inf,
            'final_constraint': np.inf,
            'converged': False,
            'active_bars': -1,
        }
        results.append(result)

# ========================================
# ANALYZE RESULTS
# ========================================
print(f"\n\n{'='*70}")
print("RESULTS SUMMARY")
print(f"{'='*70}")

# Create comparison table
print(f"\n{'Init Density':<15} {'Total Iters':<15} {'Time (s)':<12} {'Objective':<15} {'Active Bars':<12} {'Status'}")
print(f"{'─'*15} {'─'*15} {'─'*12} {'─'*15} {'─'*12} {'─'*10}")

for r in results:
    status = "✓ Conv" if r['converged'] else "✗ MaxIter"
    if r['total_iterations'] < 0:
        status = "✗ Failed"
    
    print(f"{r['initial_density']:>6.3f} ({r['initial_density']*100:>5.1f}%) "
          f"{r['total_iterations']:>13} "
          f"{r['elapsed_time']:>10.1f} "
          f"{r['final_objective']:>13.4e} "
          f"{r['active_bars']:>10} "
          f"{status}")

# Find best result (minimum iterations among converged)
converged_results = [r for r in results if r['converged'] and r['total_iterations'] > 0]

if converged_results:
    best_result = min(converged_results, key=lambda x: x['total_iterations'])
    
    print(f"\n{'='*70}")
    print("🏆 OPTIMAL INITIAL DENSITY")
    print(f"{'='*70}")
    print(f"Best initial density: {best_result['initial_density']:.3f} ({best_result['initial_density']*100:.1f}%)")
    print(f"Total iterations: {best_result['total_iterations']}")
    print(f"Time: {best_result['elapsed_time']:.1f}s")
    print(f"Active bars: {best_result['active_bars']}")
    
    # Compare with current (0.7)
    current_result = next((r for r in results if abs(r['initial_density'] - 0.7) < 0.01), None)
    if current_result and current_result['total_iterations'] > 0:
        iter_reduction = (current_result['total_iterations'] - best_result['total_iterations']) / current_result['total_iterations'] * 100
        time_reduction = (current_result['elapsed_time'] - best_result['elapsed_time']) / current_result['elapsed_time'] * 100
        
        print(f"\n📊 IMPROVEMENT vs current (0.7):")
        print(f"  Iteration reduction: {iter_reduction:.1f}%")
        print(f"  Time reduction: {time_reduction:.1f}%")
    
    # Recommendation
    print(f"\n💡 RECOMMENDATION:")
    print(f"  Update your script:")
    print(f"  initial_bar_density = {best_result['initial_density']:.3f}  # Optimal for your problem")
    print(f"  (Currently using: 0.7)")
    
    # Rule of thumb
    ratio = best_result['initial_density'] / target_density
    print(f"\n📐 RULE OF THUMB for this problem:")
    print(f"  optimal_initial ≈ {ratio:.1f} × target_steel_fraction")
    print(f"  optimal_initial ≈ {ratio:.1f} × {target_density:.3f} = {best_result['initial_density']:.3f}")

# ========================================
# VISUALIZATION
# ========================================
print(f"\n{'='*70}")
print("Creating visualization...")
print(f"{'='*70}")

valid_results = [r for r in results if r['total_iterations'] > 0]

if len(valid_results) > 1:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Initial Bar Density Impact on Convergence', fontsize=14, fontweight='bold')
    
    densities = [r['initial_density'] for r in valid_results]
    iterations = [r['total_iterations'] for r in valid_results]
    times = [r['elapsed_time'] for r in valid_results]
    objectives = [r['final_objective'] for r in valid_results]
    active_bars = [r['active_bars'] for r in valid_results]
    
    # Plot 1: Iterations vs Initial Density
    ax1 = axes[0, 0]
    ax1.plot(densities, iterations, 'o-', linewidth=2, markersize=8, color='steelblue')
    if best_result:
        ax1.plot(best_result['initial_density'], best_result['total_iterations'], 
                'r*', markersize=20, label='Optimal', zorder=5)
    ax1.axvline(target_density, color='green', linestyle='--', alpha=0.5, label=f'Target ({target_density:.3f})')
    ax1.axvline(0.7, color='orange', linestyle='--', alpha=0.5, label='Current (0.7)')
    ax1.set_xlabel('Initial Bar Density', fontsize=11)
    ax1.set_ylabel('Total Iterations (p=1→2→3)', fontsize=11)
    ax1.set_title('Convergence Speed', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Time vs Initial Density
    ax2 = axes[0, 1]
    ax2.plot(densities, times, 'o-', linewidth=2, markersize=8, color='coral')
    if best_result:
        ax2.plot(best_result['initial_density'], best_result['elapsed_time'], 
                'r*', markersize=20, label='Optimal', zorder=5)
    ax2.axvline(target_density, color='green', linestyle='--', alpha=0.5, label=f'Target ({target_density:.3f})')
    ax2.axvline(0.7, color='orange', linestyle='--', alpha=0.5, label='Current (0.7)')
    ax2.set_xlabel('Initial Bar Density', fontsize=11)
    ax2.set_ylabel('Computation Time (s)', fontsize=11)
    ax2.set_title('Computational Efficiency', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: Final Objective vs Initial Density
    ax3 = axes[1, 0]
    ax3.plot(densities, objectives, 'o-', linewidth=2, markersize=8, color='purple')
    if best_result:
        ax3.plot(best_result['initial_density'], best_result['final_objective'], 
                'r*', markersize=20, label='Optimal', zorder=5)
    ax3.axvline(target_density, color='green', linestyle='--', alpha=0.5, label=f'Target ({target_density:.3f})')
    ax3.axvline(0.7, color='orange', linestyle='--', alpha=0.5, label='Current (0.7)')
    ax3.set_xlabel('Initial Bar Density', fontsize=11)
    ax3.set_ylabel('Final Objective (Compliance)', fontsize=11)
    ax3.set_title('Solution Quality', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    # Plot 4: Active Bars vs Initial Density
    ax4 = axes[1, 1]
    ax4.plot(densities, active_bars, 'o-', linewidth=2, markersize=8, color='green')
    if best_result:
        ax4.plot(best_result['initial_density'], best_result['active_bars'], 
                'r*', markersize=20, label='Optimal', zorder=5)
    ax4.axvline(target_density, color='green', linestyle='--', alpha=0.5, label=f'Target ({target_density:.3f})')
    ax4.axvline(0.7, color='orange', linestyle='--', alpha=0.5, label='Current (0.7)')
    ax4.set_xlabel('Initial Bar Density', fontsize=11)
    ax4.set_ylabel('Number of Active Bars (ρ>0.7)', fontsize=11)
    ax4.set_title('Final Topology', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'resultsHybridTop_two_loads_simply_supp_beam/Initial_Density_Optimization_Analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Figure saved: {output_file}")
    
    plt.show()

print("\n" + "="*70)
print("TEST COMPLETED")
print("="*70)

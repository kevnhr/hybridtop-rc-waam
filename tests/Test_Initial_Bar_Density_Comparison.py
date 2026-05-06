"""
=== COMPARATIVE TEST: INITIAL BAR DENSITY VALUES ===
Script to test different initial_bar_density values and find the optimal one
Tests multiple values and compares:
- Convergence speed (iterations)
- Final objective value
- Computational time
- Final volume achieved
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import sys
from pathlib import Path

# Fix for pickle loading
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_only_optimizer import BarsOnlyTop
from hybridtoppy import matIntFncBar
from hybridmesherpy.regular_hybrid_mesher import HybridMeshResult

# ========================================
# COMMON CONFIGURATION (same for all tests)
# ========================================

print("="*80)
print(" TESTING DIFFERENT INITIAL_BAR_DENSITY VALUES")
print("="*80)

# Test configuration
base_mesh_file = 'HybridMesh_Clean_lvl_2_300x100_300x80_e5_trss4x4'
beam_thickness = 100.0
vol = 1.0
continuous_density = 1.0
max_steel_fraction = 0.031
V_fs = 0.8
target_steel_fraction = max_steel_fraction * V_fs

# Material properties
poisson = 0.2
concrete_modulus = 35000.0
tension_modulus = 0.01 * concrete_modulus
steel_modulus = 200000.0
bar_diameter = 10.0
num_equivalent_bars = 2
bar_area = np.pi * (bar_diameter / 2) ** 2
total_steel_area = bar_area * num_equivalent_bars
EA = steel_modulus * total_steel_area
point_load_magnitude = 45.0 * 1000

# Optimizer parameters
ACTIVE_DENSITY_THRESHOLD = 0.29
PENAL_INITIAL = 1.0  # Starting penalization (linear)
PENAL_TARGET = 3.0   # Target penalization for SIMP (E = rho^PENAL)
PENAL_INCREMENT = 1.0  # Increment per continuation step
USE_CONTINUATION = True  # Enable/disable continuation scheme
optimizer_params = {
    'zMin': 0.001,
    'zMax': 1.0,
    'Tol': 0.01,
    'MaxIter': 300,
    'OCMove': 0.05,
    'OCEta': 0.5,
    'he': beam_thickness,
    'As': total_steel_area,
    'Threshold': ACTIVE_DENSITY_THRESHOLD,
    'penal': PENAL_INITIAL  # Start with initial penal
}

# Values to test
initial_density_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0]

print(f"\nTest configuration:")
print(f"  - Target steel fraction: {target_steel_fraction*100:.2f}% (V_fs = {V_fs})")
print(f"  - Max iterations: {optimizer_params['MaxIter']}")
print(f"  - Tolerance: {optimizer_params['Tol']}")
print(f"  - OCMove: {optimizer_params['OCMove']}")
if USE_CONTINUATION:
    print(f"  - Penalization (continuation): {PENAL_INITIAL} → {PENAL_TARGET} (increment: {PENAL_INCREMENT})")
else:
    print(f"  - Penalization factor (fixed): {PENAL_TARGET}")
print(f"  - Testing {len(initial_density_values)} different initial_bar_density values")
print(f"\nValues to test: {initial_density_values}")

# ========================================
# LOAD MESH (only once)
# ========================================

print("\n" + "-"*80)
print("Loading mesh...")
hybrid_mesh_file = f'savedMeshersHybridMesher_new\\{base_mesh_file}.pickle'

try:
    with open(hybrid_mesh_file, 'rb') as pickle_in:
        hybrid_result = pickle.load(pickle_in)
    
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
    
    malha_base = CompatibleMesh(Node, Element, Supp, Load, Bars)
    
    print(f"✓ Mesh loaded: {len(Element)} elements, {len(Bars)} bars")
    
except Exception as e:
    print(f"❌ Error loading mesh: {e}")
    exit()

# Scale loads
Load_real = Load.copy()
for i in range(len(Load_real)):
    if Load_real[i, 1] != 0:
        Load_real[i, 1] = Load_real[i, 1] * point_load_magnitude
    if Load_real[i, 2] != 0:
        Load_real[i, 2] = Load_real[i, 2] * point_load_magnitude

# ========================================
# MATERIAL INTERPOLATION FUNCTION
# ========================================

def MatIntFncBar_Custom(z, p=3):
    """
    Penalized SIMP for steel bars
    E = z^p (stiffness penalized to push toward 0/1)
    V = z (volume linearly proportional to density)
    """
    return matIntFncBar.simp_penalized(z, p)

# ========================================
# CUSTOM OPTIMIZER CLASS
# ========================================

class BarsOnlyTopSteelTarget(BarsOnlyTop):
    def __init__(self, VolFrac, MatIntFncBar, SteelTargetFrac, **kwargs):
        super().__init__(VolFrac, MatIntFncBar, **kwargs)
        self.SteelTargetFrac = SteelTargetFrac
        
    def ConstraintFnc(self, E1, E2, V1, V2):
        total_volume = sum(self.fem.ElemArea) * beam_thickness
        total_volume_bars = sum(self.fem.LenBars * V2 * total_steel_area)
        g = (total_volume_bars / total_volume) - self.SteelTargetFrac
        
        dgdE1 = np.zeros(np.size(E1))
        dgdV1 = np.zeros(np.size(V1))
        dgdE2 = np.zeros(np.size(E2))
        dgdV2 = (self.fem.LenBars * total_steel_area) / total_volume
        
        return g, dgdE1, dgdV1, dgdV2, dgdE2

# ========================================
# RUN TESTS
# ========================================

results = []

print("\n" + "="*80)
print(" RUNNING OPTIMIZATION TESTS")
print("="*80)

for idx, initial_density in enumerate(initial_density_values):
    print(f"\n{'='*80}")
    print(f" TEST {idx+1}/{len(initial_density_values)}: initial_bar_density = {initial_density}")
    print(f"{'='*80}")
    
    # Create fresh mesh copy for this test
    malha = CompatibleMesh(
        Node.copy(), 
        [elem.copy() for elem in Element],
        Supp.copy(),
        Load_real.copy(),
        Bars.copy()
    )
    
    # Create FEM structure
    fem = FiniteElementStructure(
        malha,
        Nu0=poisson,
        Ec=concrete_modulus,
        Et=tension_modulus,
        EA=EA,
        thickness=beam_thickness
    )
    fem.Load = Load_real
    
    # Create optimizer
    optimizer = BarsOnlyTopSteelTarget(
        VolFrac=vol,
        MatIntFncBar=MatIntFncBar_Custom,
        SteelTargetFrac=target_steel_fraction,
        **optimizer_params
    )
    
    # Initialize with test value
    optimizer.set_fem(
        fem=fem,
        continuous_density=continuous_density,
        initial_bar_density=initial_density
    )
    
    # Run optimization and measure time
    print(f"\nStarting optimization with initial_bar_density = {initial_density}...")
    if USE_CONTINUATION:
        print(f"Using continuation scheme: penal {PENAL_INITIAL} → {PENAL_TARGET}")
    else:
        optimizer.penal = PENAL_TARGET
        print(f"Using fixed penalization: penal = {PENAL_TARGET}")
    
    start_time = time.time()
    
    try:
        if USE_CONTINUATION:
            # Continuation scheme: gradually increase penalization
            current_penal = PENAL_INITIAL
            total_iterations = 0
            
            while current_penal < PENAL_TARGET:
                optimizer.penal = current_penal
                print(f"  → Running with penal = {current_penal:.1f}...")
                
                # Run optimization step
                optimizer.Opt(method=[1, 10, 5])
                
                # Track iterations
                if hasattr(optimizer, 'convergence_history'):
                    step_iterations = len(optimizer.convergence_history)
                    total_iterations += step_iterations
                    print(f"     Completed in {step_iterations} iterations")
                
                # Increment penalization
                current_penal += PENAL_INCREMENT
            
            # Final run with target penalization
            optimizer.penal = PENAL_TARGET
            print(f"  → Final run with penal = {PENAL_TARGET}...")
            optimizer.Opt(method=[1, 10, 5])
            if hasattr(optimizer, 'convergence_history'):
                step_iterations = len(optimizer.convergence_history)
                total_iterations += step_iterations
                print(f"     Completed in {step_iterations} iterations")
            
            num_iterations = total_iterations
        else:
            # Standard optimization without continuation
            optimizer.Opt(method=[1, 10, 5])
            num_iterations = len(optimizer.convergence_history) if hasattr(optimizer, 'convergence_history') else 0
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        # Extract results
        final_bars = optimizer.z2
        final_objective = optimizer.objective_history[-1] if hasattr(optimizer, 'objective_history') else None
        final_constraint = optimizer.constraint_history[-1] if hasattr(optimizer, 'constraint_history') else None
        final_change = optimizer.convergence_history[-1] if hasattr(optimizer, 'convergence_history') else None
        
        # Calculate final volumes
        final_bars_volume = sum(fem.LenBars * np.array(final_bars)) * total_steel_area
        total_volume = sum(fem.ElemArea) * beam_thickness
        final_steel_fraction = final_bars_volume / total_volume
        vfs_achieved = final_steel_fraction / max_steel_fraction
        
        # Count active bars
        active_bars = len(final_bars)
        highly_active = np.sum(final_bars > 0.7)
        
        converged = final_change <= optimizer_params['Tol'] if final_change is not None else False
        
        result = {
            'initial_density': initial_density,
            'iterations': num_iterations,
            'time': elapsed_time,
            'final_objective': final_objective,
            'final_constraint': final_constraint,
            'final_change': final_change,
            'final_steel_fraction': final_steel_fraction,
            'vfs_achieved': vfs_achieved,
            'active_bars': active_bars,
            'highly_active_bars': highly_active,
            'converged': converged,
            'success': True,
            'penal_used': PENAL_TARGET,  # Record final penalization used
            'continuation_used': USE_CONTINUATION,  # Record if continuation was used
            'optimizer': optimizer,  # Store optimizer for plotting
            'fem': fem,  # Store FEM for reference
            'malha': malha  # Store malha for mesh geometry access
        }
        
        print(f"\n✓ Optimization completed successfully!")
        print(f"  - Iterations: {num_iterations}")
        print(f"  - Time: {elapsed_time:.2f} seconds")
        print(f"  - Converged: {'YES' if converged else 'NO'}")
        print(f"  - Final change: {final_change:.6f}")
        print(f"  - Final objective: {final_objective:.4e}")
        print(f"  - Steel fraction achieved: {final_steel_fraction:.4f} (target: {target_steel_fraction:.4f})")
        print(f"  - V_fs achieved: {vfs_achieved:.3f}")
        print(f"  - Active bars: {active_bars} (highly active: {highly_active})")
        
    except Exception as e:
        print(f"\n❌ Optimization failed: {e}")
        result = {
            'initial_density': initial_density,
            'iterations': 0,
            'time': 0,
            'final_objective': None,
            'final_constraint': None,
            'final_change': None,
            'final_steel_fraction': None,
            'vfs_achieved': None,
            'active_bars': 0,
            'highly_active_bars': 0,
            'converged': False,
            'success': False,
            'error': str(e)
        }
    
    results.append(result)

# ========================================
# ANALYZE AND COMPARE RESULTS
# ========================================

print("\n" + "="*80)
print(" COMPARATIVE RESULTS ANALYSIS")
print("="*80)

# Create results table
successful_results = [r for r in results if r['success']]

if len(successful_results) == 0:
    print("\n❌ No successful optimizations to compare!")
    exit()

print(f"\n{'Initial Density':<16} {'Iterations':<12} {'Time (s)':<10} {'Converged':<11} {'V_fs':<8} {'Error vs Target':<16}")
print("-"*80)

for r in successful_results:
    converged_str = "✓" if r['converged'] else "✗"
    error = abs(r['vfs_achieved'] - V_fs) if r['vfs_achieved'] is not None else float('inf')
    print(f"{r['initial_density']:<16.2f} {r['iterations']:<12d} {r['time']:<10.2f} {converged_str:<11} {r['vfs_achieved']:<8.3f} {error:<16.4f}")

# Find best result
print("\n" + "-"*80)
print(" RANKING BY DIFFERENT CRITERIA")
print("-"*80)

# Sort by iterations (fastest convergence)
sorted_by_iterations = sorted(successful_results, key=lambda x: x['iterations'])
print(f"\n🏆 FASTEST CONVERGENCE (fewest iterations):")
for i, r in enumerate(sorted_by_iterations[:3]):
    print(f"  {i+1}. initial_density = {r['initial_density']:.2f} → {r['iterations']} iterations")

# Sort by time
sorted_by_time = sorted(successful_results, key=lambda x: x['time'])
print(f"\n⏱️  FASTEST EXECUTION TIME:")
for i, r in enumerate(sorted_by_time[:3]):
    print(f"  {i+1}. initial_density = {r['initial_density']:.2f} → {r['time']:.2f} seconds")

# Sort by accuracy (closest to target V_fs)
sorted_by_accuracy = sorted(successful_results, key=lambda x: abs(x['vfs_achieved'] - V_fs))
print(f"\n🎯 MOST ACCURATE (closest to target V_fs = {V_fs}):")
for i, r in enumerate(sorted_by_accuracy[:3]):
    error = abs(r['vfs_achieved'] - V_fs)
    print(f"  {i+1}. initial_density = {r['initial_density']:.2f} → V_fs = {r['vfs_achieved']:.3f} (error: {error:.4f})")

# Overall recommendation (considering all factors)
print(f"\n" + "="*80)
print(" FINAL RECOMMENDATION")
print("="*80)

# Score each result (lower is better)
for r in successful_results:
    # Normalize scores (0-1 range)
    max_iter = max([x['iterations'] for x in successful_results])
    max_time = max([x['time'] for x in successful_results])
    
    iter_score = r['iterations'] / max_iter
    time_score = r['time'] / max_time
    accuracy_score = abs(r['vfs_achieved'] - V_fs) / 0.2  # Normalize by 0.2 range
    convergence_bonus = 0.0 if r['converged'] else 0.3  # Penalty if not converged
    
    # Weighted score (iterations: 40%, time: 30%, accuracy: 30%)
    r['overall_score'] = (0.4 * iter_score + 0.3 * time_score + 0.3 * accuracy_score + convergence_bonus)

best_result = min(successful_results, key=lambda x: x['overall_score'])

print(f"\n🌟 RECOMMENDED VALUE: initial_bar_density = {best_result['initial_density']:.2f}")
print(f"\n   Performance metrics:")
print(f"   - Iterations: {best_result['iterations']}")
print(f"   - Time: {best_result['time']:.2f} seconds")
print(f"   - Converged: {'YES ✓' if best_result['converged'] else 'NO ✗'}")
print(f"   - V_fs achieved: {best_result['vfs_achieved']:.3f} (target: {V_fs})")
print(f"   - Error: {abs(best_result['vfs_achieved'] - V_fs):.4f}")
print(f"   - Active bars: {best_result['active_bars']} (highly active: {best_result['highly_active_bars']})")
print(f"   - Overall score: {best_result['overall_score']:.3f} (lower is better)")

# ========================================
# BEAM TOPOLOGY VISUALIZATION FOR EACH CASE
# ========================================

print("\n" + "-"*80)
print("Creating individual beam topology plots...")

# Create individual plots for each successful optimization
output_dir = Path('resultsHybridTop_two_loads_simply_supp_beam')
output_dir.mkdir(exist_ok=True)

for r in successful_results:
    fig_beam = plt.figure(figsize=(12, 6))
    
    try:
        # Use the stored optimizer to generate the plot
        r['optimizer'].polyPlot()
        
        # Add custom title with metrics
        penal_info = f"penal = {r['penal_used']:.1f}"
        if r['continuation_used']:
            penal_info += f" (continuation)"
        
        plt.suptitle(
            f'Optimized Topology: initial_bar_density = {r["initial_density"]:.2f} | {penal_info}\n' +
            f'Iterations: {r["iterations"]} | Time: {r["time"]:.1f}s | ' +
            f'V_fs: {r["vfs_achieved"]:.3f} (target: {V_fs}) | ' +
            f'Active bars: {r["active_bars"]} (highly active: {r["highly_active_bars"]})',
            fontsize=11, y=0.98
        )
        
        # Save individual plot
        beam_plot_file = output_dir / f'Beam_Topology_InitDensity_{r["initial_density"]:.2f}.png'
        plt.savefig(beam_plot_file, dpi=300, bbox_inches='tight')
        plt.close(fig_beam)
        
        print(f"  ✓ Saved beam plot: {beam_plot_file.name}")
        
    except Exception as e:
        print(f"  ⚠️ Could not create beam plot for density {r['initial_density']:.2f}: {e}")
        plt.close(fig_beam)

# ========================================
# CREATE COMBINED COMPARISON FIGURE
# ========================================

print("\nCreating combined comparison figure with beam topologies...")

# Calculate grid layout for beam subplots
n_cases = len(successful_results)
n_cols = min(3, n_cases)  # Max 3 columns
n_rows = int(np.ceil(n_cases / n_cols))

fig_combined = plt.figure(figsize=(6*n_cols, 4*n_rows + 8))
gs = fig_combined.add_gridspec(n_rows + 2, n_cols, hspace=0.4, wspace=0.3)

# Title for the entire figure
penal_title = f"penal={PENAL_TARGET:.1f}"
if USE_CONTINUATION:
    penal_title += f" with continuation ({PENAL_INITIAL:.1f}→{PENAL_TARGET:.1f})"
fig_combined.suptitle(f'Comparative Analysis: Initial Bar Density Impact on Beam Topology ({penal_title})', 
                      fontsize=14, fontweight='bold', y=0.98)

# Create beam topology subplots
for idx, r in enumerate(successful_results):
    row = idx // n_cols
    col = idx % n_cols
    
    ax_beam = fig_combined.add_subplot(gs[row, col])
    
    try:
        # Get mesh and bar data from stored optimizer
        opt = r['optimizer']
        fem = r['fem']
        malha = r['malha']
        
        # Plot continuous elements (use malha, not fem)
        for i, elem_nodes in enumerate(malha.Element):
            coords = malha.Node[elem_nodes, :]
            poly = plt.Polygon(coords, facecolor='lightgray', edgecolor='black', 
                             linewidth=0.5, alpha=0.7)
            ax_beam.add_patch(poly)
        
        # Plot bars with color based on density (use malha for bars and nodes)
        if hasattr(opt, 'z2') and len(opt.z2) > 0:
            for bar_idx, bar_nodes in enumerate(malha.Bars):
                if bar_idx < len(opt.z2):
                    bar_density = opt.z2[bar_idx]
                    
                    # Only plot bars above threshold
                    if bar_density > 0.1:
                        x_coords = [malha.Node[bar_nodes[0], 0], malha.Node[bar_nodes[1], 0]]
                        y_coords = [malha.Node[bar_nodes[0], 1], malha.Node[bar_nodes[1], 1]]
                        
                        # Color based on density
                        if bar_density > 0.7:
                            color = 'red'
                            linewidth = 2.5
                            alpha = 0.9
                        elif bar_density > 0.4:
                            color = 'orange'
                            linewidth = 2.0
                            alpha = 0.7
                        else:
                            color = 'yellow'
                            linewidth = 1.5
                            alpha = 0.5
                        
                        ax_beam.plot(x_coords, y_coords, color=color, 
                                   linewidth=linewidth, alpha=alpha, zorder=10)
        
        # Set axis properties
        ax_beam.set_aspect('equal')
        ax_beam.set_xlabel('X [mm]', fontsize=9)
        ax_beam.set_ylabel('Y [mm]', fontsize=9)
        ax_beam.set_title(
            f'ρ₀ = {r["initial_density"]:.2f}\n' +
            f'{r["iterations"]} iter, {r["time"]:.1f}s\n' +
            f'V_fs = {r["vfs_achieved"]:.3f}',
            fontsize=10, fontweight='bold'
        )
        ax_beam.grid(True, alpha=0.3)
        ax_beam.tick_params(labelsize=8)
        
    except Exception as e:
        ax_beam.text(0.5, 0.5, f'Plot error\n{str(e)[:50]}', 
                    ha='center', va='center', transform=ax_beam.transAxes)
        ax_beam.set_title(f'ρ₀ = {r["initial_density"]:.2f}\n(error)', fontsize=10)

# Add legend at the bottom
legend_ax = fig_combined.add_subplot(gs[n_rows:, :])
legend_ax.axis('off')
legend_elements = [
    plt.Line2D([0], [0], color='red', linewidth=2.5, label='High density (ρ > 0.7)'),
    plt.Line2D([0], [0], color='orange', linewidth=2.0, label='Medium density (0.4 < ρ ≤ 0.7)'),
    plt.Line2D([0], [0], color='yellow', linewidth=1.5, label='Low density (0.1 < ρ ≤ 0.4)'),
    plt.Polygon([[0,0]], facecolor='lightgray', edgecolor='black', label='Concrete elements (fixed)')
]
legend_ax.legend(handles=legend_elements, loc='center', ncol=4, fontsize=10, frameon=True)

# Save combined beam figure
combined_beam_file = output_dir / 'Combined_Beam_Topologies_Comparison.png'
plt.savefig(combined_beam_file, dpi=300, bbox_inches='tight')
print(f"✓ Combined beam plot saved: {combined_beam_file}")
plt.close(fig_combined)

# ========================================
# VISUALIZATION - METRICS COMPARISON
# ========================================

print("\nCreating metrics comparison plots...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
penal_title = f"penal={PENAL_TARGET:.1f}"
if USE_CONTINUATION:
    penal_title += f" with continuation"
fig.suptitle(f'Comparative Analysis: Initial Bar Density Impact - Performance Metrics ({penal_title})', 
             fontsize=14, fontweight='bold')

# Plot 1: Iterations vs Initial Density
ax1 = axes[0, 0]
densities = [r['initial_density'] for r in successful_results]
iterations = [r['iterations'] for r in successful_results]
colors = ['green' if r['converged'] else 'orange' for r in successful_results]
ax1.scatter(densities, iterations, c=colors, s=100, alpha=0.7, edgecolors='black')
ax1.plot(densities, iterations, 'b--', alpha=0.3)
ax1.axhline(y=best_result['iterations'], color='red', linestyle=':', label=f'Best: {best_result["iterations"]} iter')
ax1.axvline(x=best_result['initial_density'], color='red', linestyle=':', alpha=0.5)
ax1.set_xlabel('Initial Bar Density', fontsize=11)
ax1.set_ylabel('Iterations to Converge', fontsize=11)
ax1.set_title('Convergence Speed', fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2: Time vs Initial Density
ax2 = axes[0, 1]
times = [r['time'] for r in successful_results]
ax2.scatter(densities, times, c=colors, s=100, alpha=0.7, edgecolors='black')
ax2.plot(densities, times, 'b--', alpha=0.3)
ax2.axhline(y=best_result['time'], color='red', linestyle=':', label=f'Best: {best_result["time"]:.1f} s')
ax2.axvline(x=best_result['initial_density'], color='red', linestyle=':', alpha=0.5)
ax2.set_xlabel('Initial Bar Density', fontsize=11)
ax2.set_ylabel('Computation Time (seconds)', fontsize=11)
ax2.set_title('Execution Time', fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

# Plot 3: V_fs Achieved vs Initial Density
ax3 = axes[1, 0]
vfs_values = [r['vfs_achieved'] for r in successful_results]
ax3.scatter(densities, vfs_values, c=colors, s=100, alpha=0.7, edgecolors='black')
ax3.plot(densities, vfs_values, 'b--', alpha=0.3)
ax3.axhline(y=V_fs, color='green', linestyle='-', linewidth=2, label=f'Target V_fs = {V_fs}')
ax3.axvline(x=best_result['initial_density'], color='red', linestyle=':', alpha=0.5, label=f'Best: {best_result["initial_density"]:.2f}')
ax3.fill_between([min(densities), max(densities)], [V_fs-0.05]*2, [V_fs+0.05]*2, alpha=0.2, color='green', label='±5% tolerance')
ax3.set_xlabel('Initial Bar Density', fontsize=11)
ax3.set_ylabel('V_fs Achieved', fontsize=11)
ax3.set_title('Target Achievement', fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend()

# Plot 4: Overall Score
ax4 = axes[1, 1]
scores = [r['overall_score'] for r in successful_results]
bars = ax4.bar(range(len(successful_results)), scores, color=colors, alpha=0.7, edgecolor='black')
# Highlight best
best_idx = successful_results.index(best_result)
bars[best_idx].set_color('gold')
bars[best_idx].set_edgecolor('red')
bars[best_idx].set_linewidth(2)
ax4.set_xticks(range(len(successful_results)))
ax4.set_xticklabels([f"{r['initial_density']:.2f}" for r in successful_results], rotation=45)
ax4.set_xlabel('Initial Bar Density', fontsize=11)
ax4.set_ylabel('Overall Score (lower is better)', fontsize=11)
ax4.set_title('Combined Performance Score', fontweight='bold')
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()

# Save metrics plot
metrics_plot_file = output_dir / 'Performance_Metrics_Comparison.png'
plt.savefig(metrics_plot_file, dpi=300, bbox_inches='tight')
print(f"✓ Metrics plot saved: {metrics_plot_file}")

# Save numerical results
results_file = output_dir / 'Initial_Density_Comparison_Results.txt'
with open(results_file, 'w') as f:
    f.write("="*80 + "\n")
    f.write(" INITIAL BAR DENSITY COMPARISON TEST RESULTS\n")
    f.write("="*80 + "\n\n")
    f.write(f"Configuration:\n")
    f.write(f"  - Target: V_fs = {V_fs} ({target_steel_fraction*100:.2f}% steel)\n")
    if USE_CONTINUATION:
        f.write(f"  - Penalization (continuation): {PENAL_INITIAL} → {PENAL_TARGET} (increment: {PENAL_INCREMENT})\n")
        f.write(f"  - Material interpolation: E = rho^p (p varies), V = rho\n\n")
    else:
        f.write(f"  - Penalization factor (fixed): {PENAL_TARGET}\n")
        f.write(f"  - Material interpolation: E = rho^{PENAL_TARGET}, V = rho\n\n")
    f.write(f"{'Initial':<10} {'Iterations':<12} {'Time (s)':<10} {'Conv':<6} {'V_fs':<8} {'Error':<10}\n")
    f.write("-"*80 + "\n")
    for r in successful_results:
        conv = "YES" if r['converged'] else "NO"
        error = abs(r['vfs_achieved'] - V_fs)
        f.write(f"{r['initial_density']:<10.2f} {r['iterations']:<12d} {r['time']:<10.2f} {conv:<6} {r['vfs_achieved']:<8.3f} {error:<10.4f}\n")
    f.write("\n" + "="*80 + "\n")
    f.write(f"RECOMMENDED: initial_bar_density = {best_result['initial_density']:.2f}\n")
    f.write("="*80 + "\n")

print(f"✓ Results saved: {results_file}")

# Show all plots
plt.show()

print("\n" + "="*80)
print(" VISUALIZATION SUMMARY")
print("="*80)
print(f"\nGenerated plots:")
print(f"  1. Combined beam topologies: {combined_beam_file.name}")
print(f"  2. Performance metrics: {metrics_plot_file.name}")
print(f"  3. Individual beam plots: {len(successful_results)} files")
print(f"  4. Numerical results: {results_file.name}")

print("\n" + "="*80)
print(" TEST COMPLETED")
print("="*80)
print(f"\n✅ Use initial_bar_density = {best_result['initial_density']:.2f} for optimal performance!")

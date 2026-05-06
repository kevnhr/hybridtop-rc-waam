"""
QUICK TEST: Initial bar density comparison with beam topology plots
Tests only 2-3 values for faster execution
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import time
import sys
from pathlib import Path

# Fix imports
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_only_optimizer import BarsOnlyTop
from hybridtoppy import matIntFncBar
from hybridmesherpy.regular_hybrid_mesher import HybridMeshResult

print("="*70)
print(" QUICK TEST: Initial Bar Density with Beam Plots")
print("="*70)

# Test only 3 strategic values
test_values = [0.2, 0.35, 0.5]
print(f"\nTesting values: {test_values}")
print(f"Target: V_fs = 0.8 (2.48% steel volume)\n")

# Configuration
base_mesh_file = 'HybridMesh_Clean_lvl_2_300x100_300x80_e5_trss4x4'
beam_thickness = 100.0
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

# Load mesh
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
            self.Node, self.Element, self.Supp, self.Load, self.Bars = Node, Element, Supp, Load, Bars
        def get(self):
            return self.Node, self.Element, self.Supp, self.Load, self.Bars
    
    print(f"✓ Loaded: {len(Element)} elements, {len(Bars)} bars\n")
except Exception as e:
    print(f"❌ Error: {e}")
    exit()

# Scale loads
Load_real = Load.copy()
for i in range(len(Load_real)):
    if Load_real[i, 1] != 0:
        Load_real[i, 1] *= point_load_magnitude
    if Load_real[i, 2] != 0:
        Load_real[i, 2] *= point_load_magnitude

# Material interpolation
def MatIntFncBar_Custom(z):
    return matIntFncBar.simp(z)

# Custom optimizer
class BarsOnlyTopSteelTarget(BarsOnlyTop):
    def __init__(self, VolFrac, MatIntFncBar, SteelTargetFrac, **kwargs):
        super().__init__(VolFrac, MatIntFncBar, **kwargs)
        self.SteelTargetFrac = SteelTargetFrac
    
    def ConstraintFnc(self, E1, E2, V1, V2):
        total_volume = sum(self.fem.ElemArea) * beam_thickness
        total_volume_bars = sum(self.fem.LenBars * V2 * total_steel_area)
        g = (total_volume_bars / total_volume) - self.SteelTargetFrac
        return g, np.zeros(np.size(E1)), np.zeros(np.size(V1)), (self.fem.LenBars * total_steel_area) / total_volume, np.zeros(np.size(E2))

# Run tests
results = []

print("="*70)
print(" RUNNING TESTS")
print("="*70)

for initial_density in test_values:
    print(f"\n{'─'*70}")
    print(f"Testing initial_bar_density = {initial_density}")
    print(f"{'─'*70}")
    
    # Create fresh mesh
    malha = CompatibleMesh(
        Node.copy(), 
        [elem.copy() for elem in Element],
        Supp.copy(),
        Load_real.copy(),
        Bars.copy()
    )
    
    # Create FEM
    fem = FiniteElementStructure(malha, Nu0=poisson, Ec=concrete_modulus, 
                                  Et=tension_modulus, EA=EA, thickness=beam_thickness)
    fem.Load = Load_real
    
    # Create optimizer
    optimizer = BarsOnlyTopSteelTarget(
        VolFrac=1.0,
        MatIntFncBar=MatIntFncBar_Custom,
        SteelTargetFrac=target_steel_fraction,
        zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=300,
        OCMove=0.05, OCEta=0.5,
        he=beam_thickness, As=total_steel_area, Threshold=0.29
    )
    
    optimizer.set_fem(fem=fem, continuous_density=continuous_density, 
                     initial_bar_density=initial_density)
    
    # Run
    start_time = time.time()
    try:
        optimizer.Opt(method=[1, 10, 5])
        elapsed = time.time() - start_time
        
        # Results
        iters = len(optimizer.convergence_history)
        final_change = optimizer.convergence_history[-1]
        converged = final_change <= 0.01
        
        final_bars_volume = sum(fem.LenBars * optimizer.z2) * total_steel_area
        total_volume = sum(fem.ElemArea) * beam_thickness
        final_steel_frac = final_bars_volume / total_volume
        vfs_achieved = final_steel_frac / max_steel_fraction
        
        active_bars = len(optimizer.z2)
        highly_active = np.sum(optimizer.z2 > 0.7)
        
        print(f"\n✅ SUCCESS")
        print(f"   Iterations: {iters}")
        print(f"   Time: {elapsed:.1f} s")
        print(f"   V_fs: {vfs_achieved:.3f} (target: {V_fs})")
        print(f"   Active bars: {active_bars} (highly active: {highly_active})")
        
        results.append({
            'density': initial_density,
            'iters': iters,
            'time': elapsed,
            'converged': converged,
            'vfs': vfs_achieved,
            'bars': active_bars,
            'highly_active': highly_active,
            'optimizer': optimizer,
            'fem': fem,
            'malha': malha  # Add malha for mesh geometry access
        })
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")

# Create visualizations
if len(results) > 0:
    print("\n" + "="*70)
    print(" CREATING BEAM TOPOLOGY PLOTS")
    print("="*70)
    
    output_dir = Path('resultsHybridTop_two_loads_simply_supp_beam')
    output_dir.mkdir(exist_ok=True)
    
    # Combined figure
    n_cases = len(results)
    fig = plt.figure(figsize=(6*n_cases, 6))
    
    for idx, r in enumerate(results):
        ax = fig.add_subplot(1, n_cases, idx+1)
        
        try:
            fem = r['fem']
            opt = r['optimizer']
            malha = r['malha']
            
            # Plot continuous elements (use malha, not fem)
            for elem_nodes in malha.Element:
                coords = malha.Node[elem_nodes, :]
                poly = plt.Polygon(coords, facecolor='lightgray', edgecolor='black', 
                                 linewidth=0.5, alpha=0.7)
                ax.add_patch(poly)
            
            # Plot bars (use malha for bars and nodes)
            if len(opt.z2) > 0:
                for bar_idx, bar_nodes in enumerate(malha.Bars):
                    if bar_idx < len(opt.z2):
                        bar_density = opt.z2[bar_idx]
                        
                        if bar_density > 0.1:
                            x_coords = [malha.Node[bar_nodes[0], 0], malha.Node[bar_nodes[1], 0]]
                            y_coords = [malha.Node[bar_nodes[0], 1], malha.Node[bar_nodes[1], 1]]
                            
                            # Color by density
                            if bar_density > 0.7:
                                color, lw, alpha = 'red', 2.5, 0.9
                            elif bar_density > 0.4:
                                color, lw, alpha = 'orange', 2.0, 0.7
                            else:
                                color, lw, alpha = 'yellow', 1.5, 0.5
                            
                            ax.plot(x_coords, y_coords, color=color, 
                                   linewidth=lw, alpha=alpha, zorder=10)
            
            ax.set_aspect('equal')
            ax.set_xlabel('X [mm]')
            ax.set_ylabel('Y [mm]')
            ax.set_title(
                f'initial_bar_density = {r["density"]:.2f}\n' +
                f'{r["iters"]} iterations, {r["time"]:.1f}s\n' +
                f'V_fs = {r["vfs"]:.3f}, Bars: {r["bars"]}',
                fontweight='bold'
            )
            ax.grid(True, alpha=0.3)
            
            print(f"  ✓ Plotted topology for ρ₀ = {r['density']:.2f}")
            
        except Exception as e:
            ax.text(0.5, 0.5, f'Error:\n{str(e)[:40]}', 
                   ha='center', va='center', transform=ax.transAxes)
            print(f"  ⚠️ Error plotting ρ₀ = {r['density']:.2f}: {e}")
    
    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], color='red', lw=2.5, label='High (ρ > 0.7)'),
        plt.Line2D([0], [0], color='orange', lw=2.0, label='Medium (0.4-0.7)'),
        plt.Line2D([0], [0], color='yellow', lw=1.5, label='Low (0.1-0.4)'),
        plt.Polygon([[0,0]], facecolor='lightgray', edgecolor='black', label='Concrete')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, 
              bbox_to_anchor=(0.5, -0.05), fontsize=10)
    
    plt.suptitle('Beam Topology Comparison: Effect of Initial Bar Density', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    # Save
    plot_file = output_dir / 'Quick_Test_Beam_Topologies.png'
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Plot saved: {plot_file}")
    
    plt.show()
    
    # Summary
    print("\n" + "="*70)
    print(" SUMMARY")
    print("="*70)
    print(f"\n{'Density':<10} {'Iters':<8} {'Time (s)':<10} {'V_fs':<8} {'Bars':<6}")
    print("─"*70)
    for r in results:
        print(f"{r['density']:<10.2f} {r['iters']:<8d} {r['time']:<10.1f} {r['vfs']:<8.3f} {r['bars']:<6d}")
    
    best = min(results, key=lambda x: x['iters'])
    print(f"\n⭐ FASTEST: ρ₀ = {best['density']:.2f} ({best['iters']} iterations)")
else:
    print("\n❌ No successful results to plot!")

print("\n" + "="*70)
print(" TEST COMPLETED")
print("="*70)

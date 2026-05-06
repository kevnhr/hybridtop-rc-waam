"""
TEST: Impact of continuous_density on optimization
Tests if changing the fixed concrete density affects the optimization results
"""

import numpy as np
import pickle
import time
import sys

import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_only_optimizer import BarsOnlyTop
from hybridtoppy import matIntFncBar
from hybridmesherpy.regular_hybrid_mesher import HybridMeshResult

print("="*70)
print(" TEST: Continuous Density Impact on Optimization")
print("="*70)

# Test different continuous_density values
test_continuous_densities = [0.5, 0.7, 1.0]
initial_bar_density_fixed = 0.35  # Keep this constant

print(f"\nTesting continuous_density: {test_continuous_densities}")
print(f"Fixed initial_bar_density: {initial_bar_density_fixed}")
print(f"Target: V_fs = 0.8 (3.2% steel volume)\n")

# Configuration
base_mesh_file = 'HybridMesh_Clean_lvl_2_300x100_300x80_e5_trss4x4'
beam_thickness = 100.0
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

for continuous_dens in test_continuous_densities:
    print(f"\n{'─'*70}")
    print(f"Testing continuous_density = {continuous_dens} (initial_bar_density = {initial_bar_density_fixed})")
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
    
    optimizer.set_fem(fem=fem, continuous_density=continuous_dens, 
                     initial_bar_density=initial_bar_density_fixed)
    
    # Run
    start_time = time.time()
    try:
        optimizer.Opt(method=[1, 10, 5])
        elapsed = time.time() - start_time
        
        # Results
        iters = len(optimizer.convergence_history)
        final_obj = optimizer.objective_history[-1]
        final_change = optimizer.convergence_history[-1]
        converged = final_change <= 0.01
        
        final_bars_volume = sum(fem.LenBars * optimizer.z2) * total_steel_area
        total_volume = sum(fem.ElemArea) * beam_thickness
        final_steel_frac = final_bars_volume / total_volume
        vfs_achieved = final_steel_frac / max_steel_fraction
        
        active_bars = len(optimizer.z2)
        highly_active = np.sum(optimizer.z2 > 0.7)
        avg_bar_density = np.mean(optimizer.z2)
        
        print(f"\n✅ SUCCESS")
        print(f"   Iterations: {iters}")
        print(f"   Time: {elapsed:.1f} s")
        print(f"   Converged: {'YES' if converged else 'NO'}")
        print(f"   Final objective: {final_obj:.4e}")
        print(f"   V_fs: {vfs_achieved:.3f} (target: {V_fs})")
        print(f"   Error: {abs(vfs_achieved - V_fs):.4f}")
        print(f"   Active bars: {active_bars} (highly active: {highly_active})")
        print(f"   Avg bar density: {avg_bar_density:.3f}")
        
        results.append({
            'continuous_dens': continuous_dens,
            'iters': iters,
            'time': elapsed,
            'converged': converged,
            'objective': final_obj,
            'vfs': vfs_achieved,
            'error': abs(vfs_achieved - V_fs),
            'bars': active_bars,
            'highly_active': highly_active,
            'avg_density': avg_bar_density
        })
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        results.append({
            'continuous_dens': continuous_dens,
            'iters': 999,
            'time': 999,
            'converged': False,
            'objective': None,
            'vfs': 0,
            'error': 999,
            'bars': 0,
            'highly_active': 0,
            'avg_density': 0
        })

# Summary
print("\n" + "="*70)
print(" COMPARATIVE RESULTS")
print("="*70)

print(f"\n{'Concrete':<12} {'Iters':<8} {'Time':<8} {'Conv':<6} {'V_fs':<8} {'Error':<8} {'AvgBarρ':<8}")
print("─"*70)
for r in results:
    conv = "✓" if r['converged'] else "✗"
    print(f"{r['continuous_dens']:<12.2f} {r['iters']:<8d} {r['time']:<8.1f} {conv:<6} {r['vfs']:<8.3f} {r['error']:<8.4f} {r['avg_density']:<8.3f}")

# Analysis
successful = [r for r in results if r['converged'] or r['iters'] < 100]
if len(successful) > 1:
    print("\n" + "="*70)
    print(" ANALYSIS: Impact of continuous_density")
    print("="*70)
    
    # Compare relative to continuous_density = 1.0 (baseline)
    baseline = next((r for r in results if r['continuous_dens'] == 1.0), None)
    
    if baseline:
        print(f"\nBaseline (continuous_density = 1.0):")
        print(f"  Iterations: {baseline['iters']}")
        print(f"  Time: {baseline['time']:.1f} s")
        print(f"  V_fs: {baseline['vfs']:.3f}")
        print(f"  Avg bar density: {baseline['avg_density']:.3f}")
        
        print(f"\nComparison with other values:")
        for r in results:
            if r['continuous_dens'] != 1.0:
                iter_diff = ((r['iters'] - baseline['iters']) / baseline['iters']) * 100
                time_diff = ((r['time'] - baseline['time']) / baseline['time']) * 100
                vfs_diff = r['vfs'] - baseline['vfs']
                density_diff = r['avg_density'] - baseline['avg_density']
                
                print(f"\n  continuous_density = {r['continuous_dens']:.1f}:")
                print(f"    Iterations: {r['iters']} ({iter_diff:+.1f}%)")
                print(f"    Time: {r['time']:.1f} s ({time_diff:+.1f}%)")
                print(f"    V_fs: {r['vfs']:.3f} ({vfs_diff:+.3f})")
                print(f"    Avg bar density: {r['avg_density']:.3f} ({density_diff:+.3f})")
    
    print("\n" + "="*70)
    print(" CONCLUSION")
    print("="*70)
    
    # Determine if continuous_density has significant impact
    vfs_variation = max([r['vfs'] for r in successful]) - min([r['vfs'] for r in successful])
    iter_variation = max([r['iters'] for r in successful]) - min([r['iters'] for r in successful])
    
    print(f"\nVariation across continuous_density values:")
    print(f"  V_fs range: {vfs_variation:.3f}")
    print(f"  Iterations range: {iter_variation}")
    
    if vfs_variation > 0.1:
        print(f"\n✅ continuous_density has SIGNIFICANT impact (V_fs varies by {vfs_variation:.1%})")
        print(f"   Lower concrete density → bars work MORE")
    elif vfs_variation > 0.05:
        print(f"\n⚠️ continuous_density has MODERATE impact (V_fs varies by {vfs_variation:.1%})")
    else:
        print(f"\n❌ continuous_density has MINIMAL impact (V_fs varies by <{vfs_variation:.1%})")
    
    if iter_variation > 10:
        print(f"   Affects convergence speed: {iter_variation} iterations difference")
else:
    print("\n❌ Not enough successful tests to compare!")

print("\n" + "="*70)
print(" TEST COMPLETED")
print("="*70)

print(f"\n💡 RECOMMENDATION:")
print(f"   For realistic reinforced concrete: use continuous_density = 1.0")
print(f"   For degraded/damaged concrete: use continuous_density = 0.5-0.8")

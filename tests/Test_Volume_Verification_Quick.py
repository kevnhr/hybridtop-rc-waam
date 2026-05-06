"""
Quick verification of bar count, lengths, and volume calculations.
Runs a short MBESO optimization (20 iterations) to verify volume calculation.
"""

import numpy as np
import sys
import os

# Add paths
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybridtoppy.bars_mbeso_optimizer import BarsOnlyTopMBESOSteelTarget
from hybridtoppy.finiteElement import FiniteElementStructure

# ============================================================
# CONFIGURATION
# ============================================================
MESH_PATH = 'savedMeshersHybridMesher_new'
MESH_FILE = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e5_trss4x4'

# Beam parameters
beam_length = 500.0  # mm
beam_depth = 100.0   # mm
beam_thickness = 100  # mm (out of plane)

# Steel parameters
bar_diameter = 10.0  # mm (phi10)
n_equivalent_bars = 2  # 2 bars per truss
area_per_bar = np.pi * (bar_diameter/2)**2  # mm²
total_steel_area = n_equivalent_bars * area_per_bar  # mm²

# Target fractions
target_steel_fraction = 0.02  # 2%
continuous_density = 1.0
initial_bar_density = 0.02

print("="*70)
print("QUICK VOLUME VERIFICATION TEST")
print("="*70)

# ============================================================
# LOAD MESH
# ============================================================
print("\n[1] Loading mesh...")

class CompatibleMesh:
    def __init__(self, data):
        for key, value in data.items():
            setattr(self, key, value)

import pickle
with open(f'{MESH_PATH}/{MESH_FILE}.pickle', 'rb') as f:
    mesh = pickle.load(f)

print(f"  Elements: {len(mesh.Element)}")
print(f"  Bars: {len(mesh.Bars)}")

# ============================================================
# SETUP FEM
# ============================================================
print("\n[2] Setting up FEM...")

# Material properties
Ec = 35220.46  # MPa
Es = 200000    # MPa
v = 0.2

fem = FiniteElementStructure(mesh, Nu0=v, Ec=Ec, Et=0.01*Ec, Es=Es, As=total_steel_area, thickness=beam_thickness)

volume_continuous_3d = sum(fem.ElemArea) * beam_thickness

print(f"  NElem: {fem.NElem}")
print(f"  NBars: {fem.NBars}")
print(f"  Total bar length: {sum(fem.LenBars):.2f} mm")
print(f"  V_concrete: {volume_continuous_3d:.2f} mm³")

# ============================================================
# DETAILED BAR ANALYSIS
# ============================================================
print("\n" + "="*70)
print("[3] DETAILED BAR ANALYSIS")
print("="*70)

len_bars = np.array(fem.LenBars)
n_bars = len(len_bars)

print(f"\n  Total number of bars: {n_bars}")
print(f"\n  BAR LENGTH STATISTICS:")
print(f"    Min length: {np.min(len_bars):.4f} mm")
print(f"    Max length: {np.max(len_bars):.4f} mm")
print(f"    Mean length: {np.mean(len_bars):.4f} mm")
print(f"    Std length: {np.std(len_bars):.4f} mm")
print(f"    Total length (sum): {np.sum(len_bars):.4f} mm")

# Length histogram
unique_lengths, counts = np.unique(np.round(len_bars, 2), return_counts=True)
print(f"\n  UNIQUE BAR LENGTHS:")
for length, count in sorted(zip(unique_lengths, counts), key=lambda x: -x[1])[:10]:
    print(f"    L={length:.2f} mm: {count} bars")

# ============================================================
# VOLUME CALCULATION EXAMPLES
# ============================================================
print("\n" + "="*70)
print("[4] VOLUME CALCULATION EXAMPLES")
print("="*70)

print(f"\n  Steel area per truss (As): {total_steel_area:.4f} mm²")
print(f"  (2×φ10 = 2×{area_per_bar:.2f} = {total_steel_area:.2f} mm²)")

# If all bars active (ρ=1)
V_max_steel = np.sum(len_bars) * total_steel_area
print(f"\n  Maximum possible steel volume (all ρ=1):")
print(f"    V_max = Σ(L_i) × As = {np.sum(len_bars):.2f} × {total_steel_area:.2f}")
print(f"    V_max = {V_max_steel:.2f} mm³")
print(f"    V_max as % of concrete: {V_max_steel/volume_continuous_3d*100:.2f}%")

# Target volume
V_target = target_steel_fraction * volume_continuous_3d
print(f"\n  Target steel volume:")
print(f"    V_target = {target_steel_fraction*100:.2f}% × {volume_continuous_3d:.2f}")
print(f"    V_target = {V_target:.2f} mm³")

# How many bars needed at full density to reach target?
avg_bar_volume = np.mean(len_bars) * total_steel_area
n_bars_needed = V_target / avg_bar_volume
print(f"\n  Bars needed to reach target (if ρ=1 for all):")
print(f"    Average bar volume: {avg_bar_volume:.2f} mm³")
print(f"    Bars needed: {n_bars_needed:.1f} bars")
print(f"    Fraction of total: {n_bars_needed/n_bars*100:.1f}%")

# ============================================================
# RUN SHORT OPTIMIZATION
# ============================================================
print("\n" + "="*70)
print("[5] RUNNING SHORT MBESO OPTIMIZATION (20 iterations)")
print("="*70)

optimizer = BarsOnlyTopMBESOSteelTarget(
    VolFrac=1.0,
    SteelTargetFrac=target_steel_fraction,
    zMin=0.001,
    zMax=1.0,
    Tol=0.01,
    MaxIter=20,  # Only 20 iterations for quick test
    tau=0.001,
    ER_add=0.0003,
    ER_del=0.015,
    ARmax=0.01,
    rmin=10.0,
    penal=1,
)
optimizer.set_fem_with_steel_params(fem, continuous_density, initial_bar_density, 
                                     total_steel_area, volume_continuous_3d, beam_thickness)

# Run optimization
optimizer.Opt(method=[1, 5, 10])

# Get final bars
final_bars = optimizer.x

# ============================================================
# FINAL VERIFICATION
# ============================================================
print("\n" + "="*70)
print("[6] FINAL VOLUME VERIFICATION")
print("="*70)

final_bars_array = np.array(final_bars)

# Bar statistics
print(f"\n  BAR DENSITY STATISTICS:")
print(f"    Total bars: {len(final_bars_array)}")
print(f"    Bars with ρ = 0 (inactive): {np.sum(final_bars_array < 0.01)}")
print(f"    Bars with ρ > 0.5 (semi-active): {np.sum(final_bars_array > 0.5)}")
print(f"    Bars with ρ = 1 (fully active): {np.sum(final_bars_array > 0.99)}")

print(f"\n  DENSITY RANGE:")
print(f"    Min density: {np.min(final_bars_array):.6f}")
print(f"    Max density: {np.max(final_bars_array):.6f}")
print(f"    Mean density: {np.mean(final_bars_array):.6f}")
print(f"    Sum of densities: {np.sum(final_bars_array):.4f}")

# Volume calculation
weighted_length = np.sum(len_bars * final_bars_array)
V_steel_final = weighted_length * total_steel_area

print(f"\n  VOLUME CALCULATION:")
print(f"    Weighted length Σ(L_i × ρ_i): {weighted_length:.4f} mm")
print(f"    Steel area (As): {total_steel_area:.4f} mm²")
print(f"    V_steel = weighted_length × As")
print(f"    V_steel = {weighted_length:.4f} × {total_steel_area:.4f}")
print(f"    V_steel = {V_steel_final:.4f} mm³")

# Fraction
steel_fraction = V_steel_final / volume_continuous_3d
print(f"\n  STEEL FRACTION:")
print(f"    V_steel / V_concrete = {V_steel_final:.2f} / {volume_continuous_3d:.2f}")
print(f"    Steel fraction = {steel_fraction:.6f} ({steel_fraction*100:.4f}%)")
print(f"    Target: {target_steel_fraction*100:.4f}%")
print(f"    Error: {abs(steel_fraction - target_steel_fraction)/target_steel_fraction*100:.2f}%")

# Top 10 active bars
print(f"\n  TOP 10 MOST ACTIVE BARS:")
sorted_indices = np.argsort(final_bars_array)[::-1]
print(f"    {'Bar':>6} | {'Density':>10} | {'Length':>12} | {'Volume':>14}")
print(f"    {'-'*6} | {'-'*10} | {'-'*12} | {'-'*14}")
for i in range(min(10, len(final_bars_array))):
    idx = sorted_indices[i]
    vol = len_bars[idx] * final_bars_array[idx] * total_steel_area
    print(f"    {idx:>6} | {final_bars_array[idx]:>10.6f} | {len_bars[idx]:>12.4f} | {vol:>14.4f}")

print("\n" + "="*70)
print("VERIFICATION COMPLETE")
print("="*70)

"""
=== BARS-ONLY OPTIMIZATION — MMA + Moving Truss Nodes (MTN) + SSM  ===
=== VERSION 2 — Analytical sensitivities, vectorised assembly       ===

Script for topology optimization with simultaneous:
  1. Bar cross-section density optimization (size)
  2. Truss node position optimization (shape) via Moving Truss Nodes
  3. Stiffness Spreading Method (SSM) for mesh-independent bar placement

Key improvements over v1 (ScriptOptimization_MTN_SSM.py):
  - Analytical position sensitivities (no finite differences) → ~100× faster
  - Vectorised bar-geometry computation
  - Clean continuation interface (run_continuation)
  - Uses new v2 modules that do NOT overwrite originals

References:
  - Gaynor et al. (2012)  — Topology optimization with moving truss nodes
  - Amir & Shakour (2018) — Stiffness Spreading Method for embedding
  - Norato et al. (2015)  — Geometry projection method for bar structures
"""
# Standard imports
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import pickle
import time

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_mtn_optimizer import BarsOnlyTopMTN
from hybridtoppy import matIntFncBar

# Fix for pickle loading
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

# ========================================
print("=" * 60)
print("TOPOLOGY OPTIMIZATION — MTN + SSM  v2  (Analytical)")
print("=" * 60)
print("- Continuous elements: FIXED DENSITY (concrete)")
print("- Bars: OPTIMISED (density + position)")
print("- Method: MMA + Moving Truss Nodes + Stiffness Spreading")
print("- Sensitivities: ANALYTICAL (no finite differences)")

# ========================================
# CONFIGURATION PARAMETERS
# ========================================
penal_start = 1       # Starting SIMP penalisation
penal_end   = 1       # Final penalisation (set >1 for continuation)
penal_step  = 0.5     # Increment per stage (used only if penal_end > penal_start)

max_steel_fraction = 0.8 / 100
point_load_magnitude = 34.0 * 1000          # [N]
bar_diameter = 8.0                          # [mm]

# Mesh file
base_mesh_file = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16'
element_size = 5                            # [mm]

# Geometry
beam_thickness = 100                        # [mm]
beam_length    = 500.0                      # [mm]
beam_depth     = 100.0                      # [mm]

# Output
output_dir = 'resultsHybridTop_MTN_v2'

# === MTN-SSM Specific Parameters ===
ENABLE_MOVING_NODES = True
N_SPREAD           = 4          # FEM nodes per bar endpoint for SSM
R_SPREAD           = None       # Spreading radius (None = auto 2.5 × elem_size)
POS_MOVE_LIMIT     = 0.03       # Max position change / domain diagonal

# Volume
V_fs = 0.8
target_steel_fraction = max_steel_fraction * V_fs

# Material interpolation
def MatIntFncBar_Custom(z, p=1):
    return matIntFncBar.simp_penalized(z, p=p)

# Initial density
initial_density_factor = 1.0
initial_bar_density = initial_density_factor * (max_steel_fraction * V_fs)
initial_bar_density = max(0.001, min(0.50, initial_bar_density))

FileName = (f'MTNv2_SSM_{base_mesh_file}_p_{penal_end}'
            f'_steel_{int(max_steel_fraction*100):03d}'
            f'_mn{"ON" if ENABLE_MOVING_NODES else "OFF"}')

print(f"\nInitial bar density: {initial_bar_density*100:.3f}%")
print(f"Target steel fraction: {target_steel_fraction*100:.3f}%")
print(f"Moving nodes: {'ENABLED' if ENABLE_MOVING_NODES else 'DISABLED'}")

# ========================================
# LOAD MESH
# ========================================
print("\nStep 1: Loading hybrid mesh...")
hybrid_mesh_file = f'savedMeshersHybridMesher_new\\{base_mesh_file}.pickle'
try:
    with open(hybrid_mesh_file, 'rb') as f:
        hybrid_result = pickle.load(f)

    Node, Element, Supp, Load, Bars = hybrid_result.get()

    if isinstance(Element, list):
        Element = [np.array(elem, dtype=int) for elem in Element]
    if isinstance(Bars, list):
        Bars = np.array(Bars, dtype=int)

    class CompatibleMesh:
        def __init__(self, Node, Element, Supp, Load, Bars):
            self.Node = Node; self.Element = Element
            self.Supp = Supp; self.Load = Load; self.Bars = Bars
        def get(self):
            return self.Node, self.Element, self.Supp, self.Load, self.Bars

    malha = CompatibleMesh(Node, Element, Supp, Load, Bars)
    print(f"[OK] Mesh loaded: {len(Element)} elements, {len(Bars)} bars")

except FileNotFoundError:
    print(f"[ERROR] Mesh file not found: {hybrid_mesh_file}")
    sys.exit(1)

if not hasattr(malha, 'Bars') or len(malha.Bars) == 0:
    print("[ERROR] Mesh has no bars. Need hybrid mesh.")
    sys.exit(1)

# ========================================
# MATERIAL & GEOMETRY
# ========================================
print("\nStep 2: Configuring materials and geometry...")

bar_area = np.pi * (bar_diameter / 2) ** 2
num_equivalent_bars = 2
total_steel_area = bar_area * num_equivalent_bars

concrete_modulus = 22000 * ((40 + 8) / 10) ** 0.3
tension_modulus  = 1e-4 * concrete_modulus      # Methodology: Et = 10^-4 · Ec
steel_modulus    = 200 * 1000
poisson = 0.2

print(f"  Concrete Ec: {concrete_modulus:.0f} MPa")
print(f"  Steel Es:    {steel_modulus} MPa")
print(f"  EA:          {steel_modulus * total_steel_area:.0f} N")

# Scale loads
Load_real = Load.copy()
for i in range(len(Load_real)):
    if Load_real[i, 1] != 0: Load_real[i, 1] *= point_load_magnitude
    if Load_real[i, 2] != 0: Load_real[i, 2] *= point_load_magnitude
malha.Load = Load_real

# ========================================
# FEM INITIALIZATION
# ========================================
print("\nStep 3: Creating finite element structure...")
fem = FiniteElementStructure(
    malha,
    Nu0=poisson,
    Ec=concrete_modulus,
    Et=tension_modulus,
    Es=steel_modulus,
    As=total_steel_area,
    thickness=beam_thickness
)

print(f"  Elements: {fem.NElem} | Bars: {fem.NBars} | Nodes: {fem.NNode}")
print(f"  Free DOFs: {len(fem.FreeDofs)}")

# ========================================
# VOLUME CALCULATIONS
# ========================================
volume_continuous_3d = beam_length * beam_depth * beam_thickness
volume_steel_max    = volume_continuous_3d * max_steel_fraction
target_steel_volume = volume_steel_max * V_fs

print(f"\n  Total concrete volume: {volume_continuous_3d:.0f} mm³")
print(f"  Max steel allowed:    {volume_steel_max:.1f} mm³ ({max_steel_fraction:.1%})")
print(f"  Target steel:         {target_steel_volume:.1f} mm³ ({target_steel_fraction:.3%})")

# ========================================
# CREATE MTN-SSM v2 OPTIMIZER
# ========================================
print("\nStep 4: Creating MTN-SSM v2 optimizer...")

optimizer = BarsOnlyTopMTN(
    VolFrac=1.0,
    MatIntFncBar=MatIntFncBar_Custom,
    SteelTargetFrac=target_steel_fraction,
    zMin=0.001,
    zMax=1.0,
    Tol=0.01,
    MaxIter=200,
    penal=penal_start,
    he=beam_thickness,
    As=total_steel_area,
    Threshold=0.01,
    rmin=3 * element_size,
    n_spread=N_SPREAD,
    r_spread=R_SPREAD,
    elem_size=element_size,
    pos_move_limit=POS_MOVE_LIMIT,
    enable_moving_nodes=ENABLE_MOVING_NODES,
)

domain_bbox = np.array([
    np.min(fem.Node[:, 0]), np.max(fem.Node[:, 0]),
    np.min(fem.Node[:, 1]), np.max(fem.Node[:, 1])
])

optimizer.set_fem(
    fem,
    continuous_density=1.0,
    initial_bar_density=initial_bar_density,
    domain_bbox=domain_bbox,
    fixed_boundary_nodes=True,
)

# ========================================
# RUN OPTIMIZATION
# ========================================
print(f"\n{'='*60}")
print(f"RUNNING MTN-SSM OPTIMIZATION")
print(f"{'='*60}")

t_start = time.time()

try:
    optimizer.MaxIterFP = 50
    optimizer.run_continuation(
        penal_start=penal_start,
        penal_end=penal_end,
        penal_step=penal_step,
        method=[1, 5, 20],
    )
    elapsed = time.time() - t_start
    print(f"\n[OK] Optimisation completed in {elapsed:.1f} s")

except Exception as e:
    print(f"[ERROR] {e}")
    import traceback; traceback.print_exc()
    sys.exit(1)

# ========================================
# RESULTS ANALYSIS
# ========================================
final_bars    = optimizer.z2
final_lengths = optimizer.final_lengths

print(f"\n{'='*60}\n[RESULTS]\n{'='*60}")

HIGH_ACTIVITY_THRESHOLD = 0.3
ACTIVE_DENSITY_THRESHOLD = 0.01

if len(final_bars) > 0:
    print(f"Bar densities: min={np.min(final_bars):.3f}, "
          f"max={np.max(final_bars):.3f}, avg={np.mean(final_bars):.3f}")
    highly_active = int(np.sum(final_bars > HIGH_ACTIVITY_THRESHOLD))
    active = int(np.sum(final_bars > ACTIVE_DENSITY_THRESHOLD))
    print(f"Active bars (>{ACTIVE_DENSITY_THRESHOLD}): {active}/{len(final_bars)}")
    print(f"Highly active bars (>{HIGH_ACTIVITY_THRESHOLD}): "
          f"{highly_active}/{len(final_bars)}")
else:
    highly_active = active = 0

# Volume check
final_bars_volume   = np.sum(final_lengths * final_bars) * total_steel_area
final_concrete_vol  = np.sum(fem.ElemArea) * beam_thickness
final_steel_frac    = final_bars_volume / final_concrete_vol

print(f"\nVolume: Target={target_steel_fraction*100:.3f}% | "
      f"Achieved={final_steel_frac*100:.3f}% | "
      f"Error={abs(final_steel_frac - target_steel_fraction)*100:.4f}%")

if ENABLE_MOVING_NODES and len(optimizer.position_history) > 0:
    initial_pos = optimizer.position_history[0]
    final_pos   = optimizer.mtn.node_positions
    movements = np.linalg.norm(final_pos - initial_pos, axis=1)
    free_movements = movements[optimizer.mtn.free_mask]
    print(f"\nNode movements:")
    print(f"  Max:  {np.max(free_movements):.2f} mm")
    print(f"  Mean: {np.mean(free_movements):.2f} mm")
    print(f"  Nodes moved >1 mm: "
          f"{np.sum(free_movements > 1.0)}/{len(free_movements)}")

# ========================================
# VISUALIZATION
# ========================================
print("\nStep 5: Visualising results...")
os.makedirs(output_dir, exist_ok=True)

try:
    fig = optimizer.polyPlot(tol=ACTIVE_DENSITY_THRESHOLD)
    title = (f'MTN-SSM v2 (p={penal_end})\n'
             f'Steel: target={target_steel_fraction:.3%}, '
             f'achieved={final_steel_frac:.3%}\n'
             f'Active bars: {active}/{len(final_bars)} | '
             f'Moving nodes: {"ON" if ENABLE_MOVING_NODES else "OFF"}')
    plt.suptitle(title, fontsize=10, y=0.98)

    plt.savefig(f'{output_dir}/{FileName}.png', dpi=300, bbox_inches='tight')
    plt.savefig(f'{output_dir}/{FileName}.svg', format='svg', bbox_inches='tight')
    plt.show()
    print(f"[OK] Result saved: {output_dir}/{FileName}.[png|svg]")

    if ENABLE_MOVING_NODES:
        fig2 = optimizer.plot_node_movement()
        if fig2 is not None:
            plt.savefig(f'{output_dir}/{FileName}_movement.png',
                        dpi=300, bbox_inches='tight')
            plt.show()
            print("[OK] Movement plot saved")

    # Convergence history
    if hasattr(optimizer, 'objective_history') and optimizer.objective_history:
        fig_h, ax_h = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
        iters = range(1, len(optimizer.objective_history) + 1)

        ax_h[0].plot(iters, optimizer.objective_history, 'b-', lw=2)
        ax_h[0].set_ylabel('Compliance'); ax_h[0].set_title('MTN-SSM v2 History')
        ax_h[0].grid(True, alpha=0.3)

        if hasattr(optimizer, 'constraint_history'):
            ax_h[1].plot(iters, optimizer.constraint_history, 'g-', lw=2)
            ax_h[1].axhline(0, color='r', ls='--', label='g=0')
            ax_h[1].set_ylabel('Constraint g'); ax_h[1].legend()
            ax_h[1].grid(True, alpha=0.3)

        if hasattr(optimizer, 'convergence_history'):
            ax_h[2].plot(range(1, len(optimizer.convergence_history)+1),
                         optimizer.convergence_history, 'm-', lw=2)
            ax_h[2].set_ylabel('Design Change'); ax_h[2].set_xlabel('Iteration')
            ax_h[2].set_yscale('log'); ax_h[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'{output_dir}/{FileName}_history.png', dpi=300)
        plt.savefig(f'{output_dir}/{FileName}_history.svg', format='svg')
        plt.show()
        print("[OK] History saved")

except Exception as e:
    print(f"[WARNING] Visualisation error: {e}")
    import traceback; traceback.print_exc()

# ========================================
# SAVE RESULTS
# ========================================
print("\nStep 6: Saving results...")
try:
    result = optimizer.save_result()
    fname = f'{output_dir}/{FileName}.pickle'
    with open(fname, 'wb') as f:
        pickle.dump(result, f)
    print(f"[OK] Results saved: {fname}")
except Exception as e:
    print(f"[WARNING] Save error: {e}")

# ========================================
elapsed = time.time() - t_start
print(f"\n{'='*60}")
print("MTN-SSM v2 OPTIMIZATION COMPLETED")
print(f"{'='*60}")
print(f"Method: MMA + Moving Truss Nodes + SSM (ANALYTICAL sensitivities)")
print(f"Steel: target={target_steel_fraction*100:.3f}% | "
      f"achieved={final_steel_frac*100:.3f}%")
print(f"Active bars: {active}/{len(final_bars)}")
if ENABLE_MOVING_NODES and len(optimizer.position_history) > 0:
    print(f"Max node movement: {np.max(free_movements):.2f} mm")
print(f"Time: {elapsed:.1f} s")

try:
    import winsound; winsound.Beep(1000, 500)
except Exception:
    pass

print("\n[OK] Done!")

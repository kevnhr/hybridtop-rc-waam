"""
Script to generate a hybrid mesh for a beam with cantilevers (voladizos)
WITH CORRECT BOUNDARY CONDITIONS

The beam has a total length of 500 mm with 100 mm cantilevers on each side.
This creates:
- Total beam length: 500 mm
- Left cantilever: 100 mm (0 to 100 mm)
- Central span: 300 mm (100 to 400 mm) - where supports and loads are located
- Right cantilever: 100 mm (400 to 500 mm)

CORRECTED BOUNDARY CONDITIONS:
- Supports at X=100 and X=400 (edges of central span)
- Loads at X=200 and X=300 (evenly distributed in central span)
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from hybridmesherpy.regular_hybrid_mesher import RegularHybridMesher, HybridMeshResult

# Define the CORRECT boundary conditions directly (without using base mesh)
print("Defining correct boundary conditions for cantilever beam...")

# Correct supports: at the edges of the central span (100 and 400 mm)
# Format: [X_coordinate, Y_coordinate, constraint_DOF_1, constraint_DOF_2]
Supp_correct = np.array([
    [100.0, 0.0, 0, 1],  # Left support at X=100, Y=0, constrained in X and Y
    [400.0, 0.0, 1, 1]   # Right support at X=400, Y=0, constrained in Y only
])

# Correct loads: evenly distributed in central span (200 and 300 mm)
# Format: [X_coordinate, Y_coordinate, Fx, Fy]
Load_correct = np.array([
    [200.0, 100.0, 0.0, -1.0],  # Load at X=200, Y=100 (top), force downward
    [300.0, 100.0, 0.0, -1.0]   # Load at X=300, Y=100 (top), force downward
])

print(f"  Supports defined: {len(Supp_correct)} supports")
for i, s in enumerate(Supp_correct):
    print(f"    Support {i+1}: X={s[0]:.1f} mm, Y={s[1]:.1f} mm, Constraints=[{s[2]}, {s[3]}]")

print(f"  Loads defined: {len(Load_correct)} loads")
for i, load in enumerate(Load_correct):
    print(f"    Load {i+1}: X={load[0]:.1f} mm, Y={load[1]:.1f} mm, Force=[{load[2]:.1f}, {load[3]:.1f}] N")

# Create adjusted base mesh object with correct coordinates
class CorrectedBaseMesh:
    def __init__(self, Supp, Load):
        self.Supp = Supp
        self.Load = Load

corrected_base_mesh = CorrectedBaseMesh(Supp_correct, Load_correct)

# Define domain parameters for cantilever beam
main_Lx = 500.0      # Total continuum domain width (300 + 100 + 100)
main_Ly = 100.0      # Continuum domain height
truss_Lx = 480.0     # Truss domain width (covers entire beam including cantilevers)
truss_Ly = 80.0      # Truss domain height (smaller than main)

# Define hybrid mesh parameters
element_size = 2.5   # Target element size
lvl = 1              # Connectivity level for truss bars
truss_density_x = 12  # Every 6 nodes in X direction
truss_density_y = 12  # Every 6 nodes in Y direction
print("\nCreating hybrid mesh with cantilevers:")
print(f"  Total beam length: {main_Lx} mm")
print("  - Left cantilever: 100 mm (0 to 100 mm)")
print("  - Central span: 300 mm (100 to 400 mm)")
print("  - Right cantilever: 100 mm (400 to 500 mm)")
print(f"  Continuum domain: {main_Lx} x {main_Ly}")
print(f"  Truss domain: {truss_Lx} x {truss_Ly} (centered)")
print(f"  Element size: {element_size}")
print(f"  Connectivity level: {lvl}")
print(f"  Truss density: every {truss_density_x} nodes in X, every {truss_density_y} nodes in Y")

# Create the hybrid mesher with corrected boundary conditions
hybrid_mesher = RegularHybridMesher(
    main_Lx=main_Lx,
    main_Ly=main_Ly,
    truss_Lx=truss_Lx, 
    truss_Ly=truss_Ly,
    element_size=element_size,
    base_mesh=corrected_base_mesh,
    Lvl=lvl,
    truss_density_x=truss_density_x,
    truss_density_y=truss_density_y,
)

# Get the results
Node, Element, Supp, Load, Bars = hybrid_mesher.get()

print("\nHybrid mesh with cantilevers generated:")
print(f"  Nodes: {len(Node)}")
print(f"  Continuum elements: {len(Element)}")
print(f"  Truss bars: {len(Bars)}")
print(f"  Supports: {len(Supp)}")
print(f"  Loads: {len(Load)}")

# Verify positions with DETAILED output
print("\n" + "="*70)
print("VERIFICATION: Boundary Condition Positions")
print("="*70)
if len(Supp) > 0:
    print("SUPPORTS:")
    for i, s in enumerate(Supp):
        node_idx = int(s[0])
        x, y = Node[node_idx]
        print(f"  Support {i+1}: Node {node_idx} at ({x:.1f}, {y:.1f}) mm, Constraints=[{s[1]}, {s[2]}]")
        
if len(Load) > 0:
    print("\nLOADS:")
    for i, load_entry in enumerate(Load):
        node_idx = int(load_entry[0])
        x, y = Node[node_idx]
        fx, fy = load_entry[1], load_entry[2]
        print(f"  Load {i+1}: Node {node_idx} at ({x:.1f}, {y:.1f}) mm, Force=({fx:.1f}, {fy:.1f}) N")

# Verification checks
print("\nVERIFICATION CHECKS:")
checks_passed = True

# Check supports are at y=0
for i, s in enumerate(Supp):
    node_idx = int(s[0])
    x, y = Node[node_idx]
    if abs(y) > 0.1:
        print(f"  ❌ Support {i+1} NOT at bottom edge (y={y:.2f})")
        checks_passed = False

# Check supports at correct X positions (100 and 400)
expected_supp_x = [100.0, 400.0]
actual_supp_x = [Node[int(s[0])][0] for s in Supp]
for exp_x in expected_supp_x:
    if not any(abs(act_x - exp_x) < 5.0 for act_x in actual_supp_x):
        print(f"  ❌ No support found near X={exp_x:.1f}")
        checks_passed = False

# Check loads are at y=100
for i, load_entry in enumerate(Load):
    node_idx = int(load_entry[0])
    x, y = Node[node_idx]
    if abs(y - main_Ly) > 0.1:
        print(f"  ❌ Load {i+1} NOT at top edge (y={y:.2f})")
        checks_passed = False

# Check loads at correct X positions (200 and 300)
expected_load_x = [200.0, 300.0]
actual_load_x = [Node[int(load_entry[0])][0] for load_entry in Load]
for exp_x in expected_load_x:
    if not any(abs(act_x - exp_x) < 5.0 for act_x in actual_load_x):
        print(f"  ❌ No load found near X={exp_x:.1f}")
        checks_passed = False

if checks_passed:
    print("  ✓ All boundary conditions correctly positioned!")
print("="*70)

# Create visualization
print("\nCreating visualization...")
fig, ax = hybrid_mesher.plot(show_elements=True, show_bars=True, show_domains=True)

# Add annotations for cantilevers
ax.axvline(x=100, color='purple', linestyle='--', linewidth=2, alpha=0.6, label='Cantilever boundaries')
ax.axvline(x=400, color='purple', linestyle='--', linewidth=2, alpha=0.6)
ax.text(50, main_Ly + 8, 'Left\nCantilever\n100 mm', ha='center', fontsize=9, color='purple', fontweight='bold')
ax.text(250, main_Ly + 8, 'Central Span\n300 mm', ha='center', fontsize=9, color='blue', fontweight='bold')
ax.text(450, main_Ly + 8, 'Right\nCantilever\n100 mm', ha='center', fontsize=9, color='purple', fontweight='bold')
ax.legend(loc='upper right')

plt.tight_layout()

# Save the cantilever hybrid mesh
output_filename = f'HybridMesh_Cantilever_C_lvl_{lvl}_{int(main_Lx)}x{int(main_Ly)}_{int(truss_Lx)}x{int(truss_Ly)}_e{int(element_size)}_trss{truss_density_x}x{truss_density_y}'

# Create result object
hybrid_result = HybridMeshResult(
    Node, Element, Supp, Load, Bars, 
    hybrid_mesher.truss_domain_bounds,
    main_Lx, main_Ly, truss_Lx, truss_Ly, element_size
)

# Save to pickle file
print(f"\nSaving corrected cantilever hybrid mesh as {output_filename}.pickle...")
with open(f'savedMeshersHybridMesher_new/{output_filename}.pickle', 'wb') as f:
    pickle.dump(hybrid_result, f)

# Save visualizations
print("Saving visualizations...")

# PNG
plt.savefig(f'savedMeshersHybridMesher_new/{output_filename}.png', 
           dpi=300, bbox_inches='tight')

# SVG  
plt.savefig(f'savedMeshersHybridMesher_new/{output_filename}.svg', 
           bbox_inches='tight')

# Show the plot
plt.show()

# Print summary information
print("\n" + "="*70)
print("CORRECTED CANTILEVER HYBRID MESH SUMMARY")
print("="*70)
print(f"Total Beam Length: {main_Lx} mm")
print("  - Left Cantilever: 100 mm (0 to 100 mm)")
print("  - Central Span: 300 mm (100 to 400 mm) - supports and loads here")
print("  - Right Cantilever: 100 mm (400 to 500 mm)")
print(f"\nContinuum Domain: {main_Lx} x {main_Ly}")
print(f"Truss Domain: {truss_Lx} x {truss_Ly} (offset: {(main_Lx-truss_Lx)/2:.1f}, {(main_Ly-truss_Ly)/2:.1f})")
print(f"Element Size: {element_size}")
print(f"\nMesh Statistics:")
print(f"  Total Nodes: {len(Node)}")
print(f"  Continuum Elements: {len(Element)}")
print(f"  Truss Bars: {len(Bars)}")
print("\nBoundary Conditions:")
print(f"  - Supports: {len(Supp)}")
for i, s in enumerate(Supp):
    node_idx = int(s[0])
    x, y = Node[node_idx]
    print(f"      Support {i+1}: ({x:.1f}, {y:.1f}) mm")
print(f"  - Loads: {len(Load)}")
for i, load_entry in enumerate(Load):
    node_idx = int(load_entry[0])
    x, y = Node[node_idx]
    fx, fy = load_entry[1], load_entry[2]
    print(f"      Load {i+1}: ({x:.1f}, {y:.1f}) mm, Force=({fx:.1f}, {fy:.1f}) N")
print(f"\nFiles saved:")
print(f"  - {output_filename}.pickle")
print(f"  - {output_filename}.png")  
print(f"  - {output_filename}.svg")
print("="*70)

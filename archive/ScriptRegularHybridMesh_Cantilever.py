"""
Script to generate a hybrid mesh for a beam with cantilevers (voladizos)

The beam has a total length of 500 mm with 100 mm cantilevers on each side.
The boundary conditions and loads remain at their original positions (based on 300 mm span).
This creates:
- Total beam length: 500 mm
- Left cantilever: 100 mm (0 to 100 mm)
- Central span: 300 mm (100 to 400 mm) - where supports and loads are located
- Right cantilever: 100 mm (400 to 500 mm)
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from hybridmesherpy.regular_hybrid_mesher import RegularHybridMesher, HybridMeshResult

# Load the base mesh for boundary conditions and loads
print("Loading base mesh for boundary conditions...")
base_mesh_path = 'savedMeshersSimplySupported\\Two_PointLoad_CompleteBeam_30x10.pickle'
with open(base_mesh_path, 'rb') as f:
    base_mesh = pickle.load(f)

# The original mesh has supports and loads positioned for a 300 mm beam
# We need to shift them 100 mm to the right to account for the left cantilever

print("\nAdjusting boundary conditions for cantilever configuration...")

# Shift supports 100 mm to the right
if hasattr(base_mesh, 'Supp'):
    Supp_adjusted = base_mesh.Supp.copy()
    for i in range(len(Supp_adjusted)):
        Supp_adjusted[i][0] += 100.0  # Add 100 mm offset to X coordinate
    print(f"  Supports adjusted: {len(Supp_adjusted)} supports shifted +100 mm in X")
else:
    Supp_adjusted = base_mesh['Supp'].copy()
    for i in range(len(Supp_adjusted)):
        Supp_adjusted[i][0] += 100.0
    print(f"  Supports adjusted: {len(Supp_adjusted)} supports shifted +100 mm in X")

# Shift loads 100 mm to the right
if hasattr(base_mesh, 'Load'):
    Load_adjusted = base_mesh.Load.copy()
    for i in range(len(Load_adjusted)):
        Load_adjusted[i][0] += 100.0  # Add 100 mm offset to X coordinate
    print(f"  Loads adjusted: {len(Load_adjusted)} loads shifted +100 mm in X")
else:
    Load_adjusted = base_mesh['Load'].copy()
    for i in range(len(Load_adjusted)):
        Load_adjusted[i][0] += 100.0
    print(f"  Loads adjusted: {len(Load_adjusted)} loads shifted +100 mm in X")

# Create adjusted base mesh object
class AdjustedBaseMesh:
    def __init__(self, Supp, Load):
        self.Supp = Supp
        self.Load = Load

adjusted_base_mesh = AdjustedBaseMesh(Supp_adjusted, Load_adjusted)

# Define domain parameters for cantilever beam
main_Lx = 500.0      # Total continuum domain width (300 + 100 + 100)
main_Ly = 100.0      # Continuum domain height
truss_Lx = 480.0     # Truss domain width (covers entire beam including cantilevers)
truss_Ly = 80.0      # Truss domain height (smaller than main)

# Define hybrid mesh parameters
element_size = 5.0   # Target element size
lvl = 2              # Connectivity level for truss bars
truss_density_x = 2  # Every 2 nodes in X direction
truss_density_y = 2  # Every 2 nodes in Y direction

print("\nCreating hybrid mesh with cantilevers:")
print(f"  Total beam length: {main_Lx} mm")
print(f"  - Left cantilever: 100 mm (0 to 100 mm)")
print(f"  - Central span: 300 mm (100 to 400 mm)")
print(f"  - Right cantilever: 100 mm (400 to 500 mm)")
print(f"  Continuum domain: {main_Lx} x {main_Ly}")
print(f"  Truss domain: {truss_Lx} x {truss_Ly} (centered)")
print(f"  Element size: {element_size}")
print(f"  Connectivity level: {lvl}")
print(f"  Truss density: every {truss_density_x} nodes in X, every {truss_density_y} nodes in Y")

# Create the hybrid mesher with adjusted boundary conditions
hybrid_mesher = RegularHybridMesher(
    main_Lx=main_Lx,
    main_Ly=main_Ly,
    truss_Lx=truss_Lx, 
    truss_Ly=truss_Ly,
    element_size=element_size,
    base_mesh=adjusted_base_mesh,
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

# Verify positions
print("\nVerifying boundary condition positions:")
if len(Supp) > 0:
    for i, s in enumerate(Supp):
        node_idx = int(s[0])
        x, y = Node[node_idx]
        print(f"  Support {i+1}: Node {node_idx} at ({x:.1f}, {y:.1f}) mm")
if len(Load) > 0:
    for i, l in enumerate(Load):
        node_idx = int(l[0])
        x, y = Node[node_idx]
        fx, fy = l[1], l[2]
        print(f"  Load {i+1}: Node {node_idx} at ({x:.1f}, {y:.1f}) mm, Force = ({fx:.1f}, {fy:.1f}) N")

# Create visualization
print("\nCreating visualization...")
fig, ax = hybrid_mesher.plot(show_elements=True, show_bars=True, show_domains=True)

# Add annotations for cantilevers
ax.axvline(x=100, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Cantilever boundaries')
ax.axvline(x=400, color='red', linestyle='--', linewidth=1, alpha=0.5)
ax.text(50, main_Ly + 5, 'Left\nCantilever\n100 mm', ha='center', fontsize=8, color='red')
ax.text(250, main_Ly + 5, 'Central Span\n300 mm', ha='center', fontsize=8, color='blue')
ax.text(450, main_Ly + 5, 'Right\nCantilever\n100 mm', ha='center', fontsize=8, color='red')
ax.legend()

plt.tight_layout()

# Save the cantilever hybrid mesh
output_filename = f'HybridMesh_Cantilever_lvl_{lvl}_{int(main_Lx)}x{int(main_Ly)}_{int(truss_Lx)}x{int(truss_Ly)}_e{int(element_size)}_trss{truss_density_x}x{truss_density_y}'

# Create result object
hybrid_result = HybridMeshResult(
    Node, Element, Supp, Load, Bars, 
    hybrid_mesher.truss_domain_bounds,
    main_Lx, main_Ly, truss_Lx, truss_Ly, element_size
)

# Save to pickle file
print(f"\nSaving cantilever hybrid mesh as {output_filename}.pickle...")
with open(f'savedMeshersHybridMesher_new/{output_filename}.pickle', 'wb') as f:
    pickle.dump(hybrid_result, f)

# Save visualizations
print(f"Saving visualizations...")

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
print("CANTILEVER HYBRID MESH SUMMARY")
print("="*70)
print(f"Total Beam Length: {main_Lx} mm")
print(f"  - Left Cantilever: 100 mm (0 to 100 mm)")
print(f"  - Central Span: 300 mm (100 to 400 mm) - supports and loads here")
print(f"  - Right Cantilever: 100 mm (400 to 500 mm)")
print(f"\nContinuum Domain: {main_Lx} x {main_Ly}")
print(f"Truss Domain: {truss_Lx} x {truss_Ly} (offset: {(main_Lx-truss_Lx)/2:.1f}, {(main_Ly-truss_Ly)/2:.1f})")
print(f"Element Size: {element_size}")
print(f"\nMesh Statistics:")
print(f"  Total Nodes: {len(Node)}")
print(f"  Continuum Elements: {len(Element)}")
print(f"  Truss Bars: {len(Bars)}")
print(f"\nBoundary Conditions:")
print(f"  - Supports: {len(Supp)}")
print(f"  - Loads: {len(Load)}")
print(f"\nFiles saved:")
print(f"  - {output_filename}.pickle")
print(f"  - {output_filename}.png")  
print(f"  - {output_filename}.svg")
print("="*70)

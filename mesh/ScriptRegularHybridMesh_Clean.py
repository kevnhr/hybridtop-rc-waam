"""
Script to generate a cleaner regular hybrid mesh with fewer truss bars for better visualization

This creates a hybrid mesh with fewer truss elements for clearer visualization
of both the continuum elements and truss structure.
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from hybridmesherpy.regular_hybrid_mesher import RegularHybridMesher, HybridMeshResult

# Load the base mesh for boundary conditions and loads
# This mesh has a simply supported beam (300x100 mm) with:
#   - Supports: at X=0mm (fixed) and X=300mm (roller - vertical support only)
#   - Loads: symmetric loads at X≈100mm and X≈200mm (both -1.0 in Y direction)
print("Loading base mesh for boundary conditions...")
base_mesh_path = 'savedMeshersSimplySupported\\Two_PointLoad_CompleteBeam_300x100.pickle'
with open(base_mesh_path, 'rb') as f:
    base_mesh = pickle.load(f)

# Define domain parameters
main_Lx = 300.0      # Continuum domain width
main_Ly = 100.0      # Continuum domain height
truss_Lx = 300.0     # Truss domain width (same as main)
truss_Ly = 80.0      # Truss domain height (smaller than main)

# Define hybrid mesh parameters
element_size = 5  # Target element size
lvl = 1             # Fewer levels for cleaner mesh
truss_density_x= 8      # Cada 2 nodos en X
truss_density_y= 8       # Cada 2 nodos en Y

print("Creating clean hybrid mesh with fewer truss bars:")
print(f"  Continuum domain: {main_Lx} x {main_Ly}")
print(f"  Truss domain: {truss_Lx} x {truss_Ly} (centered)")
print(f"  Element size: {element_size}")
print(f"  Connectivity level: {lvl}")
print(f"  Truss density: every {truss_density_x} nodes in X, every {truss_density_y} nodes in Y")




# Create the hybrid mesher with fewer truss levels
hybrid_mesher = RegularHybridMesher(
    main_Lx=main_Lx,
    main_Ly=main_Ly,
    truss_Lx=truss_Lx, 
    truss_Ly=truss_Ly,
    element_size=element_size,
    base_mesh=base_mesh,
    Lvl=lvl,  # Fewer levels for cleaner visualization
    truss_density_x=truss_density_x,      # Cada 3 nodos en X
    truss_density_y=truss_density_y,       # Cada 3 nodos en Y
)

# Get the results
Node, Element, Supp, Load, Bars = hybrid_mesher.get()

print("Clean hybrid mesh generated:")
print(f"  Nodes: {len(Node)}")
print(f"  Continuum elements: {len(Element)}")
print(f"  Truss bars: {len(Bars)}")
print(f"  Supports: {len(Supp)}")
print(f"  Loads: {len(Load)}")

# Create visualization
print("Creating visualization...")
fig, ax = hybrid_mesher.plot(show_elements=True, show_bars=True, show_domains=True)
plt.tight_layout()

# Save the clean hybrid mesh
output_filename = f'HybridMesh_Clean_lvl_{lvl}_{int(main_Lx)}x{int(main_Ly)}_{int(truss_Lx)}x{int(truss_Ly)}_e{int(element_size)}_trss{truss_density_x}x{truss_density_y}'

# Create result object
hybrid_result = HybridMeshResult(
    Node, Element, Supp, Load, Bars, 
    hybrid_mesher.truss_domain_bounds,
    main_Lx, main_Ly, truss_Lx, truss_Ly, element_size
)

# Save to pickle file
print(f"Saving clean hybrid mesh as {output_filename}.pickle...")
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
print("\n" + "="*60)
print("CLEAN HYBRID MESH SUMMARY")
print("="*60)
print(f"Continuum Domain: {main_Lx} x {main_Ly}")
print(f"Truss Domain: {truss_Lx} x {truss_Ly} (offset: {(main_Lx-truss_Lx)/2:.1f}, {(main_Ly-truss_Ly)/2:.1f})")
print(f"Element Size: {element_size}")
print(f"Total Nodes: {len(Node)}")
print(f"Continuum Elements: {len(Element)}")
print(f"Truss Bars: {len(Bars)} (reduced for clarity)")
print(f"Boundary Conditions:")
print(f"  - Supports: {len(Supp)}")
print(f"  - Loads: {len(Load)}")
print(f"Files saved:")
print(f"  - {output_filename}.pickle")
print(f"  - {output_filename}.png")  
print(f"  - {output_filename}.svg")
print("="*60)
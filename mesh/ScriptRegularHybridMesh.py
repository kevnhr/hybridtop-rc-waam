"""
Script to generate regular hybrid meshes (continuum + truss elements)

This script creates hybrid meshes where:
- Mesh 1: Continuum elements (300 x 100 dimensions)  
- Mesh 2: Truss elements (300 x 80 dimensions, centered within Mesh 1)
- Both meshes have the same element size for compatibility
- Uses Two_PointLoad_CompleteBeam_30x10 as base for boundary conditions

The truss elements are constrained to stay within the smaller truss domain,
creating a hybrid structure with continuum elements on the outside and 
truss elements in the core region.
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

print(f"Base mesh loaded: {len(base_mesh.Node)} nodes, {len(base_mesh.Element)} elements")

# Define hybrid mesh parameters
main_Lx = 300.0      # Continuum domain width
main_Ly = 100.0      # Continuum domain height
truss_Lx = 300.0     # Truss domain width (same as main)
truss_Ly = 80.0      # Truss domain height (smaller than main)
element_size = 10.0  # Target element size

print(f"Creating hybrid mesh:")
print(f"  Continuum domain: {main_Lx} x {main_Ly}")
print(f"  Truss domain: {truss_Lx} x {truss_Ly} (centered)")
print(f"  Element size: {element_size}")

# Create the hybrid mesher
hybrid_mesher = RegularHybridMesher(
    main_Lx=main_Lx,
    main_Ly=main_Ly,
    truss_Lx=truss_Lx, 
    truss_Ly=truss_Ly,
    element_size=element_size,
    base_mesh=base_mesh,
    Lvl=6  # Level for truss generation
)

# Get the results
Node, Element, Supp, Load, Bars = hybrid_mesher.get()

print(f"Hybrid mesh generated:")
print(f"  Nodes: {len(Node)}")
print(f"  Continuum elements: {len(Element)}")
print(f"  Truss bars: {len(Bars)}")
print(f"  Supports: {len(Supp)}")
print(f"  Loads: {len(Load)}")

# Create visualization
print("Creating visualization...")
fig, ax = hybrid_mesher.plot(show_elements=True, show_bars=True, show_domains=True)
plt.tight_layout()

# Save the hybrid mesh
output_filename = f'HybridMesh_{int(main_Lx)}x{int(main_Ly)}_{int(truss_Lx)}x{int(truss_Ly)}'

# Create result object
hybrid_result = HybridMeshResult(
    Node, Element, Supp, Load, Bars, 
    hybrid_mesher.truss_domain_bounds,
    main_Lx, main_Ly, truss_Lx, truss_Ly, element_size
)

# Save to pickle file
print(f"Saving hybrid mesh as {output_filename}.pickle...")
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
print("HYBRID MESH SUMMARY")
print("="*60)
print(f"Continuum Domain: {main_Lx} x {main_Ly}")
print(f"Truss Domain: {truss_Lx} x {truss_Ly} (offset: {(main_Lx-truss_Lx)/2:.1f}, {(main_Ly-truss_Ly)/2:.1f})")
print(f"Element Size: {element_size}")
print(f"Total Nodes: {len(Node)}")
print(f"Continuum Elements: {len(Element)}")
print(f"Truss Bars: {len(Bars)}")
print(f"Boundary Conditions:")
print(f"  - Supports: {len(Supp)}")
print(f"  - Loads: {len(Load)}")
print(f"Files saved:")
print(f"  - {output_filename}.pickle")
print(f"  - {output_filename}.png")  
print(f"  - {output_filename}.svg")
print("="*60)
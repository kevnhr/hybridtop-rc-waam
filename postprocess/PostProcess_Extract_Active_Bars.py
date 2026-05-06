"""
=== POST-PROCESSING: EXTRACT ACTIVE BARS FOR STRUCTURAL DRAWINGS ===
Script to extract coordinates, properties, and engineering details of 
active reinforcement bars from optimization results.

Outputs:
- CSV file with bar coordinates and properties
- Text report with engineering specifications
- Optional visualization with bar labels
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle
import sys
import pandas as pd
from pathlib import Path

# Fix for pickle loading: compatibility import
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridmesherpy.regular_hybrid_mesher import HybridMeshResult

# Define CompatibleMesh class for unpickling
class CompatibleMesh:
    def __init__(self, Node, Element, Supp, Load, Bars):
        self.Node = Node
        self.Element = Element
        self.Supp = Supp
        self.Load = Load
        self.Bars = Bars
    
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars

# ========================================
# CONFIGURATION
# ========================================

# Result file to analyze (from optimization)
result_file = 'resultsHybridTop_MMA_2/Two_load_HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e5_trss8x8_MMA_p_1.pickle'

# Mesh file (for node coordinates)
mesh_file = 'savedMeshersHybridMesher_new/HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e5_trss8x8.pickle'

# Bar configuration (must match optimization script)
bar_diameter = 8.0  # [mm]
num_equivalent_bars = 2  # Number of bars per truss element
bar_area = np.pi * (bar_diameter / 2) ** 2  # [mm²]
total_steel_area = bar_area * num_equivalent_bars  # [mm²]

# Density thresholds for classification
HIGHLY_ACTIVE_THRESHOLD = 0.7  # ρ > 0.7 → Primary reinforcement
MODERATELY_ACTIVE_THRESHOLD = 0.3  # 0.3 < ρ < 0.7 → Secondary reinforcement

# Output directory
output_dir = Path('resultsHybridTop_MMA_2/Active_Bars_Extraction')
output_dir.mkdir(exist_ok=True)

print("="*60)
print("POST-PROCESSING: ACTIVE BARS EXTRACTION")
print("="*60)

# ========================================
# LOAD RESULTS
# ========================================

print("\nStep 1: Loading optimization results...")
try:
    with open(result_file, 'rb') as file:
        result = pickle.load(file)
    
    # Extract bar densities (handle both dict and object)
    if hasattr(result, 'z2'):
        z2 = result.z2  # Object attribute
    elif isinstance(result, dict):
        z2 = result['z2']  # Dictionary key
    else:
        raise ValueError("Unknown result format")
    
    print(f"✓ Loaded optimization result")
    print(f"  - Total bar elements: {len(z2)}")
    
except Exception as e:
    print(f"❌ Error loading result file: {e}")
    print(f"   File: {result_file}")
    import traceback
    traceback.print_exc()
    exit()

print("\nStep 2: Loading mesh geometry...")
try:
    with open(mesh_file, 'rb') as file:
        hybrid_result = pickle.load(file)
    
    Node, Element, Supp, Load, Bars = hybrid_result.get()
    
    # Convert to numpy arrays if needed
    if isinstance(Bars, list):
        Bars = np.array(Bars, dtype=int)
    
    print(f"✓ Loaded mesh geometry")
    print(f"  - Nodes: {len(Node)}")
    print(f"  - Bar elements: {len(Bars)}")
    
except Exception as e:
    print(f"❌ Error loading mesh file: {e}")
    print(f"   File: {mesh_file}")
    exit()

# ========================================
# FILTER ACTIVE BARS
# ========================================

print("\nStep 3: Filtering active bars...")

# Classify bars by density
highly_active_mask = z2 > HIGHLY_ACTIVE_THRESHOLD
moderately_active_mask = (z2 > MODERATELY_ACTIVE_THRESHOLD) & (z2 <= HIGHLY_ACTIVE_THRESHOLD)
low_density_mask = z2 <= MODERATELY_ACTIVE_THRESHOLD

n_highly = np.sum(highly_active_mask)
n_moderately = np.sum(moderately_active_mask)
n_low = np.sum(low_density_mask)

print(f"  - Highly active bars (ρ>{HIGHLY_ACTIVE_THRESHOLD}): {n_highly}")
print(f"  - Moderately active bars ({MODERATELY_ACTIVE_THRESHOLD}<ρ≤{HIGHLY_ACTIVE_THRESHOLD}): {n_moderately}")
print(f"  - Low density bars (ρ≤{MODERATELY_ACTIVE_THRESHOLD}): {n_low}")

# Extract active bars (above moderate threshold)
active_mask = z2 > MODERATELY_ACTIVE_THRESHOLD
active_indices = np.where(active_mask)[0]
n_active = len(active_indices)

print(f"\n✓ Total active bars to extract: {n_active}")

# ========================================
# EXTRACT BAR PROPERTIES
# ========================================

print("\nStep 4: Extracting bar properties...")

bar_data = []

for idx, bar_idx in enumerate(active_indices):
    # Get bar element (node connectivity)
    bar = Bars[bar_idx]
    node1_id = int(bar[0])
    node2_id = int(bar[1])
    
    # Get node coordinates
    node1_coord = Node[node1_id]
    node2_coord = Node[node2_id]
    
    x1, y1 = node1_coord[0], node1_coord[1]
    x2, y2 = node2_coord[0], node2_coord[1]
    
    # Calculate bar properties
    length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi  # [degrees]
    
    # Get density
    density = z2[bar_idx]
    
    # Calculate effective steel area
    effective_area = density * total_steel_area  # [mm²]
    
    # Classify bar type
    if density > HIGHLY_ACTIVE_THRESHOLD:
        bar_type = "Primary"
        recommended_bars = f"{num_equivalent_bars}×φ{bar_diameter}"
    else:
        bar_type = "Secondary"
        recommended_bars = f"1×φ{bar_diameter}"
    
    # Midpoint coordinates (for labeling)
    x_mid = (x1 + x2) / 2
    y_mid = (y1 + y2) / 2
    
    # Store data
    bar_data.append({
        'Bar_ID': idx + 1,
        'Element_Index': bar_idx,
        'Type': bar_type,
        'Density_ρ': density,
        'Node1_ID': node1_id,
        'Node2_ID': node2_id,
        'X1_mm': x1,
        'Y1_mm': y1,
        'X2_mm': x2,
        'Y2_mm': y2,
        'Length_mm': length,
        'Angle_deg': angle,
        'Effective_Area_mm2': effective_area,
        'Recommended_Bars': recommended_bars,
        'X_mid': x_mid,
        'Y_mid': y_mid
    })

print(f"✓ Extracted properties for {len(bar_data)} bars")

# ========================================
# CREATE DATAFRAME AND EXPORT
# ========================================

print("\nStep 5: Creating output files...")

df = pd.DataFrame(bar_data)

# Sort by type (Primary first) then by density (descending)
df_sorted = df.sort_values(['Type', 'Density_ρ'], ascending=[True, False])

# Export to CSV
csv_filename = output_dir / 'Active_Bars_Coordinates_and_Properties.csv'
df_sorted.to_csv(csv_filename, index=False, float_format='%.3f')
print(f"✓ CSV file saved: {csv_filename}")

# ========================================
# CREATE ENGINEERING REPORT
# ========================================

report_filename = output_dir / 'Active_Bars_Engineering_Report.txt'

with open(report_filename, 'w', encoding='utf-8') as f:
    f.write("="*70 + "\n")
    f.write("REINFORCEMENT BARS ENGINEERING REPORT\n")
    f.write("="*70 + "\n\n")
    
    f.write("PROJECT INFORMATION:\n")
    f.write("-" * 70 + "\n")
    f.write(f"Result file: {result_file}\n")
    f.write(f"Mesh file: {mesh_file}\n")
    f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    
    f.write("BAR CONFIGURATION:\n")
    f.write("-" * 70 + "\n")
    f.write(f"Bar diameter: φ{bar_diameter} mm\n")
    f.write(f"Single bar area: {bar_area:.2f} mm²\n")
    f.write(f"Number of bars per element: {num_equivalent_bars}\n")
    f.write(f"Total design area per element: {total_steel_area:.2f} mm²\n\n")
    
    f.write("SUMMARY:\n")
    f.write("-" * 70 + "\n")
    f.write(f"Total active bars: {n_active}\n")
    f.write(f"  - Primary reinforcement (ρ>{HIGHLY_ACTIVE_THRESHOLD}): {n_highly}\n")
    f.write(f"  - Secondary reinforcement ({MODERATELY_ACTIVE_THRESHOLD}<ρ≤{HIGHLY_ACTIVE_THRESHOLD}): {n_moderately}\n\n")
    
    # Calculate total steel volume
    total_steel_volume = sum([row['Effective_Area_mm2'] * row['Length_mm'] for row in bar_data])
    f.write(f"Total steel volume: {total_steel_volume:.2f} mm³ = {total_steel_volume/1e6:.6f} m³\n")
    f.write(f"Total steel mass (ρ_steel=7850 kg/m³): {total_steel_volume*7850/1e9:.3f} kg\n\n")
    
    f.write("="*70 + "\n")
    f.write("PRIMARY REINFORCEMENT BARS (ρ > 0.7)\n")
    f.write("="*70 + "\n\n")
    
    primary_bars = df_sorted[df_sorted['Type'] == 'Primary']
    if len(primary_bars) > 0:
        f.write(f"{'ID':<5} {'Nodes':<12} {'Length':<10} {'Angle':<10} {'Density':<10} {'Recommendation':<15}\n")
        f.write("-" * 70 + "\n")
        
        for _, row in primary_bars.iterrows():
            f.write(f"{int(row['Bar_ID']):<5} "
                   f"{int(row['Node1_ID'])}-{int(row['Node2_ID']):<8} "
                   f"{row['Length_mm']:<10.2f} "
                   f"{row['Angle_deg']:<10.1f} "
                   f"{row['Density_ρ']:<10.3f} "
                   f"{row['Recommended_Bars']:<15}\n")
        
        f.write("\n")
        f.write("COORDINATES (Primary Bars):\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'ID':<5} {'X1 (mm)':<12} {'Y1 (mm)':<12} {'X2 (mm)':<12} {'Y2 (mm)':<12}\n")
        f.write("-" * 70 + "\n")
        
        for _, row in primary_bars.iterrows():
            f.write(f"{int(row['Bar_ID']):<5} "
                   f"{row['X1_mm']:<12.3f} "
                   f"{row['Y1_mm']:<12.3f} "
                   f"{row['X2_mm']:<12.3f} "
                   f"{row['Y2_mm']:<12.3f}\n")
    else:
        f.write("No primary bars found.\n")
    
    f.write("\n")
    f.write("="*70 + "\n")
    f.write("SECONDARY REINFORCEMENT BARS (0.3 < ρ ≤ 0.7)\n")
    f.write("="*70 + "\n\n")
    
    secondary_bars = df_sorted[df_sorted['Type'] == 'Secondary']
    if len(secondary_bars) > 0:
        f.write(f"{'ID':<5} {'Nodes':<12} {'Length':<10} {'Angle':<10} {'Density':<10} {'Recommendation':<15}\n")
        f.write("-" * 70 + "\n")
        
        for _, row in secondary_bars.iterrows():
            f.write(f"{int(row['Bar_ID']):<5} "
                   f"{int(row['Node1_ID'])}-{int(row['Node2_ID']):<8} "
                   f"{row['Length_mm']:<10.2f} "
                   f"{row['Angle_deg']:<10.1f} "
                   f"{row['Density_ρ']:<10.3f} "
                   f"{row['Recommended_Bars']:<15}\n")
        
        f.write("\n")
        f.write("COORDINATES (Secondary Bars):\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'ID':<5} {'X1 (mm)':<12} {'Y1 (mm)':<12} {'X2 (mm)':<12} {'Y2 (mm)':<12}\n")
        f.write("-" * 70 + "\n")
        
        for _, row in secondary_bars.iterrows():
            f.write(f"{int(row['Bar_ID']):<5} "
                   f"{row['X1_mm']:<12.3f} "
                   f"{row['Y1_mm']:<12.3f} "
                   f"{row['X2_mm']:<12.3f} "
                   f"{row['Y2_mm']:<12.3f}\n")
    else:
        f.write("No secondary bars found.\n")
    
    f.write("\n")
    f.write("="*70 + "\n")
    f.write("NOTES FOR STRUCTURAL DESIGN:\n")
    f.write("="*70 + "\n")
    f.write("1. Primary bars (ρ>0.7) should use the full recommended reinforcement.\n")
    f.write("2. Secondary bars (0.3<ρ≤0.7) can use reduced reinforcement or smaller diameter.\n")
    f.write("3. Verify all bars meet minimum spacing requirements per code.\n")
    f.write("4. Check bar anchorage lengths at supports and load points.\n")
    f.write("5. Consider constructibility: simplify bar layout if possible.\n")
    f.write("6. All coordinates are in millimeters (mm).\n")
    f.write("7. Angles are measured from horizontal (positive = counterclockwise).\n")
    f.write("8. Effective area = density × design area (accounts for partial utilization).\n")

print(f"✓ Engineering report saved: {report_filename}")

# ========================================
# CREATE LABELED VISUALIZATION
# ========================================

print("\nStep 6: Creating labeled visualization...")

fig, ax = plt.subplots(figsize=(16, 10))

# Plot all nodes (light gray)
ax.plot(Node[:, 0], Node[:, 1], 'o', color='lightgray', markersize=2, label='Nodes')

# Plot continuous elements (light blue, semi-transparent)
for elem_idx, elem in enumerate(Element):
    if isinstance(elem, list):
        elem_nodes = np.array(elem, dtype=int)
    else:
        elem_nodes = elem.astype(int)
    coords = Node[elem_nodes]
    # Close the polygon
    coords_closed = np.vstack([coords, coords[0]])
    ax.plot(coords_closed[:, 0], coords_closed[:, 1], 'b-', alpha=0.2, linewidth=0.5)

# Plot supports (triangles)
for supp in Supp:
    node_id = int(supp[0])
    coord = Node[node_id]
    ax.plot(coord[0], coord[1], 'g^', markersize=12, markeredgewidth=2, 
            markerfacecolor='lime', markeredgecolor='darkgreen', label='Support' if node_id == int(Supp[0, 0]) else '')

# Plot loads (arrows)
for load in Load:
    node_id = int(load[0])
    coord = Node[node_id]
    fx, fy = load[1], load[2]
    
    # Scale arrow for visibility
    scale = 0.001
    ax.arrow(coord[0], coord[1], fx*scale, fy*scale, 
            head_width=5, head_length=3, fc='red', ec='darkred', linewidth=2,
            label='Load' if node_id == int(Load[0, 0]) else '')

# Plot active bars with different colors by type
for _, row in df_sorted.iterrows():
    x1, y1 = row['X1_mm'], row['Y1_mm']
    x2, y2 = row['X2_mm'], row['Y2_mm']
    density = row['Density_ρ']
    bar_id = int(row['Bar_ID'])
    bar_type = row['Type']
    
    if bar_type == 'Primary':
        color = 'red'
        linewidth = 3
        alpha = 1.0
        label = 'Primary bars (ρ>0.7)' if bar_id == 1 else ''
    else:
        color = 'orange'
        linewidth = 2
        alpha = 0.8
        label = 'Secondary bars (0.3<ρ≤0.7)' if bar_id == df_sorted[df_sorted['Type']=='Secondary'].iloc[0]['Bar_ID'] else ''
    
    # Plot bar
    ax.plot([x1, x2], [y1, y2], color=color, linewidth=linewidth, alpha=alpha, label=label)
    
    # Add bar ID label and density at midpoint
    x_mid, y_mid = row['X_mid'], row['Y_mid']
    ax.text(x_mid, y_mid, f"{bar_id}\nρ={density:.2f}", fontsize=7, ha='center', va='center',
           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=color, alpha=0.9))

ax.set_xlabel('X [mm]', fontsize=12)
ax.set_ylabel('Y [mm]', fontsize=12)
ax.set_title(f'Active Reinforcement Bars - Labeled\n'
            f'Total: {n_active} bars | Primary: {n_highly} | Secondary: {n_moderately}',
            fontsize=14, fontweight='bold')
ax.set_aspect('equal')
ax.grid(True, alpha=0.3, linestyle='--')
ax.legend(loc='best', fontsize=10)

# Save figure
result_name = Path(result_file).stem
fig_filename = output_dir / f'{result_name}_Labeled.png'
plt.savefig(fig_filename, dpi=300, bbox_inches='tight')
print(f"✓ Labeled visualization saved: {fig_filename}")

fig_filename_svg = output_dir / f'{result_name}_Labeled.svg'
plt.savefig(fig_filename_svg, format='svg', bbox_inches='tight')
print(f"✓ SVG visualization saved: {fig_filename_svg}")

# plt.show()

# ========================================
# SUMMARY STATISTICS
# ========================================

print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)

print(f"\n📊 BAR COUNT:")
print(f"  - Total active bars: {n_active}")
print(f"  - Primary (ρ>{HIGHLY_ACTIVE_THRESHOLD}): {n_highly}")
print(f"  - Secondary ({MODERATELY_ACTIVE_THRESHOLD}<ρ≤{HIGHLY_ACTIVE_THRESHOLD}): {n_moderately}")

print(f"\n📏 LENGTH STATISTICS:")
lengths = df_sorted['Length_mm'].values
print(f"  - Total length: {np.sum(lengths):.2f} mm = {np.sum(lengths)/1000:.3f} m")
print(f"  - Average length: {np.mean(lengths):.2f} mm")
print(f"  - Min length: {np.min(lengths):.2f} mm")
print(f"  - Max length: {np.max(lengths):.2f} mm")

print(f"\n🔩 STEEL QUANTITY:")
print(f"  - Total steel volume: {total_steel_volume:.2f} mm³")
print(f"  - Total steel mass (ρ=7850 kg/m³): {total_steel_volume*7850/1e9:.3f} kg")

print(f"\n📄 OUTPUT FILES CREATED:")
print(f"  1. {csv_filename.name}")
print(f"  2. {report_filename.name}")
print(f"  3. {fig_filename.name}")
print(f"  4. {fig_filename_svg.name}")

print("\n" + "="*60)
print("POST-PROCESSING COMPLETED SUCCESSFULLY!")
print("="*60)
print("\nYou can now use the CSV file for:")
print("  - CAD/BIM software import")
print("  - Structural drawings generation")
print("  - Construction documentation")
print("  - Further analysis in Excel/Python")

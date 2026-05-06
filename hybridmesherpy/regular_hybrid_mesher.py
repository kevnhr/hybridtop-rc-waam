"""
Regular Hybrid Mesh Generator

This module creates hybrid meshes with regular rectangular elements for both 
continuum and truss domains. The truss domain is centered within the continuum 
domain with controlled alignment.
"""

import numpy as np
from polymesherpy.polymesherpy import ResultPolyMesher, RegularMesher
from grandpy.generateGsC import generateGS
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import PatchCollection, LineCollection


class RegularDomain:
    """Domain class for regular rectangular meshes"""
    
    def __init__(self, Lx, Ly, offset_x=0, offset_y=0):
        """
        Initialize regular rectangular domain
        
        Args:
            Lx: Width of the domain
            Ly: Height of the domain  
            offset_x: X offset from origin (default 0)
            offset_y: Y offset from origin (default 0)
        """
        self.BdBox = np.array([offset_x, offset_x + Lx, offset_y, offset_y + Ly])
        self.Lx = Lx
        self.Ly = Ly
        
    def Dist(self, P):
        """Distance function for rectangular domain"""
        x_in = (P[:, 0] >= self.BdBox[0]) & (P[:, 0] <= self.BdBox[1])
        y_in = (P[:, 1] >= self.BdBox[2]) & (P[:, 1] <= self.BdBox[3])
        inside = x_in & y_in
        return np.where(inside, -1.0, 1.0)  # Negative inside, positive outside
        
    def BC(self, Node, Element=None):
        """
        Apply boundary conditions based on the base mesh template
        This is a placeholder - actual BCs should be inherited from base mesh
        """
        # Return empty boundary conditions - will be set by the hybrid mesher
        Supp = np.zeros((0, 3), dtype=int)
        Load = np.zeros((0, 3))
        return Supp, Load
        
    def PFix(self):
        """Return fixed points (empty for regular domains)"""
        return np.array([])


def create_centered_domain(main_Lx, main_Ly, truss_Lx, truss_Ly):
    """
    Create two domains where the truss domain is centered within the main domain
    
    Args:
        main_Lx, main_Ly: Dimensions of the main (continuum) domain
        truss_Lx, truss_Ly: Dimensions of the truss domain  
        
    Returns:
        main_domain, truss_domain: Two RegularDomain objects
    """
    # Calculate offsets to center the truss domain
    offset_x = (main_Lx - truss_Lx) / 2
    offset_y = (main_Ly - truss_Ly) / 2
    
    main_domain = RegularDomain(main_Lx, main_Ly, 0, 0)
    truss_domain = RegularDomain(truss_Lx, truss_Ly, offset_x, offset_y)
    
    return main_domain, truss_domain


class RegularHybridMesher:
    """
    Create hybrid meshes with regular rectangular elements
    """
    
    def __init__(self, main_Lx, main_Ly, truss_Lx, truss_Ly, element_size, base_mesh=None, Lvl=6, 
                 truss_density_x=1, truss_density_y=1):
        """
        Initialize hybrid mesher with regular rectangular domains
        
        Args:
            main_Lx, main_Ly: Dimensions of main (continuum) domain
            truss_Lx, truss_Ly: Dimensions of truss domain
            element_size: Target element size for both meshes
            base_mesh: Base mesh for boundary conditions and loads
            Lvl: Level for truss generation (default 6)
            truss_density_x: Truss node spacing in X direction (1=all nodes, 2=every other node, etc.)
            truss_density_y: Truss node spacing in Y direction (1=all nodes, 2=every other node, etc.)
        """
        self.main_Lx = main_Lx
        self.main_Ly = main_Ly  
        self.truss_Lx = truss_Lx
        self.truss_Ly = truss_Ly
        self.element_size = element_size
        self.base_mesh = base_mesh
        self.Lvl = Lvl
        self.truss_density_x = truss_density_x
        self.truss_density_y = truss_density_y
        
        # Calculate number of elements in each direction
        self.main_nx = int(np.ceil(main_Lx / element_size))
        self.main_ny = int(np.ceil(main_Ly / element_size))
        self.truss_nx = int(np.ceil(truss_Lx / element_size))
        self.truss_ny = int(np.ceil(truss_Ly / element_size))
        
        # Create domains
        self.main_domain, self.truss_domain = create_centered_domain(
            main_Lx, main_Ly, truss_Lx, truss_Ly
        )
        
        # Generate meshes
        self.main_mesh = RegularMesher(self.main_domain, self.main_nx, self.main_ny)
        self.truss_mesh = RegularMesher(self.truss_domain, self.truss_nx, self.truss_ny)
        
        # Apply boundary conditions from base mesh if provided
        if base_mesh is not None:
            self._apply_base_bc()
            
        # Generate hybrid mesh
        self._generate_hybrid_mesh()
        
    def _apply_base_bc(self):
        """Apply boundary conditions from base mesh to the main continuum mesh"""
        main_Node = self.main_mesh.Node
        eps = 0.1 * np.sqrt(self.main_Lx * self.main_Ly / len(main_Node))
        
        # Get boundary conditions from base mesh
        base_Supp = self.base_mesh.Supp if hasattr(self.base_mesh, 'Supp') else []
        base_Load = self.base_mesh.Load if hasattr(self.base_mesh, 'Load') else []
        
        mapped_Supp = []
        
        # Check if base mesh has Node attribute (standard case)
        if hasattr(self.base_mesh, 'Node'):
            base_Node = self.base_mesh.Node
            
            # Map supports to nearest nodes in the continuum mesh
            for supp in base_Supp:
                # Support format: [node_index, fix_x, fix_y]
                # Get the actual coordinates from the base mesh
                base_node_idx = int(supp[0])
                if base_node_idx < len(base_Node):
                    target_x = base_Node[base_node_idx][0]
                    target_y = base_Node[base_node_idx][1]
                    
                    # Find closest node in the new mesh
                    min_dist = float('inf')
                    closest_node = -1
                    for i, node in enumerate(main_Node):
                        dist = np.sqrt((node[0] - target_x)**2 + (node[1] - target_y)**2)
                        if dist < min_dist:
                            min_dist = dist
                            closest_node = i
                    
                    if closest_node != -1 and min_dist < eps * 5:  # Allow some tolerance
                        mapped_Supp.append([closest_node, supp[1], supp[2]])
                        print(f"  Mapped support at ({target_x:.1f}, {target_y:.1f}) to node {closest_node} at ({main_Node[closest_node][0]:.1f}, {main_Node[closest_node][1]:.1f})")
        
        # Handle case where base mesh has no Node attribute (coordinate-based BCs)
        else:
            print("  Base mesh has no Node attribute. Assuming coordinate-based boundary conditions.")
            for supp in base_Supp:
                # Support format could be:
                # [X, dof1, dof2] -> Assume Y=0 (or closest node at that X)
                # [X, Y, dof1, dof2] -> Use X and Y
                
                if len(supp) == 3:
                    target_x = supp[0]
                    target_y = 0.0 # Default assumption if Y is not provided
                    dof1 = supp[1]
                    dof2 = supp[2]
                    print(f"  Support at X={target_x:.1f} (assuming Y={target_y:.1f})")
                elif len(supp) >= 4:
                    target_x = supp[0]
                    target_y = supp[1]
                    dof1 = supp[2]
                    dof2 = supp[3]
                else:
                    continue
                    
                # Find closest node in the new mesh
                min_dist = float('inf')
                closest_node = -1
                for i, node in enumerate(main_Node):
                    # If Y was assumed 0, maybe we should only check X distance?
                    # But for now let's stick to Euclidean distance to (X, 0)
                    dist = np.sqrt((node[0] - target_x)**2 + (node[1] - target_y)**2)
                    if dist < min_dist:
                        min_dist = dist
                        closest_node = i
                
                # Use a larger tolerance for coordinate-based matching
                if closest_node != -1 and min_dist < eps * 10: 
                    mapped_Supp.append([closest_node, dof1, dof2])
                    print(f"  Mapped support at ({target_x:.1f}, {target_y:.1f}) to node {closest_node} at ({main_Node[closest_node][0]:.1f}, {main_Node[closest_node][1]:.1f})")

        # Map loads to nearest nodes in the continuum mesh
        mapped_Load = []
        
        if hasattr(self.base_mesh, 'Node'):
            base_Node = self.base_mesh.Node
            for load in base_Load:
                # Load format: [node_index, force_x, force_y]
                base_node_idx = int(load[0])
                if base_node_idx < len(base_Node):
                    target_x = base_Node[base_node_idx][0]
                    target_y = base_Node[base_node_idx][1]
                    
                    # Find closest node in the new mesh
                    min_dist = float('inf')
                    closest_node = -1
                    for i, node in enumerate(main_Node):
                        dist = np.sqrt((node[0] - target_x)**2 + (node[1] - target_y)**2)
                        if dist < min_dist:
                            min_dist = dist
                            closest_node = i
                    
                    if closest_node != -1 and min_dist < eps * 5:
                        mapped_Load.append([closest_node, load[1], load[2]])
                        print(f"  Mapped load at ({target_x:.1f}, {target_y:.1f}) to node {closest_node} at ({main_Node[closest_node][0]:.1f}, {main_Node[closest_node][1]:.1f})")
        else:
            # Coordinate-based loads
            for load in base_Load:
                # Load format:
                # [X, Fx, Fy] -> Assume Y=0
                # [X, Y, Fx, Fy] -> Use X and Y
                
                if len(load) == 3:
                    target_x = load[0]
                    target_y = 0.0 # Default assumption
                    fx = load[1]
                    fy = load[2]
                    print(f"  Load at X={target_x:.1f} (assuming Y={target_y:.1f})")
                elif len(load) >= 4:
                    target_x = load[0]
                    target_y = load[1]
                    fx = load[2]
                    fy = load[3]
                else:
                    continue
                    
                # Find closest node
                min_dist = float('inf')
                closest_node = -1
                for i, node in enumerate(main_Node):
                    dist = np.sqrt((node[0] - target_x)**2 + (node[1] - target_y)**2)
                    if dist < min_dist:
                        min_dist = dist
                        closest_node = i
                
                if closest_node != -1 and min_dist < eps * 10:
                    mapped_Load.append([closest_node, fx, fy])
                    print(f"  Mapped load at ({target_x:.1f}, {target_y:.1f}) to node {closest_node} at ({main_Node[closest_node][0]:.1f}, {main_Node[closest_node][1]:.1f})")

        
        # Update main mesh with boundary conditions
        if len(mapped_Supp) > 0:
            self.main_mesh.Supp = np.array(mapped_Supp, dtype=int)
        else:
            self.main_mesh.Supp = np.zeros((0, 3), dtype=int)
            
        if len(mapped_Load) > 0:
            self.main_mesh.Load = np.array(mapped_Load)
        else:
            self.main_mesh.Load = np.zeros((0, 3))
            
        print(f"Applied BCs to continuum mesh: {len(mapped_Supp)} supports, {len(mapped_Load)} loads")
    
    def _generate_hybrid_mesh(self):
        """Generate the hybrid mesh with truss elements"""
        # Get nodes and elements from both meshes
        main_Node, main_Element, main_Supp, main_Load = self.main_mesh.get()
        truss_Node, truss_Element, _, _ = self.truss_mesh.get()
        
        # Make truss mesh compatible with main mesh nodes
        truss_Node_compatible, compatibility_map = self._make_meshes_compatible(
            main_Node, truss_Node
        )
        
        # Update truss mesh elements with compatibility mapping
        truss_Element_compatible = []
        for elem in truss_Element:
            new_elem = [compatibility_map[node_idx] for node_idx in elem]
            truss_Element_compatible.append(new_elem)
        
        # Create reduced truss mesh if density parameters are set
        if self.truss_density_x > 1 or self.truss_density_y > 1:
            truss_Element_reduced = self._reduce_truss_mesh_density(
                main_Node, truss_Element_compatible, compatibility_map
            )
        else:
            truss_Element_reduced = truss_Element_compatible
        
        # Generate truss bars using the compatible truss mesh
        truss_mesh_compatible = ResultPolyMesher(
            main_Node, truss_Element_reduced,  # Use reduced element mesh
            np.zeros((0,3), dtype=int), np.zeros((0,3))
        )
        
        # Generate truss bars
        bars = generateGS(truss_mesh_compatible, self.Lvl)
        
        # Filter bars to ensure they are within the truss domain bounds
        filtered_bars = self._filter_bars_in_domain(bars, main_Node)
        
        # Store results
        self.Node = main_Node
        self.Element = main_Element  
        self.Supp = main_Supp
        self.Load = main_Load
        self.Bars = filtered_bars
        self.truss_domain_bounds = self.truss_domain.BdBox
    
    def _reduce_truss_mesh_density(self, main_Node, truss_Element_compatible, compatibility_map):
        """
        Reduce truss mesh density by keeping only nodes at specified intervals
        and reconstructing elements from those nodes
        
        Args:
            main_Node: Main mesh nodes
            truss_Element_compatible: Truss elements mapped to main mesh indices
            compatibility_map: Mapping from truss to main mesh nodes
            
        Returns:
            Reduced list of truss elements
        """
        truss_bounds = self.truss_domain.BdBox
        
        # Find unique nodes in truss domain
        truss_node_indices = set()
        for elem in truss_Element_compatible:
            for node_idx in elem:
                truss_node_indices.add(node_idx)
        
        # Filter nodes by density pattern - keep nodes at grid intersections
        selected_nodes = set()
        truss_node_list = sorted(list(truss_node_indices))
        
        for node_idx in truss_node_list:
            x, y = main_Node[node_idx]
            # Calculate grid position
            grid_x = int(round((x - truss_bounds[0]) / self.element_size))
            grid_y = int(round((y - truss_bounds[2]) / self.element_size))
            
            # Only keep nodes at the specified density intervals
            if grid_x % self.truss_density_x == 0 and grid_y % self.truss_density_y == 0:
                selected_nodes.add(node_idx)
        
        # Reconstruct elements from the reduced node set
        # Group nodes by their approximate grid position to form new rectangular elements
        node_grid = {}
        for node_idx in selected_nodes:
            x, y = main_Node[node_idx]
            grid_x = int(round((x - truss_bounds[0]) / self.element_size))
            grid_y = int(round((y - truss_bounds[2]) / self.element_size))
            node_grid[(grid_x, grid_y)] = node_idx
        
        # Create rectangular elements from adjacent nodes in the grid
        reduced_elements = []
        grid_positions = list(node_grid.keys())
        
        for grid_x, grid_y in grid_positions:
            # Try to form a rectangular element with neighboring nodes
            # Check if we have nodes at (x, y), (x+dx, y), (x+dx, y+dy), (x, y+dy)
            if ((grid_x + self.truss_density_x, grid_y) in node_grid and
                (grid_x + self.truss_density_x, grid_y + self.truss_density_y) in node_grid and
                (grid_x, grid_y + self.truss_density_y) in node_grid):
                
                # Form a rectangular element
                elem = [
                    node_grid[(grid_x, grid_y)],
                    node_grid[(grid_x + self.truss_density_x, grid_y)],
                    node_grid[(grid_x + self.truss_density_x, grid_y + self.truss_density_y)],
                    node_grid[(grid_x, grid_y + self.truss_density_y)]
                ]
                reduced_elements.append(elem)
        
        print(f"Reduced truss mesh: {len(truss_Element_compatible)} -> {len(reduced_elements)} elements")
        print(f"Truss nodes: {len(truss_node_indices)} -> {len(selected_nodes)} nodes")
        
        return reduced_elements
        
    def _filter_bars_in_domain(self, bars, nodes):
        """Filter bars to ensure they are within the truss domain bounds"""
        if len(bars) == 0:
            return bars
            
        filtered_bars = []
        truss_bounds = self.truss_domain.BdBox
        
        for bar in bars:
            if len(bar) >= 2:
                # Check if both nodes of the bar are within truss domain
                node1 = nodes[bar[0]]
                node2 = nodes[bar[1]]
                
                # Check if both nodes are within truss domain bounds
                in_bounds1 = (truss_bounds[0] <= node1[0] <= truss_bounds[1] and 
                             truss_bounds[2] <= node1[1] <= truss_bounds[3])
                in_bounds2 = (truss_bounds[0] <= node2[0] <= truss_bounds[1] and 
                             truss_bounds[2] <= node2[1] <= truss_bounds[3])
                
                # Only keep bars where both nodes are in the truss domain
                if in_bounds1 and in_bounds2:
                    filtered_bars.append(bar)
        
        return filtered_bars
    
    def _make_meshes_compatible(self, main_Node, truss_Node):
        """Make truss mesh nodes compatible with main mesh nodes"""
        compatibility_map = np.zeros(len(truss_Node), dtype=int)
        
        for i, truss_node in enumerate(truss_Node):
            # Find closest main mesh node
            distances = np.sqrt(np.sum((main_Node - truss_node)**2, axis=1))
            closest_idx = np.argmin(distances)
            compatibility_map[i] = closest_idx
            
        # Use main mesh nodes for the compatible positions
        truss_Node_compatible = main_Node[compatibility_map]
        
        return truss_Node_compatible, compatibility_map
    
    def get(self):
        """Get the hybrid mesh components"""
        return self.Node, self.Element, self.Supp, self.Load, self.Bars
        
    def plot(self, show_elements=True, show_bars=True, show_domains=True):
        """
        Plot the hybrid mesh
        
        Args:
            show_elements: Show continuum elements
            show_bars: Show truss bars
            show_domains: Show domain boundaries
        """
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot continuum elements
        if show_elements:
            patches = []
            for elem in self.Element:
                if len(elem) >= 3:  # Valid polygon
                    polygon = Polygon(self.Node[elem], closed=True)
                    patches.append(polygon)
            
            if patches:
                p = PatchCollection(patches, edgecolors='black', 
                                  facecolors='lightblue', alpha=0.7, linewidth=0.5)
                ax.add_collection(p)
        
        # Plot truss bars
        if show_bars and hasattr(self, 'Bars'):
            if len(self.Bars) > 0:
                lines = []
                for bar in self.Bars:
                    if len(bar) >= 2:
                        line = [self.Node[bar[0]], self.Node[bar[1]]]
                        lines.append(line)
                
                if lines:
                    lc = LineCollection(lines, colors='red', linewidths=2, alpha=0.8)
                    ax.add_collection(lc)
        
        # Plot domain boundaries
        if show_domains:
            # Main domain boundary
            main_rect = Rectangle((0, 0), self.main_Lx, self.main_Ly, 
                                fill=False, edgecolor='blue', linewidth=2, 
                                label='Continuum Domain')
            ax.add_patch(main_rect)
            
            # Truss domain boundary  
            truss_bounds = self.truss_domain_bounds
            truss_rect = Rectangle((truss_bounds[0], truss_bounds[2]), 
                                 self.truss_Lx, self.truss_Ly,
                                 fill=False, edgecolor='red', linewidth=2, 
                                 linestyle='--', label='Truss Domain')
            ax.add_patch(truss_rect)
        
        # Plot supports and loads
        if hasattr(self, 'Supp') and len(self.Supp) > 0:
            support_plotted = False
            for supp in self.Supp:
                node_idx = int(supp[0])
                x, y = self.Node[node_idx]
                if not support_plotted:
                    ax.plot(x, y, '^', color='green', markersize=12, 
                           markeredgecolor='darkgreen', markeredgewidth=2, label='Supports')
                    support_plotted = True
                else:
                    ax.plot(x, y, '^', color='green', markersize=12, 
                           markeredgecolor='darkgreen', markeredgewidth=2)
        
        if hasattr(self, 'Load') and len(self.Load) > 0:
            load_plotted = False
            for load in self.Load:
                node_idx = int(load[0])
                x, y = self.Node[node_idx]
                fx, fy = load[1], load[2]
                
                # Plot load marker
                if not load_plotted:
                    ax.plot(x, y, 'o', color='red', markersize=10, 
                           markeredgecolor='darkred', markeredgewidth=2, label='Loads')
                    load_plotted = True
                else:
                    ax.plot(x, y, 'o', color='red', markersize=10, 
                           markeredgecolor='darkred', markeredgewidth=2)
                
                # Draw load arrow - scale based on force magnitude
                force_mag = np.sqrt(fx**2 + fy**2)
                scale_factor = 0.1  # Adjust this to make arrows visible
                arrow_dx = fx * scale_factor
                arrow_dy = fy * scale_factor
                
                if force_mag > 0:
                    ax.arrow(x, y, arrow_dx, arrow_dy, 
                            head_width=3, head_length=3, 
                            fc='red', ec='darkred', alpha=0.8, linewidth=2)
        
        ax.set_xlim(-5, self.main_Lx + 5)
        ax.set_ylim(-5, self.main_Ly + 5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('Regular Hybrid Mesh (Continuum + Truss Elements)')
        
        return fig, ax


class ResultRegularHybridMesher:
    """Result class for regular hybrid mesher"""
    
    def __init__(self, Node, Element, Supp, Load, Bars):
        self.Node = Node
        self.Element = Element  
        self.Supp = Supp
        self.Load = Load
        self.Bars = Bars
        
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars


class HybridMeshResult:
    """Complete hybrid mesh result with metadata for saving/loading"""
    
    def __init__(self, Node, Element, Supp, Load, Bars, truss_domain_bounds, 
                 main_Lx=None, main_Ly=None, truss_Lx=None, truss_Ly=None, element_size=None):
        self.Node = Node
        self.Element = Element  
        self.Supp = Supp
        self.Load = Load
        self.Bars = Bars
        self.truss_domain_bounds = truss_domain_bounds
        self.main_Lx = main_Lx
        self.main_Ly = main_Ly
        self.truss_Lx = truss_Lx
        self.truss_Ly = truss_Ly
        self.element_size = element_size
    
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars
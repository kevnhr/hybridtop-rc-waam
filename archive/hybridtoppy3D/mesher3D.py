"""
3D Mesh Generation Utilities
============================

Provides 3D mesh generation for hybrid topology optimization:
- Regular hexahedral meshes
- Tetrahedral meshes
- Hybrid meshes combining solid elements and truss bars
- Domain definitions for 3D problems

Coordinate System:
- X: Longitudinal direction (beam length)
- Y: Transverse direction (beam width)
- Z: Vertical direction (beam depth)
"""

import numpy as np
from scipy.spatial import Delaunay
import warnings


class Domain3D:
    """
    3D Domain definition for mesh generation
    
    Defines the bounding box, boundary conditions, and fixed points
    for a 3D structural domain.
    """
    
    def __init__(self, BdBox, name="Domain3D"):
        """
        Initialize 3D domain
        
        Args:
            BdBox: Bounding box [xmin, xmax, ymin, ymax, zmin, zmax]
            name: Domain identifier
        """
        self.BdBox = BdBox
        self.name = name
        self.Lx = BdBox[1] - BdBox[0]
        self.Ly = BdBox[3] - BdBox[2]
        self.Lz = BdBox[5] - BdBox[4]
    
    def PFix(self):
        """Return fixed points (corners by default)"""
        return np.array([
            [self.BdBox[0], self.BdBox[2], self.BdBox[4]],  # corner 0
            [self.BdBox[1], self.BdBox[2], self.BdBox[4]],  # corner 1
            [self.BdBox[1], self.BdBox[3], self.BdBox[4]],  # corner 2
            [self.BdBox[0], self.BdBox[3], self.BdBox[4]],  # corner 3
            [self.BdBox[0], self.BdBox[2], self.BdBox[5]],  # corner 4
            [self.BdBox[1], self.BdBox[2], self.BdBox[5]],  # corner 5
            [self.BdBox[1], self.BdBox[3], self.BdBox[5]],  # corner 6
            [self.BdBox[0], self.BdBox[3], self.BdBox[5]],  # corner 7
        ])
    
    def BC(self, Node, Element):
        """
        Apply boundary conditions (to be overridden)
        
        Returns:
            Supp: Support conditions [node, fix_x, fix_y, fix_z]
            Load: Applied loads [node, Fx, Fy, Fz]
        """
        return np.array([]), np.array([])
    
    def DistFnc(self, P):
        """
        Signed distance function for the domain
        
        Args:
            P: Point coordinates (N×3)
            
        Returns:
            d: Signed distances (positive outside, negative inside)
        """
        x = P[:, 0] if P.ndim > 1 else P[0]
        y = P[:, 1] if P.ndim > 1 else P[1]
        z = P[:, 2] if P.ndim > 1 else P[2]
        
        # Distance to box boundaries
        dx = np.maximum(self.BdBox[0] - x, x - self.BdBox[1])
        dy = np.maximum(self.BdBox[2] - y, y - self.BdBox[3])
        dz = np.maximum(self.BdBox[4] - z, z - self.BdBox[5])
        
        return np.maximum(np.maximum(dx, dy), dz)


class CantileverBeam3D(Domain3D):
    """
    3D Cantilever beam domain
    
    Fixed at x=0, point load at free end (x=Lx)
    """
    
    def __init__(self, Lx, Ly, Lz, load_magnitude=-1.0):
        """
        Args:
            Lx: Beam length (X direction)
            Ly: Beam width (Y direction)
            Lz: Beam depth (Z direction)
            load_magnitude: Load magnitude (negative = downward in Z)
        """
        BdBox = [0, Lx, 0, Ly, 0, Lz]
        super().__init__(BdBox, "Cantilever3D")
        self.load_magnitude = load_magnitude
    
    def BC(self, Node, Element):
        """
        Cantilever BC: fixed at x=0, point load at x=Lx
        """
        eps = 0.01 * min(self.Lx, self.Ly, self.Lz)
        
        # Supports: all DOFs fixed at x=0
        Supp = []
        for i, node in enumerate(Node):
            if node[0] < self.BdBox[0] + eps:
                Supp.append([i, 1, 1, 1])  # Fix x, y, z
        
        # Load: point load at center of free end (x=Lx)
        Load = []
        target_x = self.BdBox[1]
        target_y = 0.5 * (self.BdBox[2] + self.BdBox[3])
        target_z = 0.5 * (self.BdBox[4] + self.BdBox[5])
        
        min_dist = float('inf')
        load_node = 0
        for i, node in enumerate(Node):
            dist = np.sqrt((node[0] - target_x)**2 + 
                          (node[1] - target_y)**2 +
                          (node[2] - target_z)**2)
            if dist < min_dist:
                min_dist = dist
                load_node = i
        
        Load.append([load_node, 0, 0, self.load_magnitude])
        
        return np.array(Supp), np.array(Load)


class SimplySupported3D(Domain3D):
    """
    3D Simply supported beam domain
    
    Supported at two ends in the Z direction
    """
    
    def __init__(self, Lx, Ly, Lz, load_magnitude=-1.0):
        BdBox = [0, Lx, 0, Ly, 0, Lz]
        super().__init__(BdBox, "SimplySupported3D")
        self.load_magnitude = load_magnitude
    
    def BC(self, Node, Element):
        """
        Simply supported: pinned at x=0, roller at x=Lx
        Load at midspan
        """
        eps = 0.01 * min(self.Lx, self.Ly, self.Lz)
        
        Supp = []
        
        # Left support (x=0, z=0): pinned
        for i, node in enumerate(Node):
            if node[0] < self.BdBox[0] + eps and node[2] < self.BdBox[4] + eps:
                Supp.append([i, 1, 1, 1])  # Fix x, y, z
        
        # Right support (x=Lx, z=0): roller (only z fixed)
        for i, node in enumerate(Node):
            if node[0] > self.BdBox[1] - eps and node[2] < self.BdBox[4] + eps:
                Supp.append([i, 0, 1, 1])  # Fix y, z
        
        # Load at midspan top
        Load = []
        target_x = 0.5 * (self.BdBox[0] + self.BdBox[1])
        target_y = 0.5 * (self.BdBox[2] + self.BdBox[3])
        target_z = self.BdBox[5]
        
        min_dist = float('inf')
        load_node = 0
        for i, node in enumerate(Node):
            dist = np.sqrt((node[0] - target_x)**2 + 
                          (node[1] - target_y)**2 +
                          (node[2] - target_z)**2)
            if dist < min_dist:
                min_dist = dist
                load_node = i
        
        Load.append([load_node, 0, 0, self.load_magnitude])
        
        return np.array(Supp), np.array(Load)


class ResultMesher3D:
    """Container for 3D mesh results"""
    
    def __init__(self, Node, Element, Supp, Load, Bars=None):
        self.Node = Node
        self.Element = Element
        self.Supp = Supp
        self.Load = Load
        self.Bars = Bars if Bars is not None else np.array([])
    
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars


def RegularMesher3D(Domain, nx, ny, nz, element_type='hex'):
    """
    Generate a regular 3D mesh
    
    Args:
        Domain: Domain3D object
        nx, ny, nz: Number of elements in each direction
        element_type: 'hex' for hexahedra, 'tet' for tetrahedra
        
    Returns:
        ResultMesher3D object
    """
    BdBox = Domain.BdBox
    
    # Generate nodes
    x = np.linspace(BdBox[0], BdBox[1], nx + 1)
    y = np.linspace(BdBox[2], BdBox[3], ny + 1)
    z = np.linspace(BdBox[4], BdBox[5], nz + 1)
    
    nodes = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                nodes.append([x[i], y[j], z[k]])
    
    Node = np.array(nodes)
    
    # Generate hexahedral elements
    hex_elements = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                # Node indices for hexahedron
                n0 = k * (ny+1) * (nx+1) + j * (nx+1) + i
                n1 = n0 + 1
                n2 = n0 + (nx+1) + 1
                n3 = n0 + (nx+1)
                n4 = n0 + (ny+1) * (nx+1)
                n5 = n4 + 1
                n6 = n4 + (nx+1) + 1
                n7 = n4 + (nx+1)
                
                hex_elements.append([n0, n1, n2, n3, n4, n5, n6, n7])
    
    # Convert to tetrahedra if requested
    if element_type == 'tet':
        Element = _hex_to_tet(hex_elements)
    else:
        Element = hex_elements
    
    # Apply boundary conditions
    Supp, Load = Domain.BC(Node, Element)
    
    return ResultMesher3D(Node, Element, Supp, Load)


def _hex_to_tet(hex_elements):
    """
    Convert hexahedra to tetrahedra
    
    Each hex is split into 6 tetrahedra (consistent diagonal decomposition)
    """
    tet_elements = []
    
    for hex_elem in hex_elements:
        n = hex_elem
        
        # 6 tetrahedra decomposition (consistent diagonal)
        tets = [
            [n[0], n[1], n[3], n[4]],
            [n[1], n[2], n[3], n[6]],
            [n[1], n[4], n[5], n[6]],
            [n[3], n[4], n[6], n[7]],
            [n[1], n[3], n[4], n[6]],
            [n[4], n[5], n[6], n[7]]  # Extra tet for some decompositions
        ]
        
        # Use 5-tet decomposition (more common)
        tets = [
            [n[0], n[1], n[3], n[4]],
            [n[1], n[2], n[3], n[6]],
            [n[1], n[4], n[5], n[6]],
            [n[3], n[4], n[6], n[7]],
            [n[1], n[3], n[4], n[6]]
        ]
        
        tet_elements.extend(tets)
    
    return tet_elements


def generate_bars_3D(Node, Element, Lvl=2, ColTol=0.999999):
    """
    Generate 3D bar connectivity from mesh
    
    Uses element connectivity to build bar network with level-based expansion.
    
    Args:
        Node: Node coordinates (N×3)
        Element: Element connectivity
        Lvl: Connectivity level (1=direct neighbors, 2=neighbors of neighbors, etc.)
        ColTol: Collinearity tolerance
        
    Returns:
        Bars: Bar connectivity array (M×2)
    """
    from scipy.sparse import lil_matrix, identity, csr_matrix, tril
    
    Nn = len(Node)
    Ne = len(Element)
    
    # Build adjacency matrix from element connectivity
    A1 = lil_matrix((Nn, Nn))
    for elem in Element:
        for i in elem:
            for j in elem:
                if i != j:
                    A1[i, j] = 1
    
    A1 = A1 - identity(Nn)
    An = A1.copy()
    
    # Level 1 connectivity
    I, J = An.nonzero()
    Bars = np.column_stack([I, J])
    
    # Direction vectors
    D = Node[I] - Node[J]
    L = np.linalg.norm(D, axis=1)
    L[L < 1e-10] = 1e-10
    D = D / L[:, np.newaxis]
    
    # Higher levels
    for level in range(2, Lvl + 1):
        Aold = An.copy()
        An = (An * A1).astype(bool)
        Gn = An - Aold
        Gn.setdiag(0)
        
        I, J = np.nonzero(Gn)
        if len(I) == 0:
            print(f'-INFO- No new bars at Level {level}')
            break
        
        # New bar directions
        newD = Node[I] - Node[J]
        newL = np.linalg.norm(newD, axis=1)
        newL[newL < 1e-10] = 1e-10
        newD = newD / newL[:, np.newaxis]
        
        # Collinearity check (3D)
        RemoveFlag = np.zeros(len(I), dtype=bool)
        Nb = len(Bars)
        
        p = 0
        m = 0
        
        for node_j in range(Nn):
            # Find new bars starting at node_j
            for p in range(p, len(I)):
                if I[p] >= node_j:
                    break
            
            q = p
            for q in range(p, len(I)):
                if I[q] > node_j:
                    break
            if I[q] > node_j:
                q -= 1
            
            if I[p] == node_j:
                # Find old bars starting at node_j
                for m in range(m, Nb):
                    if Bars[m, 0] >= node_j:
                        break
                
                n = m
                for n in range(m, Nb):
                    if Bars[n, 0] > node_j:
                        break
                if n < Nb and Bars[n, 0] > node_j:
                    n -= 1
                
                if n < Nb and Bars[m, 0] == node_j:
                    # Dot product for collinearity (3D)
                    C = np.max(np.abs(D[m:n+1] @ newD[p:q+1].T), axis=0)
                    RemoveFlag[p:q+1] = C > ColTol
        
        # Remove collinear bars and ensure symmetry
        valid_idx = np.where(~RemoveFlag)[0]
        if len(valid_idx) > 0:
            H = csr_matrix((np.ones(len(valid_idx)), 
                           (I[valid_idx], J[valid_idx])), shape=(Nn, Nn))
            I, J = np.nonzero(H + H.T)
            
            print(f'Level {level}: Removed {len(RemoveFlag) - len(I)//2} collinear bars')
            
            Bars = np.vstack([Bars, np.column_stack([I, J])])
            Bars = Bars[Bars[:, 0].argsort()]
            
            D = Node[Bars[:, 0]] - Node[Bars[:, 1]]
            L = np.linalg.norm(D, axis=1)
            L[L < 1e-10] = 1e-10
            D = D / L[:, np.newaxis]
    
    # Remove duplicates (keep lower triangle)
    A = csr_matrix((np.ones(len(Bars)), (Bars[:, 0], Bars[:, 1])), shape=(Nn, Nn))
    I, J = tril(A).nonzero()
    Bars = np.column_stack([I, J])
    
    return Bars


class HybridMesher3D:
    """
    3D Hybrid mesh generator combining solid elements and truss bars
    
    Creates a mesh with:
    - Solid elements (hex or tet) for the main domain
    - Truss bars for reinforcement within a subdomain
    """
    
    def __init__(self, Domain, nx, ny, nz, 
                 truss_bounds=None, Lvl=2,
                 element_type='hex',
                 truss_density_x=1, truss_density_y=1, truss_density_z=1):
        """
        Args:
            Domain: Domain3D object
            nx, ny, nz: Number of elements
            truss_bounds: Subdomain for truss [xmin, xmax, ymin, ymax, zmin, zmax]
            Lvl: Bar connectivity level
            element_type: 'hex' or 'tet'
            truss_density_x/y/z: Truss node spacing
        """
        self.Domain = Domain
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.truss_bounds = truss_bounds
        self.Lvl = Lvl
        self.element_type = element_type
        self.truss_density = (truss_density_x, truss_density_y, truss_density_z)
        
        self._generate_mesh()
    
    def _generate_mesh(self):
        """Generate the hybrid mesh"""
        # Generate base mesh
        mesh = RegularMesher3D(self.Domain, self.nx, self.ny, self.nz, 
                               self.element_type)
        
        self.Node = mesh.Node
        self.Element = mesh.Element
        self.Supp = mesh.Supp
        self.Load = mesh.Load
        
        # Generate bars in truss domain
        if self.truss_bounds is None:
            # Use entire domain
            self.truss_bounds = self.Domain.BdBox
        
        # Filter nodes in truss domain
        truss_node_mask = self._nodes_in_bounds(self.Node, self.truss_bounds)
        
        # Apply density reduction
        truss_node_mask = self._apply_density_filter(truss_node_mask)
        
        truss_node_indices = np.where(truss_node_mask)[0]
        
        if len(truss_node_indices) < 2:
            self.Bars = np.array([])
            return
        
        # Generate bars between truss nodes
        self.Bars = self._generate_truss_bars(truss_node_indices)
    
    def _nodes_in_bounds(self, Node, bounds):
        """Check which nodes are inside bounds"""
        x, y, z = Node[:, 0], Node[:, 1], Node[:, 2]
        
        in_x = (x >= bounds[0]) & (x <= bounds[1])
        in_y = (y >= bounds[2]) & (y <= bounds[3])
        in_z = (z >= bounds[4]) & (z <= bounds[5])
        
        return in_x & in_y & in_z
    
    def _apply_density_filter(self, mask):
        """Apply truss density reduction"""
        dx, dy, dz = self.truss_density
        
        if dx == 1 and dy == 1 and dz == 1:
            return mask
        
        # Calculate grid indices
        BdBox = self.Domain.BdBox
        element_size = (BdBox[1] - BdBox[0]) / self.nx
        
        new_mask = np.zeros_like(mask)
        
        for i, node in enumerate(self.Node):
            if mask[i]:
                grid_x = int(round((node[0] - BdBox[0]) / element_size))
                grid_y = int(round((node[1] - BdBox[2]) / element_size))
                grid_z = int(round((node[2] - BdBox[4]) / element_size))
                
                if grid_x % dx == 0 and grid_y % dy == 0 and grid_z % dz == 0:
                    new_mask[i] = True
        
        return new_mask
    
    def _generate_truss_bars(self, node_indices):
        """Generate bars connecting truss nodes"""
        from scipy.sparse import lil_matrix, csr_matrix, tril
        
        n_nodes = len(self.Node)
        n_truss = len(node_indices)
        
        # Build adjacency for truss nodes only
        # Use Delaunay triangulation for initial connectivity
        truss_nodes = self.Node[node_indices]
        
        try:
            tri = Delaunay(truss_nodes)
            
            # Extract edges from tetrahedra
            edges = set()
            for simplex in tri.simplices:
                for i in range(4):
                    for j in range(i+1, 4):
                        # Map back to global indices
                        n1 = node_indices[simplex[i]]
                        n2 = node_indices[simplex[j]]
                        if n1 > n2:
                            n1, n2 = n2, n1
                        edges.add((n1, n2))
            
            Bars = np.array(list(edges))
            
        except Exception as e:
            warnings.warn(f"Delaunay failed: {e}. Using nearest neighbor approach.")
            Bars = self._generate_bars_knn(node_indices)
        
        # Expand connectivity levels
        if self.Lvl > 1:
            Bars = self._expand_bar_levels(Bars, node_indices)
        
        return Bars
    
    def _generate_bars_knn(self, node_indices, k=6):
        """Fallback bar generation using k-nearest neighbors"""
        from scipy.spatial import cKDTree
        
        truss_nodes = self.Node[node_indices]
        tree = cKDTree(truss_nodes)
        
        edges = set()
        for i, idx in enumerate(node_indices):
            _, neighbors = tree.query(truss_nodes[i], k=min(k+1, len(node_indices)))
            
            for j in neighbors[1:]:  # Skip self
                n1, n2 = idx, node_indices[j]
                if n1 > n2:
                    n1, n2 = n2, n1
                edges.add((n1, n2))
        
        return np.array(list(edges))
    
    def _expand_bar_levels(self, Bars, node_indices):
        """Expand bar connectivity to higher levels"""
        # This would implement the level expansion similar to generateGs
        # For simplicity, returning base bars
        return Bars
    
    def get(self):
        """Return mesh components"""
        return self.Node, self.Element, self.Supp, self.Load, self.Bars
    
    def get_result(self):
        """Return as ResultMesher3D"""
        return ResultMesher3D(self.Node, self.Element, self.Supp, self.Load, self.Bars)
    
    def plot(self):
        """Visualize the 3D mesh"""
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        
        fig = plt.figure(figsize=(12, 5))
        
        # Plot 1: Nodes and domain
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(self.Node[:, 0], self.Node[:, 1], self.Node[:, 2], 
                   c='blue', s=1, alpha=0.3)
        ax1.set_title('Mesh Nodes')
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        
        # Plot 2: Bars
        ax2 = fig.add_subplot(122, projection='3d')
        
        if len(self.Bars) > 0:
            lines = []
            for bar in self.Bars:
                p1 = self.Node[bar[0]]
                p2 = self.Node[bar[1]]
                lines.append([p1, p2])
            
            lc = Line3DCollection(lines, colors='red', linewidths=0.5)
            ax2.add_collection3d(lc)
            
            ax2.set_xlim(self.Node[:, 0].min(), self.Node[:, 0].max())
            ax2.set_ylim(self.Node[:, 1].min(), self.Node[:, 1].max())
            ax2.set_zlim(self.Node[:, 2].min(), self.Node[:, 2].max())
        
        ax2.set_title(f'Truss Bars ({len(self.Bars)})')
        ax2.set_xlabel('X')
        ax2.set_ylabel('Y')
        ax2.set_zlabel('Z')
        
        plt.tight_layout()
        return fig


# ================== UTILITY CLASSES ==================

class CompatibleMesh3D:
    """Compatibility wrapper for mesh objects"""
    
    def __init__(self, Node, Element, Supp, Load, Bars):
        self.Node = np.array(Node)
        self.Element = Element
        self.Supp = np.array(Supp)
        self.Load = np.array(Load)
        self.Bars = np.array(Bars) if len(Bars) > 0 else np.array([])
    
    def get(self):
        return self.Node, self.Element, self.Supp, self.Load, self.Bars

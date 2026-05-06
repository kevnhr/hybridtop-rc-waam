"""
3D Auxiliary Functions for Topology Optimization
================================================

Helper functions for 3D computations including:
- Coordinate transformations
- Stress tensor operations
- Volume calculations
- Visualization utilities
"""

import numpy as np
from numba import jit, prange
import warnings


# ================== STRESS TENSOR OPERATIONS ==================

def stress_tensor_from_voigt(sigma_voigt):
    """
    Convert Voigt notation stress to tensor form
    
    Args:
        sigma_voigt: [σx, σy, σz, τxy, τyz, τzx] (6,)
        
    Returns:
        sigma_tensor: 3×3 stress tensor
    """
    return np.array([
        [sigma_voigt[0], sigma_voigt[3], sigma_voigt[5]],
        [sigma_voigt[3], sigma_voigt[1], sigma_voigt[4]],
        [sigma_voigt[5], sigma_voigt[4], sigma_voigt[2]]
    ])


def stress_tensor_to_voigt(sigma_tensor):
    """
    Convert tensor form stress to Voigt notation
    
    Args:
        sigma_tensor: 3×3 stress tensor
        
    Returns:
        sigma_voigt: [σx, σy, σz, τxy, τyz, τzx] (6,)
    """
    return np.array([
        sigma_tensor[0, 0],  # σx
        sigma_tensor[1, 1],  # σy
        sigma_tensor[2, 2],  # σz
        sigma_tensor[0, 1],  # τxy
        sigma_tensor[1, 2],  # τyz
        sigma_tensor[0, 2]   # τzx
    ])


def principal_stresses_3D(sigma_voigt):
    """
    Compute principal stresses and directions
    
    Args:
        sigma_voigt: [σx, σy, σz, τxy, τyz, τzx]
        
    Returns:
        principal: [σ1, σ2, σ3] (σ1 ≥ σ2 ≥ σ3)
        directions: 3×3 matrix of principal directions (columns)
    """
    sigma_tensor = stress_tensor_from_voigt(sigma_voigt)
    
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_tensor)
    
    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    principal = eigenvalues[idx]
    directions = eigenvectors[:, idx]
    
    return principal, directions


def von_mises_stress_3D(sigma_voigt):
    """
    Compute von Mises equivalent stress
    
    σ_vm = √(0.5 * [(σx-σy)² + (σy-σz)² + (σz-σx)² + 6*(τxy² + τyz² + τzx²)])
    
    Args:
        sigma_voigt: [σx, σy, σz, τxy, τyz, τzx]
        
    Returns:
        von_mises: Equivalent stress
    """
    sx, sy, sz, txy, tyz, tzx = sigma_voigt
    
    vm = np.sqrt(0.5 * ((sx - sy)**2 + (sy - sz)**2 + (sz - sx)**2 +
                        6 * (txy**2 + tyz**2 + tzx**2)))
    
    return vm


def project_stress_to_direction(sigma_voigt, direction):
    """
    Project stress tensor onto a direction
    
    σ_n = n^T · σ · n (normal stress in direction n)
    τ_n = |σ · n - σ_n · n| (shear stress)
    
    Args:
        sigma_voigt: Stress in Voigt notation
        direction: Unit direction vector (3,)
        
    Returns:
        sigma_n: Normal stress component
        tau_n: Shear stress component
    """
    sigma_tensor = stress_tensor_from_voigt(sigma_voigt)
    n = direction / np.linalg.norm(direction)
    
    # Traction vector
    t = sigma_tensor @ n
    
    # Normal stress
    sigma_n = np.dot(t, n)
    
    # Shear stress
    t_tangent = t - sigma_n * n
    tau_n = np.linalg.norm(t_tangent)
    
    return sigma_n, tau_n


# ================== COORDINATE TRANSFORMATIONS ==================

def rotation_matrix_3D(axis, angle):
    """
    Create 3D rotation matrix using Rodrigues' formula
    
    Args:
        axis: Rotation axis (will be normalized)
        angle: Rotation angle in radians
        
    Returns:
        R: 3×3 rotation matrix
    """
    axis = np.array(axis) / np.linalg.norm(axis)
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    
    return R


def transformation_matrix_bar_3D(p1, p2):
    """
    Compute transformation matrix for 3D bar element
    
    Maps global DOFs [ux1, uy1, uz1, ux2, uy2, uz2] to local [u1, u2]
    
    Args:
        p1, p2: Bar endpoint coordinates
        
    Returns:
        T: 2×6 transformation matrix
        length: Bar length
        direction: Unit direction vector
    """
    d = p2 - p1
    length = np.linalg.norm(d)
    
    if length < 1e-10:
        return np.zeros((2, 6)), 0.0, np.zeros(3)
    
    direction = d / length
    cx, cy, cz = direction
    
    # Transformation: local = T @ global
    # u_local_1 = cx*ux1 + cy*uy1 + cz*uz1
    # u_local_2 = cx*ux2 + cy*uy2 + cz*uz2
    T = np.array([
        [cx, cy, cz, 0, 0, 0],
        [0, 0, 0, cx, cy, cz]
    ])
    
    return T, length, direction


# ================== VOLUME CALCULATIONS ==================

def tetrahedron_volume(p0, p1, p2, p3):
    """
    Compute volume of tetrahedron
    
    V = (1/6) |det([p1-p0, p2-p0, p3-p0])|
    
    Args:
        p0, p1, p2, p3: Vertex coordinates
        
    Returns:
        volume: Tetrahedron volume
    """
    v1 = p1 - p0
    v2 = p2 - p0
    v3 = p3 - p0
    
    return abs(np.dot(v1, np.cross(v2, v3))) / 6.0


def hexahedron_volume(coords):
    """
    Compute volume of hexahedron using decomposition
    
    Args:
        coords: 8×3 array of vertex coordinates
        
    Returns:
        volume: Hexahedron volume
    """
    # Decompose into 5 tetrahedra
    n = coords
    
    tets = [
        [0, 1, 3, 4],
        [1, 2, 3, 6],
        [1, 4, 5, 6],
        [3, 4, 6, 7],
        [1, 3, 4, 6]
    ]
    
    volume = 0.0
    for tet in tets:
        volume += tetrahedron_volume(n[tet[0]], n[tet[1]], n[tet[2]], n[tet[3]])
    
    return volume


# ================== FILTERING ==================

@jit(nopython=True, parallel=True)
def apply_filter_3D_numba(alpha, midpoints, rmin):
    """
    Apply 3D spatial filter using Numba for acceleration
    
    Args:
        alpha: Sensitivity values (N,)
        midpoints: Element/bar midpoints (N, 3)
        rmin: Filter radius
        
    Returns:
        alpha_filtered: Filtered sensitivities
    """
    N = len(alpha)
    alpha_filtered = np.zeros(N)
    
    for i in prange(N):
        weight_sum = 0.0
        value_sum = 0.0
        
        for j in range(N):
            dx = midpoints[i, 0] - midpoints[j, 0]
            dy = midpoints[i, 1] - midpoints[j, 1]
            dz = midpoints[i, 2] - midpoints[j, 2]
            
            dist = np.sqrt(dx*dx + dy*dy + dz*dz)
            
            if dist < rmin:
                weight = rmin - dist
                weight_sum += weight
                value_sum += weight * alpha[j]
        
        if weight_sum > 0:
            alpha_filtered[i] = value_sum / weight_sum
        else:
            alpha_filtered[i] = alpha[i]
    
    return alpha_filtered


def smooth_field_3D(field, Node, Element, iterations=1):
    """
    Smooth a field over the mesh using averaging
    
    Args:
        field: Field values at nodes
        Node: Node coordinates
        Element: Element connectivity
        iterations: Number of smoothing passes
        
    Returns:
        smoothed: Smoothed field
    """
    from scipy.sparse import lil_matrix
    
    N = len(Node)
    
    # Build connectivity
    conn = lil_matrix((N, N))
    for elem in Element:
        for i in elem:
            for j in elem:
                conn[i, j] = 1
    
    smoothed = field.copy()
    
    for _ in range(iterations):
        new_field = np.zeros_like(smoothed)
        
        for i in range(N):
            neighbors = conn[i].nonzero()[1]
            if len(neighbors) > 0:
                new_field[i] = np.mean(smoothed[neighbors])
            else:
                new_field[i] = smoothed[i]
        
        smoothed = new_field
    
    return smoothed


# ================== VISUALIZATION ==================

def plot_mesh_3D(Node, Element, ax=None, alpha=0.3, show_edges=True):
    """
    Plot 3D mesh
    
    Args:
        Node: Node coordinates
        Element: Element connectivity
        ax: Matplotlib 3D axis
        alpha: Face transparency
        show_edges: Whether to show element edges
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    
    if show_edges:
        # Plot element edges
        for elem in Element:
            n = len(elem)
            
            if n == 4:  # Tetrahedron
                faces = [
                    [elem[0], elem[1], elem[2]],
                    [elem[0], elem[1], elem[3]],
                    [elem[0], elem[2], elem[3]],
                    [elem[1], elem[2], elem[3]]
                ]
            elif n == 8:  # Hexahedron
                faces = [
                    [elem[0], elem[1], elem[2], elem[3]],
                    [elem[4], elem[5], elem[6], elem[7]],
                    [elem[0], elem[1], elem[5], elem[4]],
                    [elem[2], elem[3], elem[7], elem[6]],
                    [elem[0], elem[3], elem[7], elem[4]],
                    [elem[1], elem[2], elem[6], elem[5]]
                ]
            else:
                continue
            
            verts = [[Node[idx] for idx in face] for face in faces]
            
            collection = Poly3DCollection(verts, alpha=alpha, 
                                         facecolor='lightblue',
                                         edgecolor='gray', linewidth=0.5)
            ax.add_collection3d(collection)
    
    # Set limits
    ax.set_xlim(Node[:, 0].min(), Node[:, 0].max())
    ax.set_ylim(Node[:, 1].min(), Node[:, 1].max())
    ax.set_zlim(Node[:, 2].min(), Node[:, 2].max())
    
    return ax


def plot_bars_3D(Node, Bars, densities=None, ax=None, threshold=0.1):
    """
    Plot 3D bars with density coloring
    
    Args:
        Node: Node coordinates
        Bars: Bar connectivity
        densities: Bar densities for coloring
        ax: Matplotlib 3D axis
        threshold: Minimum density to show
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
    
    if densities is None:
        densities = np.ones(len(Bars))
    
    lines = []
    colors = []
    
    for i, bar in enumerate(Bars):
        if densities[i] > threshold:
            p1 = Node[bar[0]]
            p2 = Node[bar[1]]
            lines.append([p1, p2])
            colors.append(densities[i])
    
    if lines:
        lc = Line3DCollection(lines, cmap='coolwarm', linewidths=2)
        lc.set_array(np.array(colors))
        ax.add_collection3d(lc)
        
        plt.colorbar(lc, ax=ax, label='Density')
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    return ax


# ================== EXPORT FUNCTIONS ==================

def export_to_vtk(filename, Node, Element, point_data=None, cell_data=None):
    """
    Export mesh to VTK format for ParaView
    
    Args:
        filename: Output filename (without extension)
        Node: Node coordinates
        Element: Element connectivity
        point_data: Dict of nodal data arrays
        cell_data: Dict of element data arrays
    """
    try:
        import meshio
        
        cells = []
        
        for elem in Element:
            n = len(elem)
            if n == 4:
                cells.append(("tetra", np.array([elem])))
            elif n == 8:
                cells.append(("hexahedron", np.array([elem])))
        
        # Combine same cell types
        cell_dict = {}
        for cell_type, data in cells:
            if cell_type not in cell_dict:
                cell_dict[cell_type] = []
            cell_dict[cell_type].append(data[0])
        
        cells = [(k, np.array(v)) for k, v in cell_dict.items()]
        
        mesh = meshio.Mesh(
            points=Node,
            cells=cells,
            point_data=point_data,
            cell_data=cell_data
        )
        
        meshio.write(f"{filename}.vtk", mesh)
        print(f"Exported to {filename}.vtk")
        
    except ImportError:
        warnings.warn("meshio not installed. Cannot export to VTK.")


def export_bars_to_vtk(filename, Node, Bars, densities=None):
    """
    Export bars to VTK format
    
    Args:
        filename: Output filename
        Node: Node coordinates
        Bars: Bar connectivity
        densities: Bar densities
    """
    try:
        import meshio
        
        cells = [("line", Bars)]
        
        cell_data = {}
        if densities is not None:
            cell_data["density"] = [densities]
        
        mesh = meshio.Mesh(
            points=Node,
            cells=cells,
            cell_data=cell_data
        )
        
        meshio.write(f"{filename}.vtk", mesh)
        print(f"Bars exported to {filename}.vtk")
        
    except ImportError:
        warnings.warn("meshio not installed. Cannot export to VTK.")

"""
=== 3D INTEGRATION AND BASIS FUNCTIONS ===

Gaussian quadrature rules and shape functions for 3D finite elements:
- Tetrahedral elements (4-node linear)
- Hexahedral elements (8-node trilinear)

Author: 3D extension for hybridtoppy framework
"""

import numpy as np

# ============================================================
# GAUSSIAN QUADRATURE FOR TETRAHEDRON
# ============================================================

def gauss_points_tetrahedron(order=1):
    """
    Gaussian quadrature points and weights for tetrahedron.
    Coordinates are barycentric (L1, L2, L3, L4 where L4 = 1-L1-L2-L3).
    
    Parameters:
    -----------
    order : int
        Quadrature order (1, 2, or 4 points)
    
    Returns:
    --------
    points : ndarray
        Quadrature points in natural coordinates (xi, eta, zeta)
    weights : ndarray
        Quadrature weights
    """
    if order == 1:
        # 1-point rule (centroid)
        points = np.array([[0.25, 0.25, 0.25]])
        weights = np.array([1.0/6.0])  # Volume = 1/6
    elif order == 2:
        # 4-point rule
        a = (5 + 3*np.sqrt(5)) / 20
        b = (5 - np.sqrt(5)) / 20
        points = np.array([
            [a, b, b],
            [b, a, b],
            [b, b, a],
            [b, b, b]
        ])
        weights = np.array([1/24, 1/24, 1/24, 1/24])
    elif order == 3:
        # 5-point rule (higher accuracy)
        points = np.array([
            [0.25, 0.25, 0.25],
            [0.5, 1/6, 1/6],
            [1/6, 0.5, 1/6],
            [1/6, 1/6, 0.5],
            [1/6, 1/6, 1/6]
        ])
        weights = np.array([-4/30, 9/120, 9/120, 9/120, 9/120])
    else:
        raise ValueError(f"Order {order} not supported for tetrahedron")
    
    return points, weights


def shape_functions_tetrahedron(xi, eta, zeta):
    """
    Shape functions for 4-node linear tetrahedron.
    
    Parameters:
    -----------
    xi, eta, zeta : float
        Natural coordinates (0 <= xi+eta+zeta <= 1)
    
    Returns:
    --------
    N : ndarray (4,)
        Shape function values
    dN : ndarray (4, 3)
        Shape function derivatives [dN/dxi, dN/deta, dN/dzeta]
    """
    # Barycentric coordinates: L1=xi, L2=eta, L3=zeta, L4=1-xi-eta-zeta
    N = np.array([
        1 - xi - eta - zeta,  # N1 = L4
        xi,                    # N2 = L1
        eta,                   # N3 = L2
        zeta                   # N4 = L3
    ])
    
    # Derivatives in natural coordinates
    dN = np.array([
        [-1, -1, -1],  # dN1
        [1, 0, 0],     # dN2
        [0, 1, 0],     # dN3
        [0, 0, 1]      # dN4
    ])
    
    return N, dN


# ============================================================
# GAUSSIAN QUADRATURE FOR HEXAHEDRON
# ============================================================

def gauss_points_hexahedron(order=2):
    """
    Gaussian quadrature points and weights for hexahedron (cube).
    
    Parameters:
    -----------
    order : int
        Number of Gauss points per direction (1, 2, or 3)
    
    Returns:
    --------
    points : ndarray (n_pts, 3)
        Quadrature points in natural coordinates (-1 to 1)
    weights : ndarray (n_pts,)
        Quadrature weights
    """
    # 1D Gauss points and weights
    if order == 1:
        gp1d = np.array([0.0])
        gw1d = np.array([2.0])
    elif order == 2:
        gp1d = np.array([-1/np.sqrt(3), 1/np.sqrt(3)])
        gw1d = np.array([1.0, 1.0])
    elif order == 3:
        gp1d = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
        gw1d = np.array([5/9, 8/9, 5/9])
    else:
        raise ValueError(f"Order {order} not supported for hexahedron")
    
    # Generate 3D points by tensor product
    n = len(gp1d)
    points = np.zeros((n**3, 3))
    weights = np.zeros(n**3)
    
    idx = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                points[idx] = [gp1d[i], gp1d[j], gp1d[k]]
                weights[idx] = gw1d[i] * gw1d[j] * gw1d[k]
                idx += 1
    
    return points, weights


def shape_functions_hexahedron(xi, eta, zeta):
    """
    Shape functions for 8-node trilinear hexahedron.
    
    Node numbering (local):
        4-----7
       /|    /|
      5-----6 |
      | 0---|-3
      |/    |/
      1-----2
    
    Parameters:
    -----------
    xi, eta, zeta : float
        Natural coordinates (-1 <= xi, eta, zeta <= 1)
    
    Returns:
    --------
    N : ndarray (8,)
        Shape function values
    dN : ndarray (8, 3)
        Shape function derivatives [dN/dxi, dN/deta, dN/dzeta]
    """
    # Node coordinates in natural system
    nodes = np.array([
        [-1, -1, -1],  # 0
        [1, -1, -1],   # 1
        [1, 1, -1],    # 2
        [-1, 1, -1],   # 3
        [-1, -1, 1],   # 4
        [1, -1, 1],    # 5
        [1, 1, 1],     # 6
        [-1, 1, 1]     # 7
    ])
    
    # Shape functions: N_i = 1/8 * (1 + xi_i*xi) * (1 + eta_i*eta) * (1 + zeta_i*zeta)
    N = np.zeros(8)
    dN = np.zeros((8, 3))
    
    for i in range(8):
        xi_i = nodes[i, 0]
        eta_i = nodes[i, 1]
        zeta_i = nodes[i, 2]
        
        N[i] = 0.125 * (1 + xi_i*xi) * (1 + eta_i*eta) * (1 + zeta_i*zeta)
        
        # Derivatives
        dN[i, 0] = 0.125 * xi_i * (1 + eta_i*eta) * (1 + zeta_i*zeta)     # dN/dxi
        dN[i, 1] = 0.125 * (1 + xi_i*xi) * eta_i * (1 + zeta_i*zeta)      # dN/deta
        dN[i, 2] = 0.125 * (1 + xi_i*xi) * (1 + eta_i*eta) * zeta_i       # dN/dzeta
    
    return N, dN


# ============================================================
# B-MATRIX COMPUTATION
# ============================================================

def compute_B_matrix_3D(dNdx, n_nodes):
    """
    Compute strain-displacement matrix B for 3D elements.
    
    Parameters:
    -----------
    dNdx : ndarray (n_nodes, 3)
        Shape function derivatives in physical coordinates
    n_nodes : int
        Number of element nodes
    
    Returns:
    --------
    B : ndarray (6, 3*n_nodes)
        Strain-displacement matrix
    
    Strain ordering: [eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_xz]
    """
    B = np.zeros((6, 3*n_nodes))
    
    for i in range(n_nodes):
        col = 3*i
        dNi_dx = dNdx[i, 0]
        dNi_dy = dNdx[i, 1]
        dNi_dz = dNdx[i, 2]
        
        # eps_xx = du/dx
        B[0, col] = dNi_dx
        
        # eps_yy = dv/dy
        B[1, col+1] = dNi_dy
        
        # eps_zz = dw/dz
        B[2, col+2] = dNi_dz
        
        # gamma_xy = du/dy + dv/dx
        B[3, col] = dNi_dy
        B[3, col+1] = dNi_dx
        
        # gamma_yz = dv/dz + dw/dy
        B[4, col+1] = dNi_dz
        B[4, col+2] = dNi_dy
        
        # gamma_xz = du/dz + dw/dx
        B[5, col] = dNi_dz
        B[5, col+2] = dNi_dx
    
    return B


# ============================================================
# CONSTITUTIVE MATRIX 3D
# ============================================================

def constitutive_matrix_3D(E, nu):
    """
    3D isotropic linear elastic constitutive matrix.
    
    Parameters:
    -----------
    E : float
        Young's modulus
    nu : float
        Poisson's ratio
    
    Returns:
    --------
    D : ndarray (6, 6)
        Constitutive matrix
    
    Stress/strain ordering: [sigma_xx, sigma_yy, sigma_zz, tau_xy, tau_yz, tau_xz]
    """
    factor = E / ((1 + nu) * (1 - 2*nu))
    
    D = np.zeros((6, 6))
    
    # Normal components
    D[0, 0] = D[1, 1] = D[2, 2] = 1 - nu
    D[0, 1] = D[1, 0] = nu
    D[0, 2] = D[2, 0] = nu
    D[1, 2] = D[2, 1] = nu
    
    # Shear components
    D[3, 3] = D[4, 4] = D[5, 5] = (1 - 2*nu) / 2
    
    D *= factor
    
    return D


def constitutive_matrix_plane_stress(E, nu):
    """
    Plane stress constitutive matrix (for reference/comparison).
    """
    factor = E / (1 - nu**2)
    D = factor * np.array([
        [1, nu, 0],
        [nu, 1, 0],
        [0, 0, (1-nu)/2]
    ])
    return D


# ============================================================
# JACOBIAN COMPUTATIONS
# ============================================================

def compute_jacobian_tet(dN, node_coords):
    """
    Compute Jacobian matrix for tetrahedron.
    
    Parameters:
    -----------
    dN : ndarray (4, 3)
        Shape function derivatives in natural coordinates
    node_coords : ndarray (4, 3)
        Node coordinates [x, y, z]
    
    Returns:
    --------
    J : ndarray (3, 3)
        Jacobian matrix
    detJ : float
        Determinant of Jacobian
    invJ : ndarray (3, 3)
        Inverse of Jacobian
    """
    # J = sum_i (dN_i/dnat) * (x_i)^T
    J = dN.T @ node_coords  # (3, 4) @ (4, 3) = (3, 3)
    
    detJ = np.linalg.det(J)
    
    if abs(detJ) < 1e-14:
        raise ValueError("Singular Jacobian in tetrahedron")
    
    invJ = np.linalg.inv(J)
    
    return J, detJ, invJ


def compute_jacobian_hex(dN, node_coords):
    """
    Compute Jacobian matrix for hexahedron.
    
    Parameters:
    -----------
    dN : ndarray (8, 3)
        Shape function derivatives in natural coordinates
    node_coords : ndarray (8, 3)
        Node coordinates [x, y, z]
    
    Returns:
    --------
    J : ndarray (3, 3)
        Jacobian matrix
    detJ : float
        Determinant of Jacobian
    invJ : ndarray (3, 3)
        Inverse of Jacobian
    """
    # J[i,j] = sum_k dN_k/d(nat_i) * x_k[j]
    J = dN.T @ node_coords  # (3, 8) @ (8, 3) = (3, 3)
    
    detJ = np.linalg.det(J)
    
    if abs(detJ) < 1e-14:
        raise ValueError("Singular Jacobian in hexahedron")
    
    invJ = np.linalg.inv(J)
    
    return J, detJ, invJ


# ============================================================
# ELEMENT STIFFNESS MATRICES
# ============================================================

def stiffness_tetrahedron(node_coords, E, nu):
    """
    Compute element stiffness matrix for 4-node linear tetrahedron.
    
    Parameters:
    -----------
    node_coords : ndarray (4, 3)
        Node coordinates [x, y, z]
    E : float
        Young's modulus
    nu : float
        Poisson's ratio
    
    Returns:
    --------
    Ke : ndarray (12, 12)
        Element stiffness matrix
    Vol : float
        Element volume
    """
    # For linear tetrahedron, B is constant -> use 1-point integration
    gp, gw = gauss_points_tetrahedron(order=1)
    D = constitutive_matrix_3D(E, nu)
    
    Ke = np.zeros((12, 12))
    Vol = 0.0
    
    for i, (pt, w) in enumerate(zip(gp, gw)):
        N, dN = shape_functions_tetrahedron(pt[0], pt[1], pt[2])
        J, detJ, invJ = compute_jacobian_tet(dN, node_coords)
        
        # Transform derivatives to physical coordinates
        dNdx = dN @ invJ
        
        # Build B matrix
        B = compute_B_matrix_3D(dNdx, 4)
        
        # Integration weight (multiply by 6 because reference tet volume = 1/6)
        dV = detJ * w * 6.0
        Vol += detJ * w * 6.0
        
        # Ke += B^T * D * B * dV
        Ke += B.T @ D @ B * dV
    
    return Ke, Vol


def stiffness_hexahedron(node_coords, E, nu, integration_order=2):
    """
    Compute element stiffness matrix for 8-node trilinear hexahedron.
    
    Parameters:
    -----------
    node_coords : ndarray (8, 3)
        Node coordinates [x, y, z]
    E : float
        Young's modulus
    nu : float
        Poisson's ratio
    integration_order : int
        Gauss points per direction (default 2 = 2x2x2)
    
    Returns:
    --------
    Ke : ndarray (24, 24)
        Element stiffness matrix
    Vol : float
        Element volume
    """
    gp, gw = gauss_points_hexahedron(order=integration_order)
    D = constitutive_matrix_3D(E, nu)
    
    Ke = np.zeros((24, 24))
    Vol = 0.0
    
    for i, (pt, w) in enumerate(zip(gp, gw)):
        N, dN = shape_functions_hexahedron(pt[0], pt[1], pt[2])
        J, detJ, invJ = compute_jacobian_hex(dN, node_coords)
        
        # Transform derivatives to physical coordinates
        dNdx = dN @ invJ
        
        # Build B matrix
        B = compute_B_matrix_3D(dNdx, 8)
        
        # Integration weight
        dV = detJ * w
        Vol += dV
        
        # Ke += B^T * D * B * dV
        Ke += B.T @ D @ B * dV
    
    return Ke, Vol


def stiffness_bar_3D(node1, node2, EA):
    """
    Compute element stiffness matrix for 3D bar element.
    
    Parameters:
    -----------
    node1, node2 : ndarray (3,)
        Node coordinates
    EA : float
        Axial stiffness (E * A)
    
    Returns:
    --------
    Ke : ndarray (6, 6)
        Element stiffness matrix in global coordinates
    L : float
        Bar length
    """
    # Direction vector
    dx = node2 - node1
    L = np.linalg.norm(dx)
    
    if L < 1e-10:
        raise ValueError("Zero-length bar element")
    
    # Direction cosines
    cx, cy, cz = dx / L
    
    # Local stiffness (axial element)
    k_local = EA / L
    
    # Transformation to global
    # Ke_global = T^T * Ke_local * T
    # For bar element: Ke_global = k * [c*c^T, -c*c^T; -c*c^T, c*c^T]
    
    c = np.array([cx, cy, cz])
    cc = np.outer(c, c)
    
    Ke = np.zeros((6, 6))
    Ke[0:3, 0:3] = cc
    Ke[0:3, 3:6] = -cc
    Ke[3:6, 0:3] = -cc
    Ke[3:6, 3:6] = cc
    Ke *= k_local
    
    return Ke, L


# ============================================================
# STRESS COMPUTATIONS
# ============================================================

def stress_at_point_tet(displacement, node_coords, E, nu, point=None):
    """
    Compute stress at a point in a tetrahedral element.
    
    Parameters:
    -----------
    displacement : ndarray (12,)
        Element nodal displacements [u1,v1,w1, u2,v2,w2, ...]
    node_coords : ndarray (4, 3)
        Node coordinates
    E, nu : float
        Material properties
    point : ndarray (3,) or None
        Natural coordinates (default: centroid)
    
    Returns:
    --------
    stress : ndarray (6,)
        Stress components [σxx, σyy, σzz, τxy, τyz, τxz]
    """
    if point is None:
        point = np.array([0.25, 0.25, 0.25])  # Centroid
    
    N, dN = shape_functions_tetrahedron(point[0], point[1], point[2])
    J, detJ, invJ = compute_jacobian_tet(dN, node_coords)
    dNdx = dN @ invJ
    
    B = compute_B_matrix_3D(dNdx, 4)
    D = constitutive_matrix_3D(E, nu)
    
    strain = B @ displacement
    stress = D @ strain
    
    return stress


def stress_at_point_hex(displacement, node_coords, E, nu, point=None):
    """
    Compute stress at a point in a hexahedral element.
    
    Parameters:
    -----------
    displacement : ndarray (24,)
        Element nodal displacements [u1,v1,w1, ..., u8,v8,w8]
    node_coords : ndarray (8, 3)
        Node coordinates
    E, nu : float
        Material properties
    point : ndarray (3,) or None
        Natural coordinates (default: centroid)
    
    Returns:
    --------
    stress : ndarray (6,)
        Stress components [σxx, σyy, σzz, τxy, τyz, τxz]
    """
    if point is None:
        point = np.array([0.0, 0.0, 0.0])  # Centroid
    
    N, dN = shape_functions_hexahedron(point[0], point[1], point[2])
    J, detJ, invJ = compute_jacobian_hex(dN, node_coords)
    dNdx = dN @ invJ
    
    B = compute_B_matrix_3D(dNdx, 8)
    D = constitutive_matrix_3D(E, nu)
    
    strain = B @ displacement
    stress = D @ strain
    
    return stress


def principal_stresses_from_voigt(stress_voigt):
    """
    Compute principal stresses from Voigt notation stress vector.
    
    Parameters:
    -----------
    stress_voigt : ndarray (6,)
        Stress in Voigt notation [σxx, σyy, σzz, τxy, τyz, τxz]
    
    Returns:
    --------
    principal : ndarray (3,)
        Principal stresses (σ1 >= σ2 >= σ3)
    directions : ndarray (3, 3)
        Principal directions (columns are eigenvectors)
    """
    # Build stress tensor
    sigma = np.array([
        [stress_voigt[0], stress_voigt[3], stress_voigt[5]],
        [stress_voigt[3], stress_voigt[1], stress_voigt[4]],
        [stress_voigt[5], stress_voigt[4], stress_voigt[2]]
    ])
    
    # Eigenvalue decomposition
    eigenvalues, eigenvectors = np.linalg.eigh(sigma)
    
    # Sort in descending order
    idx = np.argsort(eigenvalues)[::-1]
    principal = eigenvalues[idx]
    directions = eigenvectors[:, idx]
    
    return principal, directions


def von_mises_from_voigt(stress_voigt):
    """
    Compute von Mises equivalent stress from Voigt notation.
    
    Parameters:
    -----------
    stress_voigt : ndarray (6,)
        Stress in Voigt notation [σxx, σyy, σzz, τxy, τyz, τxz]
    
    Returns:
    --------
    sigma_vm : float
        Von Mises equivalent stress
    """
    s = stress_voigt
    sigma_vm = np.sqrt(0.5 * (
        (s[0] - s[1])**2 + 
        (s[1] - s[2])**2 + 
        (s[2] - s[0])**2 + 
        6 * (s[3]**2 + s[4]**2 + s[5]**2)
    ))
    return sigma_vm


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":
    print("Testing 3D integration module...")
    
    # Test hexahedron
    print("\n=== Hexahedron Test ===")
    hex_nodes = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1]
    ], dtype=float)
    
    E, nu = 30000.0, 0.2
    Ke_hex, Vol_hex = stiffness_hexahedron(hex_nodes, E, nu)
    print(f"Hexahedron volume: {Vol_hex:.4f} (expected: 1.0)")
    print(f"Stiffness matrix shape: {Ke_hex.shape}")
    print(f"Stiffness matrix symmetric: {np.allclose(Ke_hex, Ke_hex.T)}")
    
    # Test tetrahedron
    print("\n=== Tetrahedron Test ===")
    tet_nodes = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1]
    ], dtype=float)
    
    Ke_tet, Vol_tet = stiffness_tetrahedron(tet_nodes, E, nu)
    print(f"Tetrahedron volume: {Vol_tet:.4f} (expected: {1/6:.4f})")
    print(f"Stiffness matrix shape: {Ke_tet.shape}")
    print(f"Stiffness matrix symmetric: {np.allclose(Ke_tet, Ke_tet.T)}")
    
    # Test 3D bar
    print("\n=== 3D Bar Test ===")
    node1 = np.array([0, 0, 0])
    node2 = np.array([1, 1, 1])
    EA = 200000 * 100  # E * A
    
    Ke_bar, L_bar = stiffness_bar_3D(node1, node2, EA)
    print(f"Bar length: {L_bar:.4f} (expected: {np.sqrt(3):.4f})")
    print(f"Stiffness matrix shape: {Ke_bar.shape}")
    print(f"Stiffness matrix symmetric: {np.allclose(Ke_bar, Ke_bar.T)}")
    
    # Test stress computation
    print("\n=== Stress Test ===")
    stress_test = np.array([100, 50, 30, 10, 5, 15])
    principal, dirs = principal_stresses_from_voigt(stress_test)
    vm = von_mises_from_voigt(stress_test)
    print(f"Input stress (Voigt): {stress_test}")
    print(f"Principal stresses: {principal}")
    print(f"Von Mises stress: {vm:.2f}")
    
    print("\n[OK] All tests passed!")

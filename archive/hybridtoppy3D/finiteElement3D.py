"""
3D Finite Element Analysis Framework for Hybrid Topology Optimization
=====================================================================

This module implements a 3D finite element analysis framework combining:
- 3D tetrahedral/hexahedral elements for concrete structures
- 3D bar elements for steel reinforcement
- Nonlinear material behavior with stress-dependent properties

Mathematical Foundations:
- 3D Element stiffness: Ke = ∫ B^T D B dV (strain energy formulation)
- 3D Bar stiffness: Ke = (EA/L) T^T K_local T (truss element transformation)
- Global equilibrium: K U = F (linear system)
- Stress recovery: σ = D B U (constitutive relation)

Coordinate System:
- X: Longitudinal direction
- Y: Transverse direction
- Z: Vertical direction

DOF numbering per node: [ux, uy, uz] → indices [3*node, 3*node+1, 3*node+2]
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay
import warnings


class Generic3D:
    """
    Generic container class for 3D shape function data storage
    
    Attributes:
        W: Quadrature weights for numerical integration
        N: Shape function values at quadrature points
        dNdxi: Shape function derivatives w.r.t. natural coordinates (ξ, η, ζ)
    """
    def __init__(self, **kwds):
        self.__dict__.update(kwds)
        self.W = None      # Quadrature weights
        self.N = None      # Shape function matrix N[node, quad_point]
        self.dNdxi = None  # Shape function derivatives ∂N/∂ξ, ∂N/∂η, ∂N/∂ζ


class TetrahedralElement:
    """
    3D Tetrahedral Finite Element for Concrete Structures
    
    This class implements 4-node tetrahedral elements using linear shape 
    functions. The element supports:
    - Linear elastic material behavior
    - Nonlinear material behavior with stress-dependent properties
    - Principal stress-based material orientation
    
    Mathematical formulation:
    - Displacement field: u = N * U_e (shape functions x nodal displacements)
    - Strain field: ε = B * U_e (strain-displacement matrix)
    - Stress field: σ = D * ε (constitutive matrix x strain)
    - Element stiffness: K_e = ∫ B^T D B dV (virtual work principle)
    
    Strain vector (6 components): [εx, εy, εz, γxy, γyz, γzx]
    Stress vector (6 components): [σx, σy, σz, τxy, τyz, τzx]
    """
    
    def __init__(self, eNode):
        """
        Initialize tetrahedral element
        
        Args:
            eNode: Array of 4 node indices defining the element connectivity
        """
        if isinstance(eNode, list):
            eNode = np.array(eNode)
        
        self.eNode = eNode                    # Element node connectivity [n1, n2, n3, n4]
        self.size = 4                         # Number of nodes (tetrahedron)
        self.NDof = 12                        # DOFs = 3 × 4 nodes = 12
        
        # Global DOF mapping: [u1x, u1y, u1z, u2x, u2y, u2z, u3x, u3y, u3z, u4x, u4y, u4z]
        self.eDof = np.zeros((self.NDof, 1), dtype=int)
        for i, node in enumerate(eNode):
            self.eDof[3*i] = 3 * node        # ux
            self.eDof[3*i + 1] = 3 * node + 1  # uy
            self.eDof[3*i + 2] = 3 * node + 2  # uz
        
        # Initialize element variables
        self.Ue = np.zeros(self.NDof)        # Element displacement vector
        self.sigma = np.zeros(6)             # Stress vector [σx, σy, σz, τxy, τyz, τzx]
        self.sigmap = np.zeros(3)            # Principal stresses [σ1, σ2, σ3]
        self.volume = 0.0                    # Element volume
        self.Ke = np.zeros((self.NDof, self.NDof))  # Element stiffness matrix
        self.B = None                        # Strain-displacement matrix (stored)
    
    def compute_volume(self, Node):
        """
        Compute tetrahedral element volume
        
        Volume = (1/6) |det([x2-x1, x3-x1, x4-x1; y2-y1, y3-y1, y4-y1; z2-z1, z3-z1, z4-z1])|
        
        Args:
            Node: Global node coordinates array
            
        Returns:
            volume: Element volume
        """
        coords = Node[self.eNode]  # (4, 3)
        
        # Vectors from node 1 to other nodes
        v1 = coords[1] - coords[0]  # x2-x1, y2-y1, z2-z1
        v2 = coords[2] - coords[0]  # x3-x1, y3-y1, z3-z1
        v3 = coords[3] - coords[0]  # x4-x1, y4-y1, z4-z1
        
        # Volume = (1/6) * |v1 · (v2 × v3)|
        self.volume = abs(np.dot(v1, np.cross(v2, v3))) / 6.0
        return self.volume
    
    def compute_B_matrix(self, Node):
        """
        Compute strain-displacement matrix B for tetrahedral element
        
        For linear tetrahedron, B is constant over the element.
        
        B = (1/6V) * [b1 0  0  b2 0  0  b3 0  0  b4 0  0 ]
                     [0  c1 0  0  c2 0  0  c3 0  0  c4 0 ]
                     [0  0  d1 0  0  d2 0  0  d3 0  0  d4]
                     [c1 b1 0  c2 b2 0  c3 b3 0  c4 b4 0 ]
                     [0  d1 c1 0  d2 c2 0  d3 c3 0  d4 c4]
                     [d1 0  b1 d2 0  b2 d3 0  b3 d4 0  b4]
        
        Args:
            Node: Global node coordinates array
            
        Returns:
            B: 6×12 strain-displacement matrix
        """
        coords = Node[self.eNode]  # (4, 3)
        x = coords[:, 0]
        y = coords[:, 1]
        z = coords[:, 2]
        
        # Compute volume first
        V = self.compute_volume(Node)
        
        if V < 1e-15:
            warnings.warn(f"Degenerate tetrahedron with volume {V}")
            self.B = np.zeros((6, 12))
            return self.B
        
        # Shape function derivatives (constant for linear tetrahedron)
        # These come from the gradient of barycentric coordinates
        
        # Compute the coefficients b, c, d for each node
        # Using the formula from Zienkiewicz & Taylor
        
        # Node indices permutation for computing coefficients
        b = np.zeros(4)
        c = np.zeros(4)
        d = np.zeros(4)
        
        # Coefficients for linear tetrahedral shape functions
        # bi = det([1, yj, zj; 1, yk, zk; 1, yl, zl]) with appropriate signs
        indices = [(1,2,3), (2,3,0), (3,0,1), (0,1,2)]  # Cyclic permutations
        signs = [1, -1, 1, -1]
        
        for i in range(4):
            j, k, l = indices[i]
            sign = signs[i]
            
            # b_i = determinant for ∂N/∂x
            b[i] = sign * ((y[k] - y[l]) * (z[j] - z[l]) - (y[j] - y[l]) * (z[k] - z[l]))
            
            # c_i = determinant for ∂N/∂y
            c[i] = sign * ((x[j] - x[l]) * (z[k] - z[l]) - (x[k] - x[l]) * (z[j] - z[l]))
            
            # d_i = determinant for ∂N/∂z
            d[i] = sign * ((x[k] - x[l]) * (y[j] - y[l]) - (x[j] - x[l]) * (y[k] - y[l]))
        
        # Normalize by 6V
        factor = 1.0 / (6.0 * V)
        b *= factor
        c *= factor
        d *= factor
        
        # Assemble B matrix (6×12)
        B = np.zeros((6, 12))
        
        for i in range(4):
            col = 3 * i
            # ε_x = ∂u/∂x
            B[0, col] = b[i]
            # ε_y = ∂v/∂y
            B[1, col + 1] = c[i]
            # ε_z = ∂w/∂z
            B[2, col + 2] = d[i]
            # γ_xy = ∂u/∂y + ∂v/∂x
            B[3, col] = c[i]
            B[3, col + 1] = b[i]
            # γ_yz = ∂v/∂z + ∂w/∂y
            B[4, col + 1] = d[i]
            B[4, col + 2] = c[i]
            # γ_zx = ∂w/∂x + ∂u/∂z
            B[5, col] = d[i]
            B[5, col + 2] = b[i]
        
        self.B = B
        return B
    
    def LocalK(self, Node, Nu0, E):
        """
        Compute element stiffness matrix
        
        K_e = V * B^T * D * B
        
        For linear tetrahedron with constant strain, this is exact.
        
        Args:
            Node: Global node coordinates array
            Nu0: Poisson's ratio
            E: Young's modulus (can be stress-dependent)
            
        Returns:
            Ke: 12×12 element stiffness matrix
        """
        # Compute B matrix
        B = self.compute_B_matrix(Node)
        V = self.volume
        
        if V < 1e-15:
            self.Ke = np.zeros((12, 12))
            return self.Ke
        
        # Compute constitutive matrix D (3D isotropic)
        D = self.constitutive_matrix_3D(E, Nu0)
        
        # Stiffness: K = V * B^T * D * B
        self.Ke = V * (B.T @ D @ B)
        
        return self.Ke
    
    @staticmethod
    def constitutive_matrix_3D(E, nu):
        """
        Compute 3D isotropic constitutive matrix
        
        D = (E / ((1+ν)(1-2ν))) * [1-ν  ν    ν    0        0        0      ]
                                   [ν    1-ν  ν    0        0        0      ]
                                   [ν    ν    1-ν  0        0        0      ]
                                   [0    0    0    (1-2ν)/2 0        0      ]
                                   [0    0    0    0        (1-2ν)/2 0      ]
                                   [0    0    0    0        0        (1-2ν)/2]
        
        Args:
            E: Young's modulus
            nu: Poisson's ratio
            
        Returns:
            D: 6×6 constitutive matrix
        """
        factor = E / ((1 + nu) * (1 - 2 * nu))
        
        D = np.zeros((6, 6))
        
        # Normal stress terms
        D[0, 0] = D[1, 1] = D[2, 2] = 1 - nu
        D[0, 1] = D[0, 2] = D[1, 0] = D[1, 2] = D[2, 0] = D[2, 1] = nu
        
        # Shear stress terms
        D[3, 3] = D[4, 4] = D[5, 5] = (1 - 2 * nu) / 2
        
        D *= factor
        
        return D
    
    def compute_stress(self, Node, E, Nu0):
        """
        Compute element stress from displacement
        
        σ = D * B * U_e
        
        Args:
            Node: Global node coordinates
            E: Young's modulus
            Nu0: Poisson's ratio
        """
        if self.B is None:
            self.compute_B_matrix(Node)
        
        D = self.constitutive_matrix_3D(E, Nu0)
        strain = self.B @ self.Ue
        self.sigma = D @ strain
        
        # Compute principal stresses
        self.compute_principal_stresses()
        
        return self.sigma
    
    def compute_principal_stresses(self):
        """
        Compute principal stresses from stress tensor
        
        Constructs 3×3 stress tensor and finds eigenvalues
        """
        # Construct stress tensor
        sigma_tensor = np.array([
            [self.sigma[0], self.sigma[3], self.sigma[5]],  # [σx,  τxy, τzx]
            [self.sigma[3], self.sigma[1], self.sigma[4]],  # [τxy, σy,  τyz]
            [self.sigma[5], self.sigma[4], self.sigma[2]]   # [τzx, τyz, σz ]
        ])
        
        # Eigenvalues are principal stresses
        eigvals = np.linalg.eigvalsh(sigma_tensor)
        self.sigmap = np.sort(eigvals)[::-1]  # σ1 ≥ σ2 ≥ σ3
        
        return self.sigmap


class HexahedralElement:
    """
    3D Hexahedral (8-node brick) Finite Element
    
    Uses trilinear shape functions with 2×2×2 Gauss quadrature.
    
    Node numbering (local):
        4-------7
       /|      /|
      / |     / |
     5-------6  |
     |  0----|--3
     | /     | /
     |/      |/
     1-------2
    
    Natural coordinates: ξ, η, ζ ∈ [-1, 1]
    """
    
    def __init__(self, eNode):
        """
        Initialize hexahedral element
        
        Args:
            eNode: Array of 8 node indices defining the element connectivity
        """
        if isinstance(eNode, list):
            eNode = np.array(eNode)
        
        self.eNode = eNode
        self.size = 8
        self.NDof = 24  # 3 DOF × 8 nodes
        
        # Global DOF mapping
        self.eDof = np.zeros((self.NDof, 1), dtype=int)
        for i, node in enumerate(eNode):
            self.eDof[3*i] = 3 * node
            self.eDof[3*i + 1] = 3 * node + 1
            self.eDof[3*i + 2] = 3 * node + 2
        
        self.Ue = np.zeros(self.NDof)
        self.sigma = np.zeros(6)
        self.sigmap = np.zeros(3)
        self.volume = 0.0
        self.Ke = np.zeros((self.NDof, self.NDof))
    
    @staticmethod
    def shape_functions(xi, eta, zeta):
        """
        Trilinear shape functions for 8-node hexahedron
        
        N_i = (1/8)(1 + ξ_i*ξ)(1 + η_i*η)(1 + ζ_i*ζ)
        
        Args:
            xi, eta, zeta: Natural coordinates
            
        Returns:
            N: Shape function values (8,)
            dNdxi: Shape function derivatives (8, 3)
        """
        # Local node coordinates in natural system
        xi_i = np.array([-1, 1, 1, -1, -1, 1, 1, -1])
        eta_i = np.array([-1, -1, 1, 1, -1, -1, 1, 1])
        zeta_i = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
        
        N = np.zeros(8)
        dNdxi = np.zeros((8, 3))
        
        for i in range(8):
            # Shape function
            N[i] = 0.125 * (1 + xi_i[i]*xi) * (1 + eta_i[i]*eta) * (1 + zeta_i[i]*zeta)
            
            # Derivatives
            dNdxi[i, 0] = 0.125 * xi_i[i] * (1 + eta_i[i]*eta) * (1 + zeta_i[i]*zeta)
            dNdxi[i, 1] = 0.125 * (1 + xi_i[i]*xi) * eta_i[i] * (1 + zeta_i[i]*zeta)
            dNdxi[i, 2] = 0.125 * (1 + xi_i[i]*xi) * (1 + eta_i[i]*eta) * zeta_i[i]
        
        return N, dNdxi
    
    @staticmethod
    def gauss_points_3D():
        """
        2×2×2 Gauss quadrature points and weights
        
        Returns:
            points: Gauss point coordinates (8, 3)
            weights: Gauss weights (8,)
        """
        g = 1.0 / np.sqrt(3.0)
        
        points = np.array([
            [-g, -g, -g],
            [ g, -g, -g],
            [ g,  g, -g],
            [-g,  g, -g],
            [-g, -g,  g],
            [ g, -g,  g],
            [ g,  g,  g],
            [-g,  g,  g]
        ])
        
        weights = np.ones(8)  # All weights = 1 for 2×2×2 Gauss
        
        return points, weights
    
    def LocalK(self, Node, Nu0, E):
        """
        Compute element stiffness matrix using numerical integration
        
        K_e = Σ B^T(ξ_i) D B(ξ_i) w_i |J(ξ_i)|
        
        Args:
            Node: Global node coordinates
            Nu0: Poisson's ratio
            E: Young's modulus
        """
        coords = Node[self.eNode]  # (8, 3)
        D = TetrahedralElement.constitutive_matrix_3D(E, Nu0)
        
        self.Ke = np.zeros((24, 24))
        self.volume = 0.0
        
        gp, gw = self.gauss_points_3D()
        
        for i in range(8):
            xi, eta, zeta = gp[i]
            w = gw[i]
            
            N, dNdxi = self.shape_functions(xi, eta, zeta)
            
            # Jacobian matrix
            J = dNdxi.T @ coords  # (3, 3)
            detJ = np.linalg.det(J)
            
            if detJ < 1e-15:
                continue
            
            self.volume += detJ * w
            
            # Inverse Jacobian
            invJ = np.linalg.inv(J)
            
            # Shape function derivatives in global coordinates
            dNdx = dNdxi @ invJ  # (8, 3)
            
            # B matrix (6×24)
            B = np.zeros((6, 24))
            for j in range(8):
                col = 3 * j
                B[0, col] = dNdx[j, 0]      # εx
                B[1, col + 1] = dNdx[j, 1]  # εy
                B[2, col + 2] = dNdx[j, 2]  # εz
                B[3, col] = dNdx[j, 1]      # γxy
                B[3, col + 1] = dNdx[j, 0]
                B[4, col + 1] = dNdx[j, 2]  # γyz
                B[4, col + 2] = dNdx[j, 1]
                B[5, col] = dNdx[j, 2]      # γzx
                B[5, col + 2] = dNdx[j, 0]
            
            # Add contribution
            self.Ke += w * detJ * (B.T @ D @ B)
        
        return self.Ke

    def compute_volume(self, Node):
        """
        Compute hexahedral element volume using Gauss quadrature
        
        Volume = Σ w_i |J(ξ_i)|
        
        Args:
            Node: Global node coordinates array
            
        Returns:
            volume: Element volume
        """
        coords = Node[self.eNode]  # (8, 3)
        
        self.volume = 0.0
        gp, gw = self.gauss_points_3D()
        
        for i in range(8):
            xi, eta, zeta = gp[i]
            w = gw[i]
            
            N, dNdxi = self.shape_functions(xi, eta, zeta)
            
            # Jacobian matrix
            J = dNdxi.T @ coords  # (3, 3)
            detJ = np.linalg.det(J)
            
            if detJ > 1e-15:
                self.volume += detJ * w
        
        return self.volume

    def compute_stress(self, Node, E, Nu0):
        """
        Compute element stress at centroid from displacement
        
        σ = D * B * U_e
        
        For hexahedral elements, stress is evaluated at centroid (ξ=η=ζ=0)
        
        Args:
            Node: Global node coordinates
            E: Young's modulus
            Nu0: Poisson's ratio
        """
        coords = Node[self.eNode]  # (8, 3)
        
        # Evaluate at centroid
        xi, eta, zeta = 0.0, 0.0, 0.0
        N, dNdxi = self.shape_functions(xi, eta, zeta)
        
        # Jacobian matrix
        J = dNdxi.T @ coords  # (3, 3)
        detJ = np.linalg.det(J)
        
        if detJ < 1e-15:
            self.sigma = np.zeros(6)
            self.sigmap = np.zeros(3)
            return self.sigma
        
        # Inverse Jacobian
        invJ = np.linalg.inv(J)
        
        # Shape function derivatives in global coordinates
        dNdx = dNdxi @ invJ  # (8, 3)
        
        # B matrix (6×24)
        B = np.zeros((6, 24))
        for j in range(8):
            col = 3 * j
            B[0, col] = dNdx[j, 0]      # εx
            B[1, col + 1] = dNdx[j, 1]  # εy
            B[2, col + 2] = dNdx[j, 2]  # εz
            B[3, col] = dNdx[j, 1]      # γxy
            B[3, col + 1] = dNdx[j, 0]
            B[4, col + 1] = dNdx[j, 2]  # γyz
            B[4, col + 2] = dNdx[j, 1]
            B[5, col] = dNdx[j, 2]      # γzx
            B[5, col + 2] = dNdx[j, 0]
        
        # Constitutive matrix
        D = TetrahedralElement.constitutive_matrix_3D(E, Nu0)
        
        # Strain and stress
        strain = B @ self.Ue
        self.sigma = D @ strain
        
        # Compute principal stresses
        self.compute_principal_stresses()
        
        return self.sigma

    def compute_principal_stresses(self):
        """
        Compute principal stresses from stress tensor
        
        Constructs 3×3 stress tensor and finds eigenvalues
        """
        # Construct stress tensor
        sigma_tensor = np.array([
            [self.sigma[0], self.sigma[3], self.sigma[5]],  # [σx,  τxy, τzx]
            [self.sigma[3], self.sigma[1], self.sigma[4]],  # [τxy, σy,  τyz]
            [self.sigma[5], self.sigma[4], self.sigma[2]]   # [τzx, τyz, σz ]
        ])
        
        # Eigenvalues are principal stresses
        eigvals = np.linalg.eigvalsh(sigma_tensor)
        self.sigmap = np.sort(eigvals)[::-1]  # σ1 ≥ σ2 ≥ σ3
        
        return self.sigmap


class BarElement3D:
    """
    3D Bar/Truss Element for Steel Reinforcement
    
    Implements a 2-node bar element in 3D space with axial stiffness only.
    Can be configured for tension-only behavior (steel reinforcement).
    
    Mathematical formulation:
    - Local stiffness: k_local = (EA/L) [[1, -1], [-1, 1]]
    - Transformation: T maps local to global coordinates
    - Global stiffness: K = T^T * k_local * T
    
    DOFs per node: 3 (ux, uy, uz)
    Total DOFs: 6
    """
    
    def __init__(self, bNodes, EA):
        """
        Initialize 3D bar element
        
        Args:
            bNodes: Array with two node indices [node1, node2]
            EA: Axial stiffness (E × A)
        """
        self.bNode = bNodes
        self.EA = EA
        self.BarType = 0  # 0=inactive, 1=active (for tension-only)
        
        # Global DOF mapping: [u1x, u1y, u1z, u2x, u2y, u2z]
        self.eDof = np.zeros((6, 1), dtype=int)
        self.eDof[0] = 3 * bNodes[0]
        self.eDof[1] = 3 * bNodes[0] + 1
        self.eDof[2] = 3 * bNodes[0] + 2
        self.eDof[3] = 3 * bNodes[1]
        self.eDof[4] = 3 * bNodes[1] + 1
        self.eDof[5] = 3 * bNodes[1] + 2
        
        self.Ue = np.zeros(6)
        self.Ke = np.zeros((6, 6))
        self.l = 0.0  # Bar length
        self.T = np.zeros((1, 6))  # Transformation matrix
        self.direction = np.zeros(3)  # Unit direction vector
        self.axial_strain = 0.0
        self.axial_stress = 0.0
    
    def LocalKBars(self, Node):
        """
        Compute 3D bar element stiffness matrix
        
        1. Calculate bar geometry:
           L = √[(x₂-x₁)² + (y₂-y₁)² + (z₂-z₁)²]
           Direction cosines: cx, cy, cz
        
        2. Transformation matrix T (1×6):
           T = [cx, cy, cz, -cx, -cy, -cz] (maps global to local axial)
           
        3. Global stiffness (6×6):
           K = (EA/L) * T^T * T
        
        Args:
            Node: Global node coordinates array (N×3)
        """
        # Extract node coordinates
        n1, n2 = self.bNode
        p1 = Node[n1]  # [x1, y1, z1]
        p2 = Node[n2]  # [x2, y2, z2]
        
        # Vector from node 1 to node 2
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dz = p2[2] - p1[2]
        
        # Bar length
        length = np.sqrt(dx**2 + dy**2 + dz**2)
        
        if length < 1e-10:
            self.Ke = np.zeros((6, 6))
            self.T = np.zeros((1, 6))
            self.l = 0.0
            self.direction = np.zeros(3)
            return self.Ke
        
        self.l = length
        
        # Direction cosines
        cx = dx / length
        cy = dy / length
        cz = dz / length
        
        self.direction = np.array([cx, cy, cz])
        
        # Transformation matrix (1×6) - maps global DOFs to local axial displacement
        # Local elongation δ = (u2 - u1) · direction = T @ U_global
        self.T = np.array([[cx, cy, cz, -cx, -cy, -cz]])
        
        # Global stiffness matrix: K = (EA/L) * T^T * T
        # This gives a 6×6 matrix
        k_factor = self.EA / length
        self.Ke = k_factor * (self.T.T @ self.T)
        
        return self.Ke
    
    def calc_deformation(self):
        """
        Calculate bar deformation and determine activation state
        
        Axial strain: ε = δ/L = (T @ U_e) / L
        """
        if self.l < 1e-10:
            self.axial_strain = 0.0
            self.BarType = 0
            return
        
        # Axial elongation
        delta = self.T @ self.Ue  # scalar
        self.axial_strain = delta[0] / self.l
        
        # Tension-only behavior
        if self.axial_strain > 0:
            self.BarType = 1  # Active (tension)
        else:
            self.BarType = 0  # Inactive (compression)
        
        return self.axial_strain


class FiniteElementStructure3D:
    """
    3D Finite Element Structure Manager
    
    Manages the complete 3D FE analysis including:
    - Assembly of global stiffness matrix
    - Application of boundary conditions
    - Nonlinear solution with fixed-point iteration
    - Stress recovery
    
    Combines:
    - 3D solid elements (tetrahedra/hexahedra) for concrete
    - 3D bar elements for steel reinforcement
    """
    
    def __init__(self, Mesher, Nu0=0.2, Ec=1.0, Et=0.1, Es=1.0, As=1.0, Reg=0):
        """
        Initialize 3D FE structure
        
        Args:
            Mesher: Mesh object with Node, Element, Bars, Supp, Load
            Nu0: Poisson's ratio
            Ec: Concrete elastic modulus
            Et: Tangent modulus for nonlinear behavior
            Es: Steel elastic modulus
            As: Steel cross-sectional area
            Reg: Regularization parameter
        """
        self.Node = Mesher.Node          # Node coordinates (N×3)
        self.Element = Mesher.Element    # Element connectivity
        self.Bars = Mesher.Bars          # Bar connectivity
        self.Supp = Mesher.Supp          # Supports [node, fix_x, fix_y, fix_z]
        self.Load = Mesher.Load          # Loads [node, Fx, Fy, Fz]
        
        # Material properties
        self.Nu0 = Nu0
        self.Ec = Ec
        self.Et = Et
        self.Es = Es
        self.As = As
        
        # Mesh statistics
        self.NNode = len(self.Node)
        self.NElem = len(self.Element)
        self.NBars = len(self.Bars) if self.Bars is not None else 0
        self.NDof = 3 * self.NNode  # 3 DOFs per node in 3D
        
        # Create elements
        self._create_elements()
        
        # Initialize global vectors and matrices
        self.K = None       # Global stiffness matrix
        self.F = None       # Force vector
        self.U = np.zeros(self.NDof)  # Displacement vector
        
        # Identify free and fixed DOFs
        self._setup_boundary_conditions()
        
        # Compute element areas/volumes and bar lengths
        self._compute_geometry()
    
    def _create_elements(self):
        """Create finite element objects"""
        # Create solid elements
        self.SolidElements = []
        for elem_nodes in self.Element:
            if len(elem_nodes) == 4:
                self.SolidElements.append(TetrahedralElement(elem_nodes))
            elif len(elem_nodes) == 8:
                self.SolidElements.append(HexahedralElement(elem_nodes))
            else:
                warnings.warn(f"Unsupported element type with {len(elem_nodes)} nodes")
        
        # Create bar elements
        self.BarElements = []
        if self.Bars is not None and len(self.Bars) > 0:
            EA = self.Es * self.As
            for bar in self.Bars:
                self.BarElements.append(BarElement3D(bar, EA))
    
    def _setup_boundary_conditions(self):
        """Setup boundary conditions and identify free/fixed DOFs"""
        # Initialize all DOFs as free
        self.FixedDofs = []
        
        # Apply support conditions
        for supp in self.Supp:
            node = int(supp[0])
            
            if len(supp) >= 4:  # 3D support: [node, fix_x, fix_y, fix_z]
                if supp[1] != 0:
                    self.FixedDofs.append(3 * node)      # x
                if supp[2] != 0:
                    self.FixedDofs.append(3 * node + 1)  # y
                if supp[3] != 0:
                    self.FixedDofs.append(3 * node + 2)  # z
            elif len(supp) == 3:  # 2D support (compatibility)
                if supp[1] != 0:
                    self.FixedDofs.append(3 * node)
                if supp[2] != 0:
                    self.FixedDofs.append(3 * node + 1)
        
        self.FixedDofs = np.array(self.FixedDofs, dtype=int)
        self.FreeDofs = np.setdiff1d(np.arange(self.NDof), self.FixedDofs)
    
    def _compute_geometry(self):
        """Compute element volumes and bar lengths"""
        # Element volumes
        self.ElemVolume = np.zeros(self.NElem)
        for i, elem in enumerate(self.SolidElements):
            self.ElemVolume[i] = elem.compute_volume(self.Node)
        
        # Bar lengths
        self.LenBars = np.zeros(self.NBars)
        for i, bar in enumerate(self.BarElements):
            bar.LocalKBars(self.Node)
            self.LenBars[i] = bar.l
    
    def _assemble_force_vector(self):
        """Assemble global force vector"""
        self.F = np.zeros(self.NDof)
        
        for load in self.Load:
            node = int(load[0])
            
            if len(load) >= 4:  # 3D load: [node, Fx, Fy, Fz]
                self.F[3 * node] += load[1]
                self.F[3 * node + 1] += load[2]
                self.F[3 * node + 2] += load[3]
            elif len(load) == 3:  # 2D load (compatibility)
                self.F[3 * node] += load[1]
                self.F[3 * node + 1] += load[2]
    
    def _assemble_stiffness_matrix(self, E_solid, E_bars=None):
        """
        Assemble global stiffness matrix
        
        Args:
            E_solid: Young's moduli for solid elements (array or scalar)
            E_bars: Young's moduli for bar elements (array or None)
        """
        # Initialize sparse matrix storage
        row_indices = []
        col_indices = []
        values = []
        
        # Ensure E_solid is array
        if np.isscalar(E_solid):
            E_solid = E_solid * np.ones(self.NElem)
        
        # Add solid element contributions
        for i, elem in enumerate(self.SolidElements):
            Ke = elem.LocalK(self.Node, self.Nu0, E_solid[i] * self.Ec)
            dofs = elem.eDof.flatten()
            
            for ii, row in enumerate(dofs):
                for jj, col in enumerate(dofs):
                    row_indices.append(row)
                    col_indices.append(col)
                    values.append(Ke[ii, jj])
        
        # Add bar element contributions
        if E_bars is None:
            E_bars = np.ones(self.NBars)
        elif np.isscalar(E_bars):
            E_bars = E_bars * np.ones(self.NBars)
        
        for i, bar in enumerate(self.BarElements):
            # Scale EA by density
            original_EA = bar.EA
            bar.EA = E_bars[i] * self.Es * self.As
            
            Ke = bar.LocalKBars(self.Node)
            dofs = bar.eDof.flatten()
            
            for ii, row in enumerate(dofs):
                for jj, col in enumerate(dofs):
                    row_indices.append(row)
                    col_indices.append(col)
                    values.append(Ke[ii, jj])
            
            bar.EA = original_EA
        
        # Create sparse matrix
        self.K = sparse.coo_matrix(
            (values, (row_indices, col_indices)),
            shape=(self.NDof, self.NDof)
        ).tocsr()
    
    def FEAnalysis(self, E):
        """
        Perform linear finite element analysis
        
        Args:
            E: Density array [E_solid, E_bars]
        """
        # Split E into solid and bar components
        E_solid = E[:self.NElem]
        E_bars = E[self.NElem:] if len(E) > self.NElem else None
        
        # Assemble force vector
        self._assemble_force_vector()
        
        # Assemble stiffness matrix
        self._assemble_stiffness_matrix(E_solid, E_bars)
        
        # Extract free DOF system
        K_free = self.K[np.ix_(self.FreeDofs, self.FreeDofs)]
        F_free = self.F[self.FreeDofs]
        
        # Solve linear system
        U_free = spsolve(K_free.tocsc(), F_free)
        
        # Store solution
        self.U = np.zeros(self.NDof)
        self.U[self.FreeDofs] = U_free
        
        # Update element displacements
        for elem in self.SolidElements:
            dofs = elem.eDof.flatten()
            elem.Ue = self.U[dofs]
        
        for bar in self.BarElements:
            dofs = bar.eDof.flatten()
            bar.Ue = self.U[dofs]
            bar.calc_deformation()
    
    def NonLinearFixedPoint(self, E, MaxIterFP=100, RelaxationFactor=0.5, Tol=1e-6):
        """
        Nonlinear analysis using fixed-point iteration
        
        Iteratively solves K(U) * U = F considering material nonlinearity.
        
        Args:
            E: Density array
            MaxIterFP: Maximum iterations
            RelaxationFactor: Under-relaxation for stability
            Tol: Convergence tolerance
        """
        # Initial linear solution
        self.FEAnalysis(E)
        
        U_old = self.U.copy()
        
        for iteration in range(MaxIterFP):
            # Update material properties based on stress state
            # (Implementation depends on specific nonlinear model)
            
            # Re-solve
            self.FEAnalysis(E)
            
            # Relaxation
            self.U = RelaxationFactor * self.U + (1 - RelaxationFactor) * U_old
            
            # Check convergence
            error = np.linalg.norm(self.U - U_old) / max(np.linalg.norm(self.U), 1e-10)
            
            if error < Tol:
                break
            
            U_old = self.U.copy()
    
    def compute_compliance(self):
        """
        Compute compliance C = F^T * U
        
        Returns:
            C: Compliance (strain energy × 2)
        """
        return np.dot(self.F, self.U)
    
    def compute_element_strain_energy(self, E_solid):
        """
        Compute strain energy for each solid element
        
        SE_e = (1/2) * U_e^T * K_e * U_e
        
        Args:
            E_solid: Element densities/moduli
            
        Returns:
            SE: Strain energy per element
        """
        SE = np.zeros(self.NElem)
        
        for i, elem in enumerate(self.SolidElements):
            Ke = elem.LocalK(self.Node, self.Nu0, E_solid[i] * self.Ec)
            SE[i] = 0.5 * elem.Ue @ Ke @ elem.Ue
        
        return SE
    
    def compute_bar_strain_energy(self, E_bars):
        """
        Compute strain energy for each bar element
        
        SE_bar = (1/2) * U_bar^T * K_bar * U_bar
        
        Args:
            E_bars: Bar densities
            
        Returns:
            SE: Strain energy per bar
        """
        SE = np.zeros(self.NBars)
        
        for i, bar in enumerate(self.BarElements):
            original_EA = bar.EA
            bar.EA = E_bars[i] * self.Es * self.As
            
            Ke = bar.LocalKBars(self.Node)
            SE[i] = 0.5 * bar.Ue @ Ke @ bar.Ue
            
            bar.EA = original_EA
        
        return SE
    
    def update_k(self):
        """Update element stiffness matrices (for reanalysis)"""
        # Already handled in FEAnalysis
        pass


# ================== UTILITY FUNCTIONS ==================

def create_regular_3D_mesh(Lx, Ly, Lz, nx, ny, nz):
    """
    Create a regular hexahedral mesh
    
    Args:
        Lx, Ly, Lz: Domain dimensions
        nx, ny, nz: Number of elements in each direction
        
    Returns:
        Node: Node coordinates (N×3)
        Element: Element connectivity
    """
    # Generate nodes
    x = np.linspace(0, Lx, nx + 1)
    y = np.linspace(0, Ly, ny + 1)
    z = np.linspace(0, Lz, nz + 1)
    
    nodes = []
    for k in range(nz + 1):
        for j in range(ny + 1):
            for i in range(nx + 1):
                nodes.append([x[i], y[j], z[k]])
    
    Node = np.array(nodes)
    
    # Generate elements (hexahedra)
    elements = []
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
                
                elements.append([n0, n1, n2, n3, n4, n5, n6, n7])
    
    Element = elements
    
    return Node, Element


def tetrahedralize_hexahedra(hex_elements):
    """
    Convert hexahedral elements to tetrahedral elements
    
    Each hexahedron is divided into 5 tetrahedra.
    
    Args:
        hex_elements: List of hexahedral element connectivities
        
    Returns:
        tet_elements: List of tetrahedral element connectivities
    """
    tet_elements = []
    
    for hex_elem in hex_elements:
        # Standard decomposition of hex into 5 tetrahedra
        # Node numbering: 0-3 bottom, 4-7 top
        n = hex_elem
        
        # 5 tetrahedra decomposition
        tets = [
            [n[0], n[1], n[3], n[4]],
            [n[1], n[2], n[3], n[6]],
            [n[1], n[4], n[5], n[6]],
            [n[3], n[4], n[6], n[7]],
            [n[1], n[3], n[4], n[6]]
        ]
        
        tet_elements.extend(tets)
    
    return tet_elements

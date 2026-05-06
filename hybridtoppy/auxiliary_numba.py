"""
Auxiliary Numba-Compiled Functions for Hybrid Topology Optimization
===================================================================

This module contains performance-critical functions compiled with Numba for:
- 2D polygonal element stiffness matrix computation
- Stress analysis and principal stress calculations
- Material nonlinearity for concrete cracking behavior
- Bar element deformation and activation states
- Parallel processing of element updates

Mathematical Foundations:
========================

1. Element Stiffness Matrix:
   K_e = ∫ B^T D B dV = Σ_q B^T(ξ_q) D B(ξ_q) w_q |J(ξ_q)|

2. Stress-Strain Relationship:
   σ = D ε = D B U_e

3. Principal Stress Transformation:
   σ_p = T^T σ_xy T, where T is rotation matrix

4. Material Nonlinearity:
   E = E_c (compression), E = E_t (tension/cracking)

5. Bar Strain:
   ε = (u_2 - u_1) / L (axial strain)

Compilation Features:
====================
- @njit: Just-in-time compilation for numerical functions
- nogil=True: Release Python GIL for parallel execution
- Contiguous arrays: Optimized memory access patterns
- ThreadPoolExecutor: Parallel element processing
"""

import numpy as np
from numba import njit
import multiprocessing
from concurrent.futures import ThreadPoolExecutor

@njit(nogil=True)
def matmul_numba(A, B):
    """Manual matrix multiplication to avoid BLAS issues in Numba on Windows"""
    res = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            for k in range(A.shape[1]):
                res[i, j] += A[i, k] * B[k, j]
    return res

@njit(nogil=True)
def det2x2_numba(M):
    return M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]

@njit(nogil=True)
def inv2x2_numba(M):
    """Manual 2x2 matrix inversion"""
    det = det2x2_numba(M)
    invM = np.zeros((2, 2))
    invM[0, 0] = M[1, 1] / det
    invM[0, 1] = -M[0, 1] / det
    invM[1, 0] = -M[1, 0] / det
    invM[1, 1] = M[0, 0] / det
    return invM

# Bilinear Material model
@njit(nogil=True)
def E_concrete(sigmap, Ec, Et, nu=0.2):
    """
    Bilinear material model for concrete with tension softening
    
    This function implements a simplified concrete material model that accounts
    for the different behavior in tension and compression:
    
    Mathematical Model:
    ==================
    E(σ) = { Ec  if σ ≤ 0  (compression - full stiffness)
           { Et  if σ > 0   (tension - reduced stiffness/cracking)
    
    Physical Interpretation:
    =======================
    - Compression (σ ≤ 0): Concrete maintains full elastic modulus Ec
    - Tension (σ > 0): Concrete cracks, stiffness reduces to tangent modulus Et
    - Typical values: Ec = 30 GPa, Et = 0.1×Ec (90% stiffness reduction)
    
    This bilinear model captures:
    - Concrete's weakness in tension (cracking)
    - Concrete's strength in compression
    - Sudden stiffness drop upon crack initiation
    - Simplified nonlinear material behavior
    
    Args:
        sigmap: Principal stress (positive = tension, negative = compression)
        Ec: Concrete elastic modulus (compression)
        Et: Concrete tangent modulus (tension/cracking)
    
    Returns:
        E: Effective elastic modulus based on stress state
    """
    if sigmap < 0: 
        return Ec, nu   # Compression: full stiffness
    else: 
        return Et, Et/Ec * nu  # Tension: reduced stiffness (cracking)
    
#-------------compiled for two-dimensional----------------------------
@njit(nogil = True)
def LocalKbi(eNode,Node, W,SdNdxi, Nu0,Ec,Et, sigmap, theta, he=1.0):
    """
    Compute element stiffness matrix for 2D polygonal element with material nonlinearity
    
    This function implements the core finite element stiffness matrix computation using:
    - Stress-dependent material properties (concrete cracking model)
    - Principal stress-oriented constitutive behavior
    - Numerical integration over arbitrary polygons
    - Out-of-plane thickness for proper 3D volume consideration
    - Optimized matrix operations for performance
    
    Mathematical Formulation:
    ========================
    
    1. Material Properties Based on Principal Stresses:
       E₁ = E_concrete(σₚ₁, Ec, Et) - Material modulus in principal direction 1
       E₂ = E_concrete(σₚ₂, Ec, Et) - Material modulus in principal direction 2
       E₁₂ = √(E₁ x E₂) - Coupling modulus
       ν_eff = (E₁₂/Ec) x ν₀ - Effective Poisson's ratio
    
    2. Principal Material Matrix:
       Dp = 1/(1-ν_eff²) x [[E₁, ν_eff×E₁₂, 0],
                           [ν_eff×E₁₂, E₂, 0],
                           [0, 0, ¼(E₁+E₂-2ν_eff×E₁₂)]]
    
    3. Coordinate Transformation Matrix:
       Qe = [[cos²θ, sin²θ, sinθ×cosθ],
             [sin²θ, cos²θ, -sinθ×cosθ],
             [-2sinθ×cosθ, 2sinθ×cosθ, cos²θ-sin²θ]]
       where θ is the principal stress angle
    
    4. Global Material Matrix:
       D = Qe^T × Dp × Qe (rotated from principal to global coordinates)
    
    5. Element Stiffness Matrix Integration WITH THICKNESS:
       Ke = Σ_q B^T(ξq) × D × B(ξq) × t × wq × |J(ξq)|
       
       where:
       - B: Strain-displacement matrix [∂N/∂x arrangement]
       - t: Thickness (out-of-plane dimension, beam width)
       - wq: Quadrature weights
       - |J|: Jacobian determinant for coordinate transformation
       
       CRITICAL: The thickness t multiplies the integrand to account for
                 the 3D volume in a 2D plane stress formulation:
                 ∫∫∫ dV = ∫∫ t dA (where t is constant through thickness)
    
    Args:
        eNode: Element node connectivity array
        Node: Global node coordinates [x, y]
        W: Quadrature weights for numerical integration
        SdNdxi: Shape function derivatives ∂N/∂ξ at quadrature points
        Nu0: Poisson's ratio
        Ec: Concrete elastic modulus (compression)
        Et: Concrete tangent modulus (tension/cracking)
        sigmap: Principal stresses [σ₁, σ₂, τ_max]
        theta: Principal stress angle (radians)
        he: Out-of-plane thickness (beam width) in mm - NEW PARAMETER
    
    Returns:
        Ke: Element stiffness matrix (2n×2n where n=number of nodes)
        DB: Stress-displacement matrix for stress recovery
        ElemVol: Element volume
    """
    # Calculate material properties based on principal stresses
    E1, v1 = E_concrete(sigmap[0], Ec, Et, Nu0)  # Material modulus in direction 1
    E2, v2 = E_concrete(sigmap[1], Ec, Et, Nu0)  # Material modulus in direction 2
    E12 = (E1 * E2) ** 0.5                       # Geometric mean (coupling modulus)
    # veff = (E12 / Ec) * Nu0                    # Effective Poisson's ratio
    veff = (v1 * v2) ** 0.5                      # Effective Poisson's ratio
    
    # Principal material matrix (stress-strain in principal coordinates)
    Dp = 1 / (1 - veff ** 2) * np.array([[E1, veff*E12, 0], 
                                          [veff*E12, E2, 0], 
                                          [0, 0, 1/4*(E1+E2-2*veff*E12)]])
    
    # Coordinate transformation matrix (principal to global coordinates)
    # Maps stresses: σ_global = Qe^T × σ_principal
    Qe = np.array([[(np.cos(theta)) ** 2, (np.sin(theta)) ** 2, np.sin(theta) * np.cos(theta)],
                   [(np.sin(theta)) ** 2, (np.cos(theta)) ** 2, -np.sin(theta) * np.cos(theta)],
                   [-2 * np.sin(theta) * np.cos(theta), 2 * np.sin(theta) * np.cos(theta), (np.cos(theta)) ** 2 - (np.sin(theta)) ** 2]])
    
    # Global constitutive matrix: D = Qe^T × Dp × Qe
    D = matmul_numba(matmul_numba(Qe.T, Dp), Qe)
    
    # Initialize element matrices
    nn = eNode.size                    # Number of nodes in element
    Ke = np.zeros((2 * nn, 2 * nn))   # Element stiffness matrix
    DB = np.zeros((3, 2 * nn))        # Accumulated stress-displacement matrix
    ElemVol = 0.0                    # Element volume (Total Volume = ∫dV)
    # Numerical integration over element
    for q in range(0, len(W)):
        # Extract shape function derivatives at quadrature point q
        dNdxi = np.ascontiguousarray(SdNdxi[:, :, q])  # ∂N/∂ξ (natural coordinates)
        
        # Jacobian matrix: J = ∂x/∂ξ = Σ xi × ∂Ni/∂ξ
        NodeT = np.ascontiguousarray(Node[eNode, :].T)  # Element node coordinates
        J0 = matmul_numba(NodeT, dNdxi)                 # Jacobian matrix [2×2]
        detJ = det2x2_numba(J0)                         # Jacobian determinant |J|
        invJ = np.ascontiguousarray(inv2x2_numba(J0))   # Inverse Jacobian J^(-1)
        
        # Shape function derivatives in physical coordinates: ∂N/∂x = ∂N/∂ξ × J^(-1)
        dNdx = matmul_numba(dNdxi, invJ)
        
        # Strain-displacement matrix B: ε = B × U_e
        # For 2D plane stress: ε = [εxx, εyy, γxy]^T
        B = np.zeros((3, 2 * nn))
        B[0, 0: 2 * nn:2] = dNdx[:, 0]  # εxx = ∂u/∂x
        B[1, 1: 2 * nn:2] = dNdx[:, 1]  # εyy = ∂v/∂y  
        B[2, 0: 2 * nn: 2] = dNdx[:, 1] # γxy = ∂u/∂y + ∂v/∂x (part 1)
        B[2, 1: 2 * nn: 2] = dNdx[:, 0] # γxy = ∂u/∂y + ∂v/∂x (part 2)
        
        # Weighted stress-displacement matrix: D×B×w×|J|
        # CRITICAL: thickness multiplier here for correct 3D volume integration
        # Extract scalar weight - handle both 1D and 2D weight arrays
        wq = float(W[q])  if W.ndim == 1 else float(W[q, 0])
        dV = he * wq * detJ         # Differential volume element (area × weight)
        temp = matmul_numba(D, B) * dV
        
        ElemVol += dV  # Accumulate element volume by quadrature contributions
        # Ke = ∫ B^T * D * B * dV
        # Accumulate stiffness matrix: Ke += B^T × D × B × w × |J| × t
        Ke = Ke + matmul_numba(B.transpose(), temp)
        
        # DB = ∫ D * B * dV
        # Accumulate for stress recovery: DB += D × B × w × |J| × t
        DB += temp   
        
    return Ke, DB, ElemVol

@njit(nogil = True)
def calcsigma(DB, Ue, ElemArea, ElemVol):
    """
    Calculate element average stresses from nodal displacements
    
    Mathematical Formulation:
    =========================
    σ = (D × B × U_e) / (A × t)
    
    where:
    - D: Constitutive matrix (stress-strain relationship)
    - B: Strain-displacement matrix
    - U_e: Element nodal displacements
    - A: Element area IN-PLANE (2D projection)
    - t: Thickness (out-of-plane dimension)
    - A × t: True 3D cross-sectional area
    
    Physical Interpretation:
    =======================
    Stress is force per unit area. Since DB was computed with thickness multiplier:
    DB = Σ (D × B × w × |J| × t)
    
    We must divide by the TRUE 3D area to get correct stress:
    σ = (DB @ U_e) / (A_2D × t)
    
    This ensures σ has units of [Force/Area] = MPa, independent of thickness.
    
    Args:
        DB: Accumulated stress-displacement matrix (D×B×w×|J|×t)
        Ue: Element displacement vector [u1x, u1y, u2x, u2y, ...]
        ElemArea: Element area IN-PLANE (2D projection in XY)
        ElemVol: Total element volume (∫dV)
    
    Returns:
        sigma: Stress vector [σxx, σyy, τxy] in MPa (area-averaged, correct units)
    """
    return matmul_numba(DB, Ue) / (ElemVol)

@njit(nogil = True)
def calctheta(sigma):
    """
    Calculate principal stress directions and magnitudes
    
    Mathematical Formulation:
    =========================
    
    1. Principal Stress Angle:
       θ = ½ × arctan2(2τxy, σxx - σyy)
       
    2. Rotation Matrix:
       T = [[cos(θ), -sin(θ)],
            [sin(θ),  cos(θ)]]
    
    3. Principal Stress Transformation:
       σ_principal = T^T × [[σxx, τxy],
                            [τxy, σyy]] × T
    
    4. Principal Stress Components:
       σ₁ = σ_principal[0,0] (maximum principal stress)
       σ₂ = σ_principal[1,1] (minimum principal stress)
       τ_max = σ_principal[0,1] (should be ≈ 0 for principal directions)
    
    Args:
        sigma: Stress vector [σxx, σyy, τxy] in global coordinates
    
    Returns:
        sigmap: Principal stresses [σ₁, σ₂, τ_max]
        theta: Principal stress angle (radians)
    """
    # Calculate principal stress angle using robust arctan2 function
    theta = 1 / 2 * np.arctan2(2 * sigma[2], (sigma[0] - sigma[1]))
    
    # Construct rotation matrix for coordinate transformation
    t = np.array([[np.cos(theta), -np.sin(theta)],
                  [np.sin(theta),  np.cos(theta)]])
    
    # Transform stress tensor to principal coordinates
    sp = matmul_numba(matmul_numba(t.T, np.array([[sigma[0], sigma[2]], 
                         [sigma[2], sigma[1]]])), t)
    
    # Extract principal stress components
    sigmap = np.array([sp[0, 0], sp[1, 1], sp[0, 1]])
    
    return sigmap, theta

# ---------------- compiled for bars ----------------
@njit(nogil = True)
def calcdeformation(T, length, Ue):
    """
    Calculate bar deformation and determine tension/compression state
    
    Mathematical Formulation:
    =========================
    
    1. Local Displacement Transformation:
       U_local = T × U_global
    
    2. Axial Strain Calculation:
       ε = (u₂ - u₁) / L
    
    3. Bar Activation Logic:
       BarType = { 1  if ε > 0   (tension - bar active)
                 { 0  if ε ≤ 0  (compression - bar inactive)
    
    Args:
        T: Transformation matrix [2×4] from global to local coordinates
        length: Bar length (L)
        Ue: Element displacement vector [u1x, u1y, u2x, u2y] in global coordinates
    
    Returns:
        BarType: Bar activation state (0=inactive, 1=active)
    """
    # Transform global displacements to local axial displacements
    Ul = matmul_numba(T, Ue)
    
    # Calculate axial strain: ε = (u₂ - u₁) / L
    e = (Ul[1] - Ul[0]) / length
    
    # Determine bar activation based on strain sign
    if e[0] <= 0:  # Compression or zero strain
        BarType = 0  # Bar inactive (no contribution to stiffness)
    else:          # Tension
        BarType = 1  # Bar active (full stiffness contribution)
        
    return BarType

# ------ For multithreading use ----------------------
#---------------------------------------------------------

"""
Parallel Processing Functions for Element Updates
=================================================

These functions implement parallel processing for updating large numbers of
finite elements and bars.
"""

#--------------------- Bidimensional Elements -------------------
def bidimensionalElementUpdate(bidimensionalelement,U, Node, ShapeFnc, Nu0,Ec,Et, he=1.0):
    """
    Update single 2D element with current displacement state
    """
    bidimensionalelement.setUe(U)                                    
    bidimensionalelement.LocalK(Node, ShapeFnc, Nu0,Ec,Et, he)      
    bidimensionalelement.calcsigma()                                
    bidimensionalelement.calctheta()                               

def bidimensionalUpdate(bidimensionalelement, NElem, U, Node, ShapeFnc, Nu0, Ec, Et, he=1.0):
    """
    Parallel update of all 2D elements in the structure
    """
    def bfunction(i):
        """Update element i - designed for parallel execution"""
        bidimensionalElementUpdate(bidimensionalelement[i],U,Node, ShapeFnc, Nu0, Ec,Et, he)

    # Warm up Numba JIT with a single serial call before threading.
    bfunction(0)

    n_threads = min(max(1, multiprocessing.cpu_count()), 8)
    with ThreadPoolExecutor(n_threads) as ex:
        ex.map(bfunction, range(1, NElem))


#------------------- Bar Elements ------------------------------
def barElementUpdate(bar, U):
    """
    Update single bar element with current displacement state
    """
    bar.setUe(U)           
    bar.calcdeformation()  

def barsUpdate(Bars, NBars, U):
    """
    Parallel update of all bar elements in the structure
    """
    def bfunction(i):
        """Update bar i - designed for parallel execution"""
        barElementUpdate(Bars[i],U)
        
    # Parallel version with fixed thread count for efficiency
    with ThreadPoolExecutor(4) as ex:
        ex.map(bfunction,range(NBars))

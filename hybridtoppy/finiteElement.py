"""
Finite Element Analysis Framework for Hybrid Topology Optimization
================================================================

This module implements a finite element analysis framework combining:
- 2D polygonal elements for concrete structures
- 1D bar elements for steel reinforcement
- Nonlinear material behavior with stress-dependent properties
- Wachspress rational basis functions for arbitrary polygonal elements

Mathematical Foundations:
- 2D Element stiffness: Ke = he ∫ B^T D B dV (strain energy formulation) (he = thickness of the element)
- 1D Bar stiffness: Ke = (EA/L) T^T K_local T (truss element transformation)
- Global equilibrium: K U = F (linear system)
- Stress recovery: σ = D B U / A (constitutive relation)
"""

# import libraries
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize, root

from .auxiliary_numba import *

# -------------------------

class Generic():
    """
    Generic container class for shape function data storage
    
    Attributes:
        W: Quadrature weights for numerical integration
        N: Shape function values at quadrature points
        dNdxi: Shape function derivatives w.r.t. natural coordinates
    """
    def __init__(self, **kwds):
        self.__dict__.update(kwds)
        self.W = None      # Quadrature weights
        self.N = None      # Shape function matrix N[node, component, quad_point]
        self.dNdxi = None  # Shape function derivatives ∂N/∂ξ


# --------------------------------- Elements ------------------------
class BiDimensionalElement:
    """
    2D Polygonal Finite Element for Concrete Structures
    
    This class implements polygonal finite elements using Wachspress rational
    basis functions for arbitrary polygon shapes. The element supports:
    - Nonlinear material behavior with stress-dependent properties
    - Principal stress-based material orientation
    - Numerical integration over arbitrary polygons
    
    Mathematical formulation:
    - Displacement field: u = N * U_e (shape functions x nodal displacements)
    - Strain field: ε = B * U_e (strain-displacement matrix)
    - Stress field: σ = D * ε (constitutive matrix x strain)
    - Element stiffness: K_e = he ∫ B^T D B dV (virtual work principle) (he = thickness of the element)
    """
    def __init__(self,eNode):
        """
        Initialize polygonal element
        
        Args:
            eNode: Array of node indices defining the element connectivity
        """
        # Ensure eNode is a numpy array (in case it's passed as a list)
        if isinstance(eNode, list):
            eNode = np.array(eNode)
        
        self.eNode = eNode                    # Element node connectivity
        self.size = eNode.size                # Number of nodes in element
        self.NDof = self.size * 2             # Degrees of freedom = 2 × nodes (2D)
        
        # Global DOF mapping: [u1x, u1y, u2x, u2y, ..., unx, uny]
        # Formula: DOF_x = 2*node_id, DOF_y = 2*node_id + 1
        self.eDof = np.append([2 * self.eNode], [2 * self.eNode + 1], axis=0).reshape((self.NDof, 1),order = 'F')

        # Initialize element variables
        self.Ue = np.zeros(2 * self.size)    # Element displacement vector
        self.sigma = np.zeros(3)             # Stress vector [σx, σy, τxy]
        self.sigmap = np.zeros(3)            # Principal stresses [σ1, σ2, τmax]
        self.theta = 0                       # Principal stress angle (radians)
        self.Ke = np.zeros((2 * self.size, 2 * self.size))  # Element stiffness matrix

    def LocalK(self,Node, ShapeFnc, Nu0, Ec, Et, he=1.0):
        """
        Compute element stiffness matrix using numerical integration
        
        Mathematical formulation:
        K_e = h_e ∫ B^T D B dV = h_e Σ B^T(ξ_i) D B(ξ_i) w_i |J(ξ_i)|
        Where:
        - B: Strain-displacement matrix [∂N/∂x ∂N/∂y] arrangement
        - D: Constitutive matrix (plane stress/strain)
        - h_e: Thickness (out-of-plane dimension, beam width)
        - w_i: Quadrature weights
        - |J|: Jacobian determinant for coordinate transformation
        
        Args:
            Node: Global node coordinates array
            ShapeFnc: Shape function data for different polygon sizes
            Nu0: Poisson's ratio (ν₀)
            Ec: Concrete elastic modulus
            Et: Tangent modulus for nonlinear behavior
            h_e: Out-of-plane thickness (beam width) in mm
        """
        nn = np.size(self.eNode)
        # Call compiled function for efficient computation
        self.Ke, self.DB, self.ElemVol = LocalKbi(self.eNode, Node, ShapeFnc[nn].W, ShapeFnc[nn].dNdxi, Nu0,
                                   Ec, Et, self.sigmap, self.theta, he)  # compiled wrapper

    def calcElemArea(self,Node):
        """
        Calculate element area using the shoelace formula
        
        Mathematical formula (shoelace/surveyor's formula):
        A = ½|Σ(x_i * y_{i+1} - x_{i+1} * y_i)|
        
        This formula works for any simple polygon by summing the cross products
        of consecutive vertex coordinates.
        
        Args:
            Node: Global node coordinates array
        """
        vx = Node[self.eNode, 0]  # x-coordinates of element vertices
        vy = Node[self.eNode, 1]  # y-coordinates of element vertices
        
        # Shoelace formula implementation:
        # x_i * y_{i+1} - y_i * x_{i+1} for each edge
        self.ElemArea = 0.5 * sum(vx * np.append(vy[1:len(vy)], vy[0]) - vy * np.append(vx[1:len(vx)], vx[0]))

    def calcsigma(self):
        """
        Calculate element stresses from nodal displacements
        
        Mathematical formulation:
        σ = D B U_e / (A × t)
        
        Where:
        - σ: Stress vector [σx, σy, τxy] in MPa
        - D: Constitutive matrix (relates strain to stress)
        - B: Strain-displacement matrix
        - U_e: Element displacement vector
        - A: Element area IN-PLANE (2D projection)
        - t: Thickness (out-of-plane dimension)
        
        The stress is calculated over the TRUE 3D cross-sectional area (A × t)
        to ensure correct units and physical meaning.
        
        Args:
            thickness: Out-of-plane thickness (beam width)
        """
        self.sigma = calcsigma(self.DB, self.Ue, self.ElemArea, self.ElemVol).flatten() # compiled wrapper

    def calctheta(self):
        """
        Calculate principal stress directions for material orientation
        
        Mathematical formulation:
        Principal stresses: σ₁,₂ = (σx + σy)/2 ± √[((σx - σy)/2)² + τxy²]
        Principal angle: θ = ½ * arctan(2τxy / (σx - σy))
        
        This angle determines the orientation of material properties
        for anisotropic behavior (e.g., crack direction in concrete).
        """
        self.sigmap, self.theta = calctheta(self.sigma) # compiled wrapper
        
    def setUe(self, U):
        """
        Extract element displacements from global displacement vector
        
        Args:
            U: Global displacement vector
        """
        self.Ue = U[self.eDof] # no wrapper needed


# --------------------------------------
class Bar:
    """
    1D Bar Element for Steel Reinforcement
    
    This class implements 2-node truss elements for steel reinforcement bars.
    The element uses:
    - Linear displacement interpolation
    - Coordinate transformation from local to global system
    - Tension/compression only behavior (BarType flag)
    
    Mathematical formulation:
    - Local stiffness: K_local = (EA/L) * [[1, -1], [-1, 1]]
    - Global stiffness: K_global = T^T * K_local * T
    - Transformation matrix: T relates local axial to global x,y displacements
    """
    def __init__(self, bNodes, EA):
        """
        Initialize bar element
        
        Args:
            bNodes: Array with two node indices [node1, node2]
            EA: Axial stiffness (E = elastic modulus, A = cross-sectional area)
        """
        self.bNode = bNodes              # Bar node connectivity [node1, node2]
        self.EA = EA                     # Axial stiffness
        self.BarType = 0                 # Bar activation flag (0=inactive, 1=active)
        
        # Global DOF mapping for 2-node bar: [u1x, u1y, u2x, u2y]
        self.eDof = np.append([2 * self.bNode], [2 * self.bNode + 1], axis=0).reshape((4, 1), order='F')


    def LocalKBars(self, Node):
        """
        Compute bar element stiffness matrix with coordinate transformation
        
        Mathematical formulation:
        1. Calculate bar geometry:
           L = √[(x₂-x₁)² + (y₂-y₁)²]  (bar length)
           c = (x₂-x₁)/L, s = (y₂-y₁)/L  (direction cosines)
        
        2. Transformation matrix T:
           T = [[c, s, 0, 0],
                [0, 0, c, s]]
           Maps global DOFs [u1x, u1y, u2x, u2y] to local axial DOFs [u1, u2]
        
        3. Local stiffness matrix:
           K_local = (EA/L) * [[1, -1],
                               [-1, 1]]
        
        4. Global stiffness matrix:
           K_global = T^T * K_local * T
        
        Args:
            Node: Global node coordinates array
        """
        # Extract node coordinates
        x1 = Node[self.bNode[0], 0]  # x-coordinate of node 1
        y1 = Node[self.bNode[0], 1]  # y-coordinate of node 1
        x2 = Node[self.bNode[1], 0]  # x-coordinate of node 2
        y2 = Node[self.bNode[1], 1]  # y-coordinate of node 2

        # Calculate bar length: L = √[(Δx)² + (Δy)²]
        length = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        
        # Check for degenerate bar (zero or near-zero length)
        # Use a small tolerance to avoid numerical issues
        min_length = 1e-10
        if length < min_length:
            # Create zero stiffness matrix for degenerate bar
            Ke = np.zeros((4, 4))
            T = np.zeros((2, 4))
            c = 0.0
            s = 0.0
        else:
            # Calculate direction cosines for coordinate transformation
            c = (x2 - x1) / length      # cos(θ) = Δx/L
            s = (y2 - y1) / length      # sin(θ) = Δy/L
            
            # Transformation matrix T: maps global [u1x,u1y,u2x,u2y] to local [u1,u2]
            # T * U_global = U_local, where U_local = [u1_axial, u2_axial]
            T = np.array([[c, s, 0.0, 0.0], [0.0, 0.0, c, s]])

            # Global stiffness matrix: K_e = (EA/L) * T^T * K_local * T
            # where K_local = [[1,-1],[-1,1]] is the 1D truss stiffness
            Ke = self.EA / length * T.T @ np.array([[1.0, -1.0], [-1.0, 1.0]]) @ T
        
        # Store computed values
        self.Ke = Ke           # Element stiffness matrix (4×4) global
        self.l = length        # Bar length
        self.T = T             # Transformation matrix (2×4)

    def calcdeformation(self):
        """
        Calculate bar deformation and determine activation state
        
        This function computes the axial deformation and sets BarType:
        - BarType = 1: Bar is in tension (active)
        - BarType = 0: Bar is in compression or zero strain (inactive)
        
        Mathematical formulation:
        ε_axial = T * U_e / L  (axial strain)
        """
        self.BarType = calcdeformation(self.T, self.l, self.Ue) #wrapper

    def setUe(self, U):
        """
        Extract bar displacements from global displacement vector
        
        Args:
            U: Global displacement vector
        """
        self.Ue = U[self.eDof]
#--------------------------------------


class FiniteElementStructure:
    """
    Complete Finite Element System for Hybrid Topology Optimization
    
    This class manages the entire finite element analysis including:
    - Assembly of global stiffness matrix from elements and bars
    - Application of boundary conditions and loads
    - Nonlinear solution using fixed-point iteration
    - Shape function generation for polygonal elements
    
    The system combines:
    - 2D polygonal elements (concrete) with Wachspress basis functions
    - 1D bar elements (steel reinforcement) with tension-only behavior
    
    Mathematical system:
    Global equilibrium: K(U) * U = F
    where K(U) depends on displacement through material nonlinearity
    """
    def __init__(self, Mesher, Nu0 = 0.2, Ec=1, Et = 0.1, Es = 1, As = 1,Reg = 0, thickness = 1.0):
        """
        Initialize finite element structure
        
        Args:
            Mesher: Mesh object containing nodes, elements, bars, loads, supports
            Nu0: Poisson's ratio for concrete
            Ec: Elastic modulus for concrete  
            Et: Tangent modulus for nonlinear behavior
            Es: Steel elastic modulus
            As: Steel cross-sectional area
            Reg: Regularization parameter (not used currently)
            thickness: Out-of-plane thickness for 2D plane stress elements (mm)
                      This is the beam width in the 3D interpretation
        """
        self.Mesher = Mesher

        # Extract mesh data
        self.Node = self.Mesher.Node         # Node coordinates [x, y]
        self.NNode = np.size(self.Node, 0)   # Number of nodes
        self.Supp = self.Mesher.Supp         # Support conditions [node, ux_constrained, uy_constrained]
        self.Load = self.Mesher.Load         # Applied loads [node, Fx, Fy]

        # Material properties
        self.Nu0 = Nu0    # Poisson's ratio (ν₀)
        self.Ec = Ec      # Concrete elastic modulus
        self.Et = Et      # Tangent modulus for softening
        self.Es = Es      # Steel elastic modulus
        self.As = As      # Steel cross-sectional area
        self.EA = Es * As      # Steel bar axial stiffness EA = E_steel × A_bar
        self.Reg = Reg    # Regularization parameter
        self.he = thickness  # Out-of-plane thickness (beam width) for plane stress

        # Initialize 2D polygonal elements for concrete
        self.NElem = np.size(self.Mesher.Element, 0)  # Number of elements
        self.BiDimensionalElements = []
        for i in range(self.NElem):
            self.BiDimensionalElements.append(BiDimensionalElement(self.Mesher.Element[i]))

        # Initialize 1D bar elements for steel reinforcement
        self.NBars = len(self.Mesher.Bars)   # Number of bars
        self.Bars = []
        for i in range(self.NBars):
            self.Bars.append(Bar(self.Mesher.Bars[i], self.EA))
            self.Bars[i].LocalKBars(self.Node)  # Compute bar stiffness matrices

        # Store bar node indices for efficient access (needed for optimizer filtering)
        self.bars_node1 = np.array([bar.bNode[0] for bar in self.Bars])
        self.bars_node2 = np.array([bar.bNode[1] for bar in self.Bars])

        # Generate shape functions for polygonal elements
        # Complete system initialization
        self.TabShapeFnc()    # Generate shape functions for all polygon sizes
        self.setElemArea()    # Calculate element areas
        self.setSystem()      # Set up global system assembly

        # Initialize solution
        self.U = np.zeros(2 * self.NNode)                           # Global displacement vector
        self.update_k()                                             # Initial stiffness matrix assembly
        self.LenBars = np.array([bar.l for bar in self.Bars])      # Bar lengths for optimization
        self.SumLenBars = sum(self.LenBars)                        # Total reinforcement length

    def setElemArea(self):
        """
        Calculate areas for all polygonal elements
        
        Element areas are needed for:
        - Stress averaging (σ = ∫σdA / A)
        - Volume calculations in topology optimization
        - Numerical integration scaling
        """
        self.ElemArea = np.zeros(self.NElem)
        for el in range(0, self.NElem):
            self.BiDimensionalElements[el].calcElemArea(self.Node)
            self.ElemArea[el] = self.BiDimensionalElements[el].ElemArea

    def setSystem(self):
        """
        Set up global system assembly using sparse matrix format (COO)
        
        This method prepares the sparse matrix assembly by:
        1. Creating index arrays (i,j) for matrix positions
        2. Creating element arrays (e) to track which element contributes each term
        3. Preparing value arrays (k) for stiffness coefficients
        
        Assembly follows: K_global[i,j] += k * E[e] for material scaling
        
        Mathematical process:
        - Each element K_e contributes to global K at positions defined by element DOFs
        - Sparse assembly: K = Σ_e A_e^T K_e A_e (where A_e is assembly operator)
        """
        #-------Bidimensional Elements Assembly Data------------
        # Calculate DOFs per element (2 × number of nodes)
        self.ElemNDof = 2 * np.array([element.size for element in self.BiDimensionalElements])
        
        # Allocate arrays for sparse assembly (COO format)
        total_entries = sum(self.ElemNDof ** 2)  # Total stiffness matrix entries
        self.i1 = np.zeros(total_entries, dtype=int)  # Row indices
        self.j1 = self.i1.copy()                      # Column indices  
        self.e1 = self.i1.copy()                      # Element numbers
        self.k1 = np.zeros(total_entries)             # Stiffness values
        
        index = 0
        for el in range(0, self.NElem):
            NDof = self.ElemNDof[el]
            
            # Get element DOF numbering: [u1x, u1y, u2x, u2y, ..., unx, uny]
            eDof = np.append([2 * self.BiDimensionalElements[el].eNode], 
                           [2 * self.BiDimensionalElements[el].eNode + 1], 
                           axis=0).reshape((NDof, 1),order = 'F')
            
            # Create index matrices for element stiffness assembly
            # I[i,j] = row index for K_e[i,j] in global matrix
            # J[i,j] = column index for K_e[i,j] in global matrix
            I_matrix = np.repeat(eDof, NDof, axis=1)
            J_matrix = I_matrix.transpose()
            
            # Store assembly data
            self.i1[index:index + NDof ** 2] = I_matrix.flatten(order = 'F')
            self.j1[index:index + NDof ** 2] = J_matrix.flatten(order = 'F')
            self.e1[index:index + NDof ** 2] = el  # Element identifier
            index = index + NDof ** 2
            
        #-------Bar Elements Assembly Data-------------
        # Each bar has 4 DOFs (2 nodes × 2 directions)
        bar_entries = self.NBars * 16  # 4² = 16 entries per bar
        self.i2 = np.zeros(bar_entries, dtype=int)
        self.j2 = self.i2.copy()
        self.e2 = self.i2.copy()
        self.k2 = np.zeros(bar_entries)
        
        index = 0
        for bar in range(self.NBars):
            # Bar DOF numbering: [u1x, u1y, u2x, u2y]
            eDof = np.append([2 * self.Bars[bar].bNode],
                           [2 * self.Bars[bar].bNode + 1], 
                           axis = 0).reshape((4,1),order = 'F')
            
            # Create 4×4 index matrices for bar stiffness
            I_matrix = np.repeat(eDof, 4, axis=1)
            J_matrix = I_matrix.T
            
            # Store assembly data
            self.i2[index:index + 16] = I_matrix.flatten(order = 'F')
            self.j2[index:index + 16] = J_matrix.flatten(order = 'F')
            self.e2[index:index + 16] = bar + self.NElem  # Bar ID = element count + bar index
            index = index + 16
            
        # ------- Force Vector Assembly ------
        """
        Assemble global force vector from nodal loads
        
        Load format: [node_id, Fx, Fy]
        DOF mapping: x-force → DOF(2×node_id), y-force → DOF(2×node_id + 1)
        """
        NLoad = np.size(self.Load, 0)
        self.F = np.zeros(2 * self.NNode)
        
        # Apply x-direction forces: F[2*node] = Fx
        self.F[2 * self.Load[0:NLoad, 0].astype(int)] = self.Load[0:NLoad, 1]
        # Apply y-direction forces: F[2*node+1] = Fy  
        self.F[(2 * self.Load[0: NLoad, 0].astype(int)) + 1] = self.Load[0: NLoad, 2]
        
        # ------- Boundary Conditions ------
        """
        Apply displacement boundary conditions
        
        Support format: [node_id, x_constrained, y_constrained] (boolean flags)
        - x_constrained = True: u_x = 0 at this node
        - y_constrained = True: u_y = 0 at this node
        
        Process:
        1. Identify all constrained DOFs (FixedDofs)
        2. Create list of free DOFs (FreeDofs) 
        3. Reduced system: K_free * U_free = F_free
        """
        NSupp = np.size(self.Supp, 0)
        
        # Find constrained DOFs based on support conditions
        # X-direction constraints: DOF = 2*node_id
        x_constrained_dofs = (2 * self.Supp[0:NSupp, 0])[self.Supp[0:NSupp, 1].astype(bool)]
        # Y-direction constraints: DOF = 2*node_id + 1  
        y_constrained_dofs = (2 * self.Supp[0:NSupp, 0] + 1)[self.Supp[0:NSupp, 2].astype(bool)]
        
        # Combine all fixed DOFs
        FixedDofs = np.append(x_constrained_dofs, y_constrained_dofs)
        
        # Create arrays for free and fixed DOFs
        AllDofs = np.arange(0, 2 * self.NNode)              # All DOFs [0, 1, 2, ..., 2N-1]
        self.FreeDofs = np.setdiff1d(AllDofs, FixedDofs)    # Free DOFs (can move)
        self.Fl = self.F[self.FreeDofs]                     # Force vector for free DOFs only


    def update_k(self):
        """
        Update global stiffness matrix based on current displacements
        
        This method handles the nonlinear material behavior by:
        1. Updating element stiffness matrices based on current stress state
        2. Activating/deactivating bars based on tension/compression state
        3. Assembling updated global stiffness matrix
        
        Mathematical process:
        - Element stiffness: K_e = f(σ, θ, t) where σ = stress, θ = principal direction, t = thickness
        - Bar activation: BarType = 1 if ε_axial > 0 (tension), 0 otherwise
        - Global assembly: K = Σ A_e^T K_e A_e + Σ A_b^T K_b A_b * BarType_b
        """
        # Update element stiffness matrices based on current stress state
        bidimensionalUpdate(self.BiDimensionalElements,self.NElem,self.U,self.Node, self.ShapeFnc, self.Nu0, self.Ec, self.Et, self.he) # wrapper with thickness
        
        # Update bar states (tension/compression) and stiffness
        barsUpdate(self.Bars, self.NBars, self.U)
        
        # Assemble element stiffness contributions
        index = 0
        for el in range(self.NElem):
            NDof = self.ElemNDof[el]
            # Flatten element stiffness matrix in Fortran order for sparse assembly
            self.k1[index:index + NDof ** 2] =  self.BiDimensionalElements[el].Ke.flatten(order='F')
            index = index + NDof ** 2

        # Assemble bar stiffness contributions (with activation)
        index = 0
        for b in range(self.NBars):
            # Bar stiffness scaled by BarType (0=inactive, 1=active)
            # Only bars in tension contribute to stiffness
            self.k2[index:index + 16] = self.Bars[b].Ke.flatten(order='F') * self.Bars[b].BarType
            index = index + 16

        # Combine element and bar contributions for global assembly
        self.k = np.append(self.k1,self.k2)  # Stiffness values
        self.i = np.append(self.i1,self.i2)  # Row indices
        self.j = np.append(self.j1,self.j2)  # Column indices
        self.e = np.append(self.e1,self.e2)  # Element/bar identifiers

    def NonLinearFixedPoint(self, E, MaxIterFP=75, RelaxationFactor=0.7):
        """
        Solve nonlinear finite element system using fixed-point iteration with improved stability
        
        The nonlinearity arises from:
        1. Stress-dependent material properties (concrete cracking/softening)
        2. Bar activation/deactivation based on tension/compression state
        3. Principal stress-oriented material behavior
        
        Mathematical formulation:
        Find U such that: K(U) * U = F
        
        Fixed-point iteration with relaxation:
        U^(n+1) = RelaxationFactor * K(U^n)^(-1) * F + (1 - RelaxationFactor) * U^n
        
        Convergence criterion:
        ||U^(n+1) - U^n|| / ||U^n|| < tolerance
        
        Stabilization improvements:
        - Adaptive relaxation factor
        - Better oscillation detection
        - Gradual tolerance adjustment
        
        Args:
            E: Material density vector for topology optimization scaling
            MaxIterFP: Maximum number of fixed-point iterations (default: 50)
            RelaxationFactor: Relaxation parameter for stability (default: 0.7)
        """
        er_disp = np.inf         # Displacement convergence error
        er_energy = np.inf       # Energy convergence error
        tol_disp = 0.01          # Displacement tolerance (1% - literature standard)
        tol_energy = 0.001       # Energy tolerance (0.1% - more strict, Bathe 2006)
        inter = 0                # Iteration counter
        locked = False           # Oscillation lock flag
        oscillation_count = 0    # Count oscillations
        
        # Store previous errors for oscillation detection
        error_history = []
        energy_history = []
        
        while (er_disp > tol_disp) and inter < MaxIterFP:
            Ua = self.U.copy()         # Store previous displacement
            
            # Update stiffness matrix based on current state
            self.update_k()
            
            # Solve linear system with current stiffness
            self.FEAnalysis(E)
            
            # Apply relaxation to improve stability
            if inter > 0:  # Skip first iteration
                self.U = RelaxationFactor * self.U + (1 - RelaxationFactor) * Ua
            
            # Calculate displacement increment
            dU = self.U - Ua
            
            # CRITERION 1: Relative displacement error
            # er_disp = ||ΔU|| / ||U||
            er_disp = np.mean(abs(dU)) / (np.mean(abs(self.U)) + 1e-12)
            
            # CRITERION 2: Relative energy error (Bathe, 2006; Crisfield, 1991)
            # er_energy = |F^T·ΔU| / |F^T·U|
            # Measures work done by external forces (internal energy balance)
            work_increment = abs(self.F.T @ dU)
            total_work = abs(self.F.T @ self.U)
            er_energy = work_increment / (total_work + 1e-12)
            
            # Store error history
            error_history.append(er_disp)
            energy_history.append(er_energy)
            
            # Combined convergence indicator for display
            er = max(er_disp, er_energy)  # Maximum of both criteria
            
            # Print only every 10 iterations or if error is high (reduce verbosity)
            if inter % 10 == 0 or er > max(tol_disp, tol_energy) * 2:
                print(f'\t\t\tNonLinear It {inter}  er_disp={er_disp:.6f} er_energy={er_energy:.6f}')
            inter = inter + 1
            
            # Adaptive relaxation: continuous adjustment based on convergence behavior
            if inter > 3 and len(error_history) >= 4:
                # Analyze recent convergence trend (last 4 iterations)
                recent_disp = error_history[-4:]
                recent_energy = energy_history[-4:]
                
                # Check if oscillating (error increases after decrease)
                disp_oscillating = (recent_disp[-1] > recent_disp[-2] and recent_disp[-2] < recent_disp[-3])
                energy_oscillating = (recent_energy[-1] > recent_energy[-2] and recent_energy[-2] < recent_energy[-3])
                
                # Check if converging monotonically (all decreasing)
                disp_converging = all(recent_disp[i] > recent_disp[i+1] for i in range(len(recent_disp)-1))
                energy_converging = all(recent_energy[i] > recent_energy[i+1] for i in range(len(recent_energy)-1))
                
                # Check convergence rate (fast vs slow)
                if len(error_history) >= 6:
                    disp_rate = (error_history[-6] - error_history[-1]) / 5  # Average reduction per iteration
                    energy_rate = (energy_history[-6] - energy_history[-1]) / 5
                    slow_convergence = (disp_rate < tol_disp * 0.01) and (energy_rate < tol_energy * 0.01)
                else:
                    slow_convergence = False
                
                # ADAPTIVE STRATEGY
                old_factor = RelaxationFactor
                
                # Case 1: Oscillating → REDUCE relaxation (more damping)
                if (disp_oscillating or energy_oscillating) and not locked:
                    RelaxationFactor = max(RelaxationFactor * 0.85, 0.4)  # Reduce by 15%, min 0.4
                    if abs(old_factor - RelaxationFactor) > 0.01:
                        print(f'\t\t\t\t[WARNING] Oscillation detected, reducing RelaxFactor: {old_factor:.3f} -> {RelaxationFactor:.3f}')
                
                # Case 2: Monotonic convergence but SLOW → INCREASE relaxation (less damping, faster)
                elif (disp_converging and energy_converging) and slow_convergence and inter > 10:
                    RelaxationFactor = min(RelaxationFactor * 1.05, 0.85)  # Increase by 5%, max 0.85
                    if abs(old_factor - RelaxationFactor) > 0.01 and inter % 5 == 0:
                        print(f'\t\t\t\t⚡ Slow but stable convergence, increasing RelaxFactor: {old_factor:.3f} → {RelaxationFactor:.3f}')
                
                # Case 3: Very close to convergence → INCREASE for final push
                elif (er_disp < tol_disp * 1.5 and er_energy < tol_energy * 1.5) and inter > 5:
                    RelaxationFactor = min(RelaxationFactor * 1.1, 0.9)  # Increase by 10%, max 0.9
                
            # Improved oscillation detection using both criteria (for severe cases)
            if len(error_history) >= 25:
                # Check if errors are oscillating around a value
                recent_errors_disp = error_history[-4:]
                recent_errors_energy = energy_history[-4:]
                
                avg_error_disp = np.mean(recent_errors_disp)
                error_variation_disp = np.std(recent_errors_disp)
                
                avg_error_energy = np.mean(recent_errors_energy)
                error_variation_energy = np.std(recent_errors_energy)
                
                # Detect SEVERE oscillation: high variation relative to mean
                oscillating_disp = error_variation_disp > avg_error_disp * 0.15  # Increased threshold
                oscillating_energy = error_variation_energy > avg_error_energy * 0.15
                
                if (oscillating_disp or oscillating_energy) and inter > 5:
                    oscillation_count += 1
                    if oscillation_count >= 2 and not locked:
                        locked = True
                        # SEVERE oscillation: strong damping + relax tolerances
                        RelaxationFactor = max(RelaxationFactor * 0.7, 0.3)  # Strong reduction
                        tol_disp = min(tol_disp * 1.5, 0.02)
                        tol_energy = min(tol_energy * 1.5, 0.002)
                        print(f'\t\t\t\t[WARNING] SEVERE oscillation detected, strong adjustments:')
                        print(f'\t\t\t\t   RelaxFactor={RelaxationFactor:.2f}, Tol_disp={tol_disp:.4f}, Tol_energy={tol_energy:.5f}')
            
            # Additional stabilization for persistent oscillations
            if locked and inter > 15:
                # Apply stronger averaging for very persistent oscillations
                if len(error_history) >= 3: 
                    # Average with previous two solutions
                    U_prev2 = getattr(self, '_U_prev2', Ua)
                    U_prev1 = getattr(self, '_U_prev1', Ua)
                    self.U = 0.5 * self.U + 0.3 * U_prev1 + 0.2 * U_prev2
                    
                    # Store previous solutions
                    self._U_prev2 = U_prev1
                    self._U_prev1 = Ua
                    
                    # Uncomment below to see stabilization messages
                    # print(f'\t\t\t\t⚖️ Applying multi-step averaging for stability')
        
        # Check convergence status after loop exit
        if inter >= MaxIterFP:
            print(f'\t\t\t  WARNING: Fixed-point iteration reached maximum limit ({MaxIterFP} iterations)')
            print(f'\t\t\t  Final errors: disp={er_disp:.6f} (tol={tol_disp:.6f}), energy={er_energy:.6f} (tol={tol_energy:.6f})')
            print('\t\t\t  Consider: 1) Increasing MaxIterFP, 2) Adjusting material properties, 3) Check model stability')
            
            # Check if we're close to convergence
            if er_disp < tol_disp * 2 and er_energy < tol_energy * 2:
                print('\t\t\t    [OK] Close to convergence - continuing with current solution')
            else:
                print('\t\t\t    [WARNING] Far from convergence - results may be unreliable')
        else:
            print(f'\t\t\t[OK] Fixed-point converged in {inter} iterations')
            print(f'\t\t\t   er_disp={er_disp:.6f} (tol={tol_disp:.6f}), er_energy={er_energy:.6f} (tol={tol_energy:.6f})')
            
        # Clean up stored previous solutions
        if hasattr(self, '_U_prev1'):
            delattr(self, '_U_prev1')
        if hasattr(self, '_U_prev2'):
            delattr(self, '_U_prev2')

    def FEAnalysis(self, E):
        """
        Solve linear finite element system: K * U = F
        
        Mathematical process:
        1. Assemble global stiffness matrix: K = Σ K_e * E[e]
        2. Apply material scaling from topology optimization
        3. Extract free DOF system: K_free * U_free = F_free  
        4. Solve reduced system using sparse solver
        5. Insert solution into global displacement vector
        
        Args:
            E: Element material density vector for SIMP scaling
               E[e] ∈ [0,1] where 0=void, 1=solid material
        """
        # Assemble global stiffness matrix with material scaling
        # K_global = Σ K_element[e] * E[e] (SIMP material interpolation)
        K = sparse.csr_matrix((self.k * E[self.e], (self.i, self.j)), 
                              shape=(max(self.i) + 1, max(self.j) + 1))
        
        # Extract reduced system for free DOFs only
        # K_reduced = K[free_rows, free_cols]
        Kl = K[self.FreeDofs,:][:,self.FreeDofs]
        
        # Solve reduced linear system: K_free * U_free = F_free
        # Add a tiny epsilon to the diagonal for numerical stability (prevents singular matrices)
        Kl = Kl + sparse.eye(Kl.shape[0]) * 1e-7
        
        # Check for NaNs or Inf in the matrix to prevent solver crashes
        if not np.all(np.isfinite(Kl.data)):
            print("      [WARNING] Kl contains NaNs or Inf! Fixing...")
            Kl.data = np.nan_to_num(Kl.data, nan=0.0, posinf=1.0e10, neginf=-1.0e10)
        
        # Using iterative GMRES solver instead of direct spsolve for improved robustness on Windows
        from scipy.sparse.linalg import gmres
        try:
            # atol ensures the solver doesn't stop too early or too late
            U_free, exit_code = gmres(Kl, self.F[self.FreeDofs], atol=1e-8, maxiter=5000)
            if exit_code != 0:
                print(f"      [WARNING] GMRES exited with code {exit_code} (convergence issue)")
            self.U[self.FreeDofs] = U_free
        except Exception as e:
            print(f"      [ERROR] GMRES failed: {e}. Falling back to spsolve...")
            from scipy.sparse.linalg import spsolve
            self.U[self.FreeDofs] = spsolve(Kl, self.F[self.FreeDofs])

        # Fixed DOFs remain zero (displacement boundary conditions)











    #------------------------Tabulate Shape Function--------------------------------------------------------
    def TabShapeFnc(self):
        """
        Generate shape functions for polygonal finite elements
        
        This method creates Wachspress rational basis functions for arbitrary
        polygonal elements. The process involves:
        
        1. PolyTrnglt: Create polygon triangulation
        2. PolyShapeFnc: Compute Wachspress coordinates and shape functions
        3. PolyQuad: Generate quadrature points and weights
        4. Store shape function data for all polygon sizes in the mesh
        
        Mathematical foundation:
        Wachspress coordinates provide rational basis functions for convex polygons
        that satisfy partition of unity and reproduce linear fields exactly.
        """
        
        def PolyTrnglt(nn, xi):
            """
            Create triangulation of regular n-sided polygon
            
            Mathematical process:
            1. Generate regular polygon vertices: (cos(2πi/n), sin(2πi/n))
            2. Add integration point ξ as interior point
            3. Create triangulation connecting interior point to edges
            
            Args:
                nn: Number of polygon sides
                xi: Integration point coordinates [ξ₁, ξ₂]
                
            Returns:
                p: Point coordinates [vertices + integration_point]
                Tri: Triangle connectivity for barycentric coordinates
            """
            temp = np.array(range(1,nn+1))
            # Regular polygon vertices: p_i = (cos(2πi/n), sin(2πi/n))
            p = np.append([np.cos(2*np.pi*temp/nn)],[np.sin(2*np.pi*temp/nn)], axis=0).T
            
            # Add integration point as last point
            p = np.append(p,[xi], axis=0)
            
            # Triangulation: each triangle connects integration point to polygon edge
            # Triangle i: [integration_point, vertex_i, vertex_{i+1}]
            Tri = np.zeros((nn,3), dtype=int)
            Tri[0:nn,0] = nn                     # Integration point index
            Tri[0:nn,1] = np.arange(nn)         # Current vertex
            Tri[0:nn,2] = np.arange(1,nn+1)     # Next vertex (with wraparound)
            Tri[nn-1, 2] = 0  # Last triangle wraps to first vertex
            return p, Tri

        def PolyShapeFnc(nn, xi):
            """
            Compute Wachspress rational basis functions for n-sided polygon
            
            Mathematical foundation:
            Wachspress coordinates provide rational basis functions for convex polygons.
            
            Key formulas:
            1. Triangle areas: A_i = ½|det([p₁ p₂ p₃; 1 1 1])|
            2. Wachspress coordinates: α_i = 1/(A_i × A_{i+1})
            3. Shape functions: N_i = α_i / Σα_j (normalization)
            4. Derivatives: ∂N_i/∂ξ = (∂α_i/∂ξ - N_i × ∂(Σα)/∂ξ) / Σα
            
            Properties:
            - Partition of unity: Σ N_i = 1
            - Linear completeness: Σ N_i × p_i = ξ (for linear fields)
            - Non-negative for convex polygons
            - Rational functions (polynomials over polynomials)
            
            Args:
                nn: Number of polygon vertices
                xi: Integration point coordinates [ξ₁, ξ₂]
                
            Returns:
                N: Shape function values [N₁, N₂, ..., N_n]
                dNdxi: Shape function derivatives [∂N_i/∂ξ₁, ∂N_i/∂ξ₂]
            """
            # Initialize arrays
            N = np.zeros((nn,1))          # Shape function values
            alpha = np.zeros((nn, 1))     # Wachspress coordinates
            dNdxi = np.zeros((nn, 2))     # Shape function derivatives
            dalpha = np.zeros((nn, 2))    # Wachspress coordinate derivatives
            sum_alpha = 0.0               # Sum of Wachspress coordinates
            sum_dalpha = np.zeros((1, 2)) # Sum of coordinate derivatives
            A = np.zeros((nn, 1))         # Triangle areas
            dA = np.zeros((nn, 2))        # Area derivatives
            
            # Get polygon triangulation
            p, Tri = PolyTrnglt(nn,xi)
            
            # Calculate triangle areas and derivatives
            for i in range(0,nn):
                sctr = Tri[i]  # Triangle vertex indices
                pT = p[sctr]   # Triangle vertex coordinates
                
                # Triangle area using determinant formula:
                # A = ½|det([x₁ y₁ 1; x₂ y₂ 1; x₃ y₃ 1])|
                A[i] = 1 / 2 * np.linalg.det(np.column_stack([pT, np.ones((3, 1))]))
                
                # Area derivatives with respect to integration point coordinates
                # ∂A/∂ξ₁ = ½(y₃ - y₂), ∂A/∂ξ₂ = ½(x₂ - x₃)
                dA[i, 0] = 1 / 2 * (pT[2, 1] - pT[1, 1])  # ∂A/∂ξ₁
                dA[i, 1] = 1 / 2 * (pT[1, 0] - pT[2, 0])  # ∂A/∂ξ₂
                
            # Extend area arrays for cyclic indexing (A_{n+1} = A_1)
            A = np.append([A[-1,:]],A)    # A = [A_n, A_1, A_2, ..., A_n]
            dA = np.append([dA[-1,:]],dA, axis=0)
            
            # Calculate Wachspress coordinates and derivatives
            for i in range(0,nn):
                # Wachspress coordinate: α_i = 1/(A_i × A_{i+1})
                alpha[i] = 1 / (A[i] * A[i + 1])
                
                # Wachspress coordinate derivatives using product rule:
                # ∂α_i/∂ξ = -α_i × (∂A_i/∂ξ/A_i + ∂A_{i+1}/∂ξ/A_{i+1})
                dalpha[i, 0] = -alpha[i] * (dA[i, 0] / A[i] + dA[i + 1, 0] / A[i + 1])
                dalpha[i, 1] = -alpha[i] * (dA[i, 1] / A[i] + dA[i + 1, 1] / A[i + 1])
                # Accumulate sums for normalization
                sum_alpha = sum_alpha + alpha[i]           # Σα_j
                sum_dalpha = sum_dalpha + dalpha[i, :]     # Σ(∂α_j/∂ξ)
                
            # Normalize to get shape functions and derivatives
            for i in range(0,nn):
                # Shape function: N_i = α_i / Σα_j (ensures partition of unity)
                N[i] = alpha[i] / sum_alpha
                
                # Shape function derivative using quotient rule:
                # ∂N_i/∂ξ = (∂α_i/∂ξ × Σα - α_i × Σ(∂α/∂ξ)) / (Σα)²
                #         = (∂α_i/∂ξ - N_i × Σ(∂α/∂ξ)) / Σα
                dNdxi[i,:] = (dalpha[i,:] - N[i] * sum_dalpha) / sum_alpha
                
            return N, dNdxi

        def TriQuad():
            """
            3-point Gauss quadrature for reference triangle
            
            Integration points and weights for exact integration of quadratic
            polynomials over the reference triangle with vertices (0,0), (1,0), (0,1)
            
            Returns:
                weight: Quadrature weights [w₁, w₂, w₃] 
                point: Integration points [(ξ₁,η₁), (ξ₂,η₂), (ξ₃,η₃)]
            """
            # 3-point symmetric quadrature for triangle
            point = np.array([[1 / 6, 1 / 6],      # Point 1
                              [2 / 3, 1 / 6],      # Point 2  
                              [1 / 6, 2 / 3]])     # Point 3
            weight = np.array([1 / 6, 1 / 6, 1 / 6])  # Equal weights
            return weight, point
            
        def TriShapeFnc(s):
            """
            Linear shape functions for reference triangle
            
            Reference triangle vertices: (0,0), (1,0), (0,1)
            Shape functions: N₁ = 1-s-t, N₂ = s, N₃ = t
            
            Args:
                s: Natural coordinates [s, t] in reference triangle
                
            Returns:
                N: Shape function values [N₁, N₂, N₃]
                dNds: Shape function derivatives [∂N_i/∂s, ∂N_i/∂t]
            """
            N = np.array([1 - s[0] - s[1], s[0], s[1]])  # Linear basis functions
            dNds = np.array([[-1, -1],                   # ∂N/∂s derivatives
                             [ 1,  0], 
                             [ 0,  1]])
            return N, dNds

        def PolyQuad(nn):
            """
            Generate quadrature points and weights for n-sided polygon
            
            Process:
            1. Decompose polygon into triangles using PolyTrnglt
            2. Map triangle quadrature to each sub-triangle
            3. Apply coordinate transformation and Jacobian scaling
            
            Mathematical transformation:
            x_global = Σ N_i(ξ_triangle) × x_i^triangle
            w_global = w_triangle × |det(J)|
            
            where J is the Jacobian of the triangle-to-global transformation
            
            Args:
                nn: Number of polygon sides
                
            Returns:
                weight: Quadrature weights for polygon integration
                point: Quadrature points in polygon coordinates
            """
            W, Q = TriQuad()  # Get triangle quadrature rule
            p, Tri = PolyTrnglt(nn, np.array([0,0]))  # Polygon triangulation with center at origin
            
            # Allocate arrays for polygon quadrature
            point = np.zeros((nn * len(W), 2))     # Integration points
            weight = np.zeros((nn * len(W), 1))    # Integration weights
            
            # Transform triangle quadrature to each polygon sub-triangle
            for k in range(0, nn):  # Loop over sub-triangles
                sctr = Tri[k,:]  # Current triangle vertices
                
                for q in range(0, len(W)):  # Loop over quadrature points
                    # Triangle shape functions at quadrature point
                    N, dNdS = TriShapeFnc(Q[q,:])
                    
                    # Jacobian matrix for coordinate transformation
                    # J = ∂x/∂ξ = Σ x_i × ∂N_i/∂ξ
                    J0 = p[sctr,:].T @ dNdS
                    
                    # Global index for storage
                    idx = k * len(W) + q
                    
                    # Transform triangle point to global coordinates
                    # x_global = Σ N_i × x_i (isoparametric mapping)
                    point[idx,:] = N.T @ p[sctr,:]
                    
                    # Scale weight by Jacobian determinant for area transformation
                    # w_global = w_triangle × |det(J)|
                    weight[idx] = np.linalg.det(J0) * W[q]
                    
            return weight, point

        # Generate shape function data for all polygon sizes in mesh
        ElemNNode = [element.size for element in self.BiDimensionalElements]
        self.ShapeFnc = [Generic() for n in range(0, max(ElemNNode)+1)]
        
        for nn in range(min(ElemNNode), max(ElemNNode)+1):
            # Generate quadrature rule for nn-sided polygon
            [W, Q] = PolyQuad(nn)
            
            # Store quadrature weights
            self.ShapeFnc[nn].W = W
            
            # Initialize shape function arrays
            # N[node, component, quadrature_point]
            self.ShapeFnc[nn].N = np.zeros((nn, 1, np.size(W, 0)))
            # dNdxi[node, spatial_direction, quadrature_point]  
            self.ShapeFnc[nn].dNdxi = np.zeros((nn, 2, np.size(W, 0)))
            
            # Calculate shape functions at all quadrature points
            for q in range(0, np.size(W, 0)):
                # Compute Wachspress shape functions at quadrature point Q[q,:]
                N, dNdxi = PolyShapeFnc(nn, Q[q,:])
                
                # Store shape function values and derivatives
                self.ShapeFnc[nn].N[:, :, q] = N        # N_i(ξ_q)
                self.ShapeFnc[nn].dNdxi[:, :, q] = dNdxi # ∂N_i/∂ξ(ξ_q)
                
        """
        Final shape function data structure:
        self.ShapeFnc[nn].W[q] = quadrature weight at point q
        self.ShapeFnc[nn].N[i,0,q] = shape function N_i at quadrature point q
        self.ShapeFnc[nn].dNdxi[i,0,q] = ∂N_i/∂ξ₁ at quadrature point q
        self.ShapeFnc[nn].dNdxi[i,1,q] = ∂N_i/∂ξ₂ at quadrature point q
        
        This data is used in element stiffness matrix integration:
        K_e = Σ_q B^T(ξ_q) D B(ξ_q) w_q |J(ξ_q)|
        """
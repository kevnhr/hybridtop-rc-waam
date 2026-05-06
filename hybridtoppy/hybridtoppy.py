"""
HybridTop: Hybrid Topology Optimization Framework
==================================================

This module implements topology optimization for hybrid structures containing:
- Continuous 2D elements (polygons, typically representing concrete)
- 1D truss/bar elements (typically representing steel reinforcement)

The optimization simultaneously optimizes both element types to achieve
structural efficiency while satisfying volume constraints.

Main Classes:
-------------
- HybridTop: Main optimizer class implementing Optimality Criteria (OC) method

Key Features:
-------------
- Dual material interpolation (separate for 2D and 1D elements)
- Projection/filtering using matrix P
- Compliance minimization (maximize stiffness)
- Volume constraint satisfaction
- Nonlinear and linear FEM analysis options
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import matplotlib as mpl

from grandpy.GRANDpy import PlotBoundary


class HybridTop:
    """
    Hybrid Topology Optimization Class
    
    Optimizes structures with both continuous (2D polygon) and discrete (1D bar) elements.
    Uses Optimality Criteria (OC) method to solve the optimization problem:
    
    Optimization Problem:
    ---------------------
    minimize:   f = compliance = U^T × K × U = F^T × U
    subject to: g = (Σ V_i × ρ_i) - V_target ≤ 0
                0 ≤ ρ_i ≤ 1  for all elements i
    
    where:
    - U = displacement vector
    - K = global stiffness matrix
    - F = force vector
    - ρ_i = pseudo-density of element i
    - V_i = volume of element i
    """
    
    def __init__(self, VolFrac: float, P, MatIntFncEl, MatIntFncBar, z1Ini=None, z2Ini=None,
                 zMin=0.0, zMax=1.0, Tol=0.01, MaxIter=150, OCMove=0.2, OCEta=0.5, penal=3.0):
        """
        Initialize HybridTop optimizer
        
        Parameters:
        -----------
        VolFrac : float
            Target volume fraction (0.0 to 1.0)
            Example: 0.5 = use 50% of initial volume
        
        P : sparse matrix
            Projection/filtering matrix for density field
            Maps design variables to physical densities
            Size: (N_filtered × N_elements)
        
        MatIntFncEl : callable
            Material interpolation function for 2D elements
            Signature: MatIntFncEl(rho, penal) -> (E, dE/drho, V, dV/drho)
            Typically implements SIMP: E(ρ) = E_min + ρ^p × (E_0 - E_min)
        
        MatIntFncBar : callable
            Material interpolation function for 1D bar elements
            Signature: MatIntFncBar(rho) -> (E, dE/drho, V, dV/drho)
        
        z1Ini : ndarray, optional
            Initial density for 2D elements [N_elem × 1]
            If None, initialized in set_fem()
        
        z2Ini : ndarray, optional
            Initial density for 1D bars [N_bars × 1]
            If None, initialized in set_fem()
        
        zMin : float, default=0.0
            Minimum allowed density (avoid singularities if > 0)
            Typical: 0.001 to avoid ill-conditioning
        
        zMax : float, default=1.0
            Maximum allowed density (full material = 1.0)
        
        Tol : float, default=0.01
            Convergence tolerance (1% change)
            Iteration stops when: max(|ρ_new - ρ_old|) < Tol
        
        MaxIter : int, default=150
            Maximum number of iterations (safety limit)
        
        OCMove : float, default=0.2
            Move limit for Optimality Criteria update (20%)
            Controls maximum density change per iteration
            Range: [0.01, 0.5]
            - Smaller: more stable, slower convergence
            - Larger: faster, may oscillate
        
        OCEta : float, default=0.5
            Damping/relaxation parameter η for OC update
            ρ_new = ρ_old × (factor)^η
            Range: [0.3, 0.7]
            - 0.5: balanced damping (recommended)
            - Lower: more conservative
            - Higher: more aggressive
        
        penal : float, default=1.0
            Penalization factor for SIMP interpolation
            Higher values push toward 0/1 solutions
            Typical: 1.0-4.0 (3.0 is standard for SIMP)
        
        he : float, optional
            Characteristic element size for filtering
            Used in projection matrix P construction
        """
        # Store optimization parameters
        self.VolFrac = VolFrac          # Target volume fraction
        self.P = P                      # Projection matrix
        
        # Design variables (pseudo-densities)
        self.z1 = z1Ini                 # 2D element densities
        self.z2 = z2Ini                 # Bar element densities
        
        # Material interpolation functions
        self.MatIntFncEl = MatIntFncEl   # For 2D elements
        self.MatIntFncBar = MatIntFncBar # For bars
        
        # Bounds and convergence
        self.zMin = zMin                # Minimum density
        self.zMax = zMax                # Maximum density
        self.Tol = Tol                  # Convergence tolerance
        self.MaxIter = MaxIter          # Max iterations
        
        # Optimality Criteria parameters
        self.OCMove = OCMove            # Move limit
        self.OCEta = OCEta              # Damping parameter
        
        # Other parameters
        self.penal = penal              # SIMP penalization

    def set_fem(self, fem, ratioelembar=0.2):
        """
        Initialize FEM structure and set initial densities
        
        Distributes initial volume between 2D elements and bars based on ratio.
        
        Parameters:
        -----------
        fem : FiniteElementStructure
            FEM object containing mesh, analysis methods, etc.
            Must have: NElem, NBars, ElemArea, SumLenBars
        
        ratioelembar : float, default=0.2
            Volume distribution ratio (0.0 to 1.0)
            - Fraction allocated to 2D elements
            - Remaining (1 - ratio) allocated to bars
            Example: 0.2 → 20% to 2D elements, 80% to bars
        
        Initialization:
        ---------------
        z1 (2D elements):
            ρ_1 = ratioelembar × VolFrac  (uniform distribution)
        
        z2 (bars):
            ρ_2 = (1 - ratioelembar) × V_total / L_total
            where V_total = total available volume
                  L_total = sum of all bar lengths
        """
        self.fem = fem
        
        # Total available volume (3D): Σ(A_elem) × VolFrac × thickness
        TotalVolume = sum(fem.ElemArea) * self.VolFrac
        
        # Initialize 2D element densities (uniform)
        self.z1 = ratioelembar * self.VolFrac * np.ones(self.fem.NElem)
        
        # Initialize bar densities (normalized by total bar length)
        self.z2 = (1 - ratioelembar) * TotalVolume / (fem.SumLenBars * self.As) * np.ones(self.fem.NBars)

    def Opt(self, method=None):
        """
        Run topology optimization using Optimality Criteria (OC) method
        
        Algorithm Overview:
        -------------------
        1. Initialize densities and parameters
        2. Loop until convergence or max iterations:
           a. Perform FEM analysis (linear or nonlinear)
           b. Compute objective function and constraint
           c. Calculate sensitivities (∂f/∂ρ, ∂g/∂ρ)
           d. Update densities using OC method
           e. Check convergence
        3. Store final solution
        
        Parameters:
        -----------
        method : list[int], optional
            Control nonlinear analysis frequency [method_type, initial_iters, frequency]
            - method[0]: Analysis type (1 = OC)
            - method[1]: Use nonlinear for first N iterations
            - method[2]: Then use nonlinear every Nth iteration
            Example: [1, 10, 5] → nonlinear for first 10, then every 5th
            Default: [1, 10, 5]
        
        Convergence Criterion:
        ----------------------
        Change = max(|ρ_new - ρ_old|) / (ρ_max - ρ_min)
        Stop when: Change < Tol
        
        Updates:
        --------
        - self.z1, self.z2: Final densities
        - self.V1, self.V2: Final volumes
        
        Raises:
        -------
        RuntimeError
            If FEM structure not initialized (call set_fem first)
        """
        if method is None:
            method = [1, 10, 5]
        
        # Initialize iteration counter and convergence tracking
        Iter = 0
        Tol = self.Tol * (self.zMax - self.zMin)  # Scale tolerance by density range
        Change = 2 * Tol  # Initialize change > tolerance
        
        # Copy design variables for iteration
        z1 = self.z1  # 2D element densities
        z2 = self.z2  # Bar densities
        P = self.P    # Projection matrix
        
        # Check if FEM is initialized
        try: 
            self.fem
        except: 
            raise RuntimeError("FEM structure not defined. Call set_fem() first.")
        
        # Apply projection and interpolate initial material properties
        # For 2D elements: E1(ρ), V1(ρ), and their derivatives
        E1, dE1dy1, V1, dV1dy1 = self.MatIntFncEl((P @ z1).flatten(), self.penal)
        
        # For bars: E2(ρ), V2(ρ), and their derivatives
        E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2)
        
        # ==========================================
        # MAIN OPTIMIZATION LOOP
        # ==========================================
        while (Iter < self.MaxIter) and (Change > Tol):
            # Combine element stiffnesses for FEM analysis
            E = np.append(E1, E2)
            
            # Perform FEM analysis
            # Use nonlinear analysis if:
            # - Within first method[1] iterations, OR
            # - Current iteration is multiple of method[2]
            if Iter < method[1] or Iter % method[2] == 0:
                self.fem.NonLinearFixedPoint(E)  # Nonlinear analysis (P-Delta, large deformation)
            else:
                self.fem.FEAnalysis(E)           # Linear analysis (faster)
            
            Iter = Iter + 1
            
            # ==========================================
            # COMPUTE OBJECTIVE AND CONSTRAINT
            # ==========================================
            # Objective: f = compliance (to minimize)
            # Returns: f, ∂f/∂E1, ∂f/∂V1, ∂f/∂E2, ∂f/∂V2
            f, dfdE1, dfdV1, dfdE2, dfdV2 = self.ObjectiveFnc(E1, E2, V1, V2)
            
            # Constraint: g = volume - target (should be ≤ 0)
            # Returns: g, ∂g/∂E1, ∂g/∂V1, ∂g/∂V2, ∂g/∂E2
            g, dgdE1, dgdV1, dgdV2, dgdE2 = self.ConstraintFnc(E1, E2, V1, V2)
            
            # ==========================================
            # COMPUTE DESIGN SENSITIVITIES (Chain Rule)
            # ==========================================
            # For 2D elements: ∂f/∂z1 = P^T × [∂E1/∂y1 × ∂f/∂E1 + ∂V1/∂y1 × ∂f/∂V1]
            dfdz1 = P.transpose() @ (dE1dy1 * dfdE1 + dV1dy1 * dfdV1)
            dgdz1 = P.transpose() @ (dE1dy1 * dgdE1 + dV1dy1 * dgdV1)
            
            # For bars: ∂f/∂z2 = ∂E2/∂y2 × ∂f/∂E2 + ∂V2/∂y2 × ∂f/∂V2
            dfdz2 = (dE2dy2 * dfdE2 + dV2dy2 * dfdV2)
            dgdz2 = (dE2dy2 * dgdE2 + dV2dy2 * dgdV2)
            
            # ==========================================
            # UPDATE DESIGN VARIABLES (OC METHOD)
            # ==========================================
            z1, z2, Change = self.UpdateScheme(g, dfdz1, dgdz1, z1, dfdz2, dgdz2, z2)
            
            # Recompute material properties with updated densities
            E1, dE1dy1, V1, dV1dy1 = self.MatIntFncEl((P @ z1).flatten(), self.penal)
            E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2)
            
            # Print iteration progress
            print(f'It: {Iter} \t Objective: {f} \tChange: {Change}')

        # Store final solution
        self.z1 = z1  # Final 2D element densities
        self.z2 = z2  # Final bar densities
        self.V1 = V1  # Final 2D element volumes
        self.V2 = V2  # Final bar volumes

    def ObjectiveFnc(self, E1, E2, V1, V2):
        """
        Compute objective function and its sensitivities
        
        Objective: Minimize compliance (maximize stiffness)
        -----------------
        f = U^T × K × U = F^T × U
        
        where:
        - U = displacement vector (from FEM analysis)
        - K = global stiffness matrix
        - F = applied force vector
        
        Compliance interpretation:
        - Lower compliance → stiffer structure
        - Compliance = work done by forces = strain energy
        
        Sensitivities:
        --------------
        ∂f/∂E_i = -u_i^T × k_i × u_i  (local element compliance)
        ∂f/∂V_i = 0  (objective independent of volume directly)
        
        Parameters:
        -----------
        E1, E2 : ndarray
            Interpolated Young's moduli for 2D elements and bars
        V1, V2 : ndarray
            Interpolated volumes for 2D elements and bars
        
        Returns:
        --------
        f : float
            Objective function value (compliance)
        dfdE1, dfdE2 : ndarray
            Sensitivity of f w.r.t. element/bar stiffnesses
        dfdV1, dfdV2 : ndarray
            Sensitivity of f w.r.t. element/bar volumes (zeros)
        """
        fem = self.fem
        U = fem.U  # Global displacement vector
        
        # Objective: compliance f = F^T × U
        f = np.dot(fem.F, U)
        
        # ==========================================
        # SENSITIVITY CALCULATIONS FOR 2D ELEMENTS
        # ==========================================
        # ∂f/∂E1_i = -u_i^T × k_i × u_i
        # where u_i are element DOFs, k_i is element stiffness matrix
        
        # Compute element-wise compliance contributions
        # fem.i1, fem.j1: indices for DOFs in element stiffness matrix
        # fem.k1: stiffness matrix entries
        temp = np.cumsum(-U[fem.i1] * fem.k1 * U[fem.j1])
        
        # Extract cumulative sum at end of each element
        # fem.ElemNDof: degrees of freedom per element
        temp = temp[np.cumsum(fem.ElemNDof**2) - 1]
        
        # Compute differences to get individual element sensitivities
        dfdE1 = np.append(temp[0], temp[1:len(temp)] - temp[0:-1])
        
        # Volume sensitivity is zero (objective independent of volume)
        dfdV1 = np.zeros(np.size(V1))
        
        # ==========================================
        # SENSITIVITY CALCULATIONS FOR BARS (1D)
        # ==========================================
        # Similar process for bar elements
        temp = np.cumsum(-U[fem.i2] * fem.k2 * U[fem.j2])
        
        # Each bar has 16 stiffness entries (2 nodes × 2 DOF × 2 × 2)
        temp = temp[np.cumsum(np.ones(fem.NBars, dtype=int) * 16) - 1]
        
        dfdE2 = np.append(temp[0], temp[1:len(temp)] - temp[0:-1])
        dfdV2 = np.zeros(np.size(V2))

        return f, dfdE1, dfdV1, dfdE2, dfdV2

    def ConstraintFnc(self, E1, E2, V1, V2):
        """
        Compute volume constraint and its sensitivities
        
        Constraint: Total volume ≤ target volume
        -------------------------------------------
        g = (V_used / V_available) - VolFrac ≤ 0
        
        where:
        V_used = Σ(A_elem × ρ_1,i) + Σ(L_bar × ρ_2,j)
        V_available = Σ(A_elem) × he (total available volume)
        
        For hybrid structures:
        ----------------------
        g = [Σ(A_elem × V1) + Σ(L_bar × V2)] / Σ(A_elem) - VolFrac
        
        At optimum: g = 0 (constraint is active)
        
        Sensitivities:
        --------------
        For 2D elements: ∂g/∂V1_i = A_i / Σ(A_elem)
        For bars: ∂g/∂V2_j = L_j / Σ(A_elem)
        For stiffness: ∂g/∂E = 0 (constraint volume-based only)
        
        Parameters:
        -----------
        E1, E2 : ndarray
            Interpolated Young's moduli (not used in volume constraint)
        V1, V2 : ndarray
            Interpolated volumes for 2D elements and bars
        
        Returns:
        --------
        g : float
            Constraint value (should be ≤ 0, ideally ≈ 0 at optimum)
        dgdE1, dgdE2 : ndarray
            Sensitivity of g w.r.t. stiffnesses (zeros for volume constraint)
        dgdV1, dgdV2 : ndarray
            Sensitivity of g w.r.t. volumes
        """
        fem = self.fem
        
        # Constraint equation:
        # g = [Σ(A_elem × V1) + Σ(L_bar × V2)] / Σ(A_elem) - VolFrac
        g = (sum(fem.ElemArea * V1) + sum(fem.LenBars * V2)) / sum(fem.ElemArea) - self.VolFrac
        
        # Sensitivities for 2D elements
        dgdE1 = np.zeros(np.size(E1))  # ∂g/∂E1 = 0 (stiffness doesn't affect volume)
        dgdV1 = fem.ElemArea / sum(fem.ElemArea)  # ∂g/∂V1_i = A_i / Σ(A_elem)

        # Sensitivities for bars
        dgdE2 = np.zeros(np.size(E2))  # ∂g/∂E2 = 0
        dgdV2 = fem.LenBars / sum(fem.ElemArea)  # ∂g/∂V2_j = L_j / Σ(A_elem)

        return g, dgdE1, dgdV1, dgdV2, dgdE2

    def UpdateScheme(self, g, dfdz1, dgdz1, z1, dfdz2, dgdz2, z2):
        """
        Update design variables using Optimality Criteria (OC) method
        
        OC Method Overview:
        -------------------
        Based on Karush-Kuhn-Tucker (KKT) optimality conditions:
        
        ∂L/∂ρ_i = ∂f/∂ρ_i + λ × ∂g/∂ρ_i = 0
        
        where:
        - L = Lagrangian function
        - λ = Lagrange multiplier (weight of constraint)
        - ρ_i = density of element i
        
        This leads to update rule:
        ρ_new = ρ_old × B^η
        
        where:
        B = -[∂f/∂ρ / (λ × ∂g/∂ρ)]
        η = damping parameter (OCEta)
        
        Additional constraints:
        - ρ_min ≤ ρ_new ≤ ρ_max (density bounds)
        - |ρ_new - ρ_old| ≤ move (move limit)
        
        Lagrange Multiplier:
        --------------------
        Found by bisection to satisfy constraint g ≈ 0
        - If updated densities violate constraint (g > 0): increase λ
        - If constraint satisfied with margin (g < 0): decrease λ
        
        Parameters:
        -----------
        g : float
            Constraint value (should approach 0)
        dfdz1, dfdz2 : ndarray
            Objective sensitivities for 2D elements and bars
        dgdz1, dgdz2 : ndarray
            Constraint sensitivities for 2D elements and bars
        z1, z2 : ndarray
            Current densities for 2D elements and bars
        
        Returns:
        --------
        z1, z2 : ndarray
            Updated densities
        Change : float
            Maximum relative density change: max(|ρ_new - ρ_old|) / (ρ_max - ρ_min)
        """
        zMin = self.zMin  # Minimum density
        zMax = self.zMax  # Maximum density
        move = self.OCMove * (zMax - zMin)  # Absolute move limit
        eta = self.OCEta   # Damping parameter η
        
        # Combine 2D and bar variables
        dfdz = np.append(dfdz1, dfdz2)  # Combined objective sensitivities
        dgdz = np.append(dgdz1, dgdz2)  # Combined constraint sensitivities
        z0 = np.append(z1, z2)          # Combined current densities
        
        # ==========================================
        # BISECTION SEARCH FOR LAGRANGE MULTIPLIER
        # ==========================================
        l1 = 0      # Lower bound for λ
        l2 = 1e6    # Upper bound for λ
        
        # Iterate until λ converges (tolerance 1e-4)
        while l2 - l1 > 1e-4:
            lmid = 0.5 * (l1 + l2)  # Midpoint
            
            # OC update formula:
            # B_i = -[∂f/∂ρ_i / (λ × ∂g/∂ρ_i)]
            B = -(dfdz / dgdz) / lmid
            
            # Apply damping: ρ_candidate = ρ_min + (ρ_old - ρ_min) × B^η
            zCnd = zMin + (z0 - zMin) * (B**eta)
            
            # Apply move limits and density bounds:
            # ρ_new = max(max(min(min(ρ_cand, ρ_old + move), ρ_max), ρ_old - move), ρ_min)
            zNew = np.maximum(
                np.maximum(
                    np.minimum(
                        np.minimum(zCnd, z0 + move),  # Upper move limit
                        zMax                           # Upper density bound
                    ),
                    z0 - move                          # Lower move limit
                ),
                zMin                                   # Lower density bound
            )
            
            # Check constraint with updated densities
            # g_new ≈ g_old + ∂g/∂ρ × Δρ (first-order approximation)
            if (g + (dgdz @ (zNew - z0)) > 0):
                l1 = lmid  # Constraint violated → increase λ (more restrictive)
            else:
                l2 = lmid  # Constraint satisfied → decrease λ (less restrictive)
        
        # Compute convergence metric
        Change = max(abs(zNew - z0)) / (zMax - zMin)
        
        # Split back into 2D elements and bars
        z1 = zNew[0:self.fem.NElem]
        z2 = zNew[self.fem.NElem:len(zNew)]

        return z1, z2, Change

    def polyPlot(self, tol=0.001):
        """
        Visualize optimization results
        
        Creates a two-panel plot showing:
        - Left panel: Optimized structure with density distribution
        - Right panel: Colorbar for density scale
        
        Visualization:
        --------------
        - 2D elements: Grayscale (white = full density, black = void)
        - Bars: Color-coded (blue to red) with width proportional to density
        
        Parameters:
        -----------
        tol : float, default=0.001
            Density threshold for visualization (elements below this may be filtered)
        
        Displays:
        ---------
        Matplotlib figure with optimized topology
        """
        fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
        BiDimensionalElements = self.fem.BiDimensionalElements
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax[0])

        num_polygons = self.fem.NElem
        
        # Plot 2D elements with grayscale based on density
        # c = 1 - V1: white = full material (V1=1), black = void (V1=0)
        c = 1 - self.V1
        c[c < 0] = 0  # Clamp negative values
        
        for i in range(num_polygons):
            # Create polygon with grayscale color
            polygon = Polygon(self.fem.Node[BiDimensionalElements[i].eNode], 
                            color=[c[i], c[i], c[i]])
            ax[0].add_patch(polygon)
        ax[0].autoscale()

        # Plot bars with color and width based on density
        Bars = self.fem.Bars
        c = self.V2 / max(self.V2)  # Normalize to [0, 1]
        
        for i in range(self.fem.NBars):
            if self.V2[i]>tol:
                line = Line2D([self.fem.Node[Bars[i].bNode[0], 0], self.fem.Node[Bars[i].bNode[1], 0]], [self.fem.Node[Bars[i].bNode[0], 1], self.fem.Node[Bars[i].bNode[1], 1]],
                              color=[c[i],0,1-c[i]],
                              linewidth=4*np.sqrt(c[i]))
                ax[0].add_line(line)

        ax[0].set_aspect('equal')
        ax[0].axis('off')
        
        # ==========================================
        # COLORBAR FOR BAR DENSITIES
        # ==========================================
        # Create custom colormap: blue (low density) → red (high density)
        x = np.linspace(0, 1, 256)
        newcolormap = np.column_stack((x, np.zeros(len(x)), 1 - x, np.ones(len(x))))
        newcolormap = ListedColormap(newcolormap)
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])

    def save_result(self):
        """
        Save optimization results to ResultPolyTruss object
        
        Returns:
        --------
        ResultPolyTruss
            Object containing:
            - Mesher: Original mesh information
            - V1, V2: Final volumes for 2D elements and bars
            - z1, z2: Final densities for 2D elements and bars
        """
        return ResultPolyTruss(self.fem.Mesher, self.V1, self.V2, self.z1, self.z2)


# ========================================
# RESULT STORAGE AND VISUALIZATION
# ========================================

class ResultPolyTruss:
    """
    Container for hybrid topology optimization results
    
    Stores the final state of the optimization including:
    - Mesh geometry
    - Optimized densities and volumes
    
    Attributes:
    -----------
    Mesher : Mesh object
        Original mesh with nodes, elements, bars
    V1 : ndarray
        Final interpolated volumes for 2D elements
    V2 : ndarray
        Final interpolated volumes for bars
    z1 : ndarray
        Final pseudo-densities for 2D elements
    z2 : ndarray
        Final pseudo-densities for bars
    """
    
    def __init__(self, Mesher, V1, V2, z1, z2):
        self.Mesher = Mesher  # Mesh object
        self.V1 = V1          # 2D element volumes
        self.V2 = V2          # Bar volumes
        self.z1 = z1          # 2D element densities
        self.z2 = z2          # Bar densities


def plotResult(Result, tol=0.001):
    """
    Plot saved optimization results
    
    Visualizes the optimized topology from a ResultPolyTruss object.
    Similar to polyPlot() but works with saved results.
    
    Parameters:
    -----------
    Result : ResultPolyTruss
        Optimization result object
    tol : float, default=0.001
        Density threshold for filtering (not currently used)
    
    Displays:
    ---------
    Matplotlib figure showing:
    - 2D elements in grayscale (density visualization)
    - Bars in color with variable width (density visualization)
    - Colorbar indicating density scale
    """
    fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
    BiDimensionalElements = Result.Mesher.Element
    num_polygons = len(Result.Mesher.Element)
    
    # Plot 2D elements
    c = 1 - Result.V1  # Grayscale: 0=black (void), 1=white (material)
    c[c < 0] = 0       # Clamp negative values
    
    for i in range(num_polygons):
        polygon = Polygon(Result.Mesher.Node[BiDimensionalElements[i].eNode], 
                        color=[c[i], c[i], c[i]])
        ax[0].add_patch(polygon)
    ax[0].autoscale()

    # Plot bars
    Bars = Result.Mesher.Bars
    c = Result.V2 / max(Result.V2)  # Normalize densities
    
    for i in range(len(Result.Mesher.Bars)):
        if Result.V2[i] > tol:
            line = Line2D([Result.Mesher.Node[Bars[i].bNode[0], 0], Result.Mesher.Node[Bars[i].bNode[1], 0]],
                          [Result.Mesher.Node[Bars[i].bNode[0], 1], Result.Mesher.Node[Bars[i].bNode[1], 1]],
                          color=[c[i], 0, 1 - c[i]],
                          linewidth=np.log(1000 ** c[i]))
            ax[0].add_line(line)

    ax[0].set_aspect('equal')
    ax[0].axis('off')
    # Color bar
    x = np.linspace(0, 1, 256)
    newcolormap = np.column_stack((x, np.zeros(len(x)), 1 - x, np.ones(len(x))))
    newcolormap = ListedColormap(newcolormap)
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])















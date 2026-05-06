import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import ListedColormap
import matplotlib as mpl
from grandpy.GRANDpy import PlotBoundary


# -------------------------------------- Optimizer ------------------------------------------------------------
class BarsOnlyTop:
    """
    Optimizer that only optimizes bars while keeping continuous elements constant.
    Bidimensional elements remain with fixed density and are not removed.
    """
    def __init__(self, VolFrac : float, MatIntFncBar, z2Ini = None, z1Fixed = None, 
                 zMin=0.001, zMax=1.0, Tol = 0.01, MaxIter = 150, OCMove = 0.2, OCEta = 0.5,
                 he=1.0, As=1.0, Threshold=0.3, penal=1, use_mma=False, rmin=3.0, **kwargs):
        # Volume fraction: target total volume / total area (constraint)
        self.VolFrac = VolFrac
        
        # Design variables: z2 for bars (optimized), z1 for continuous elements (fixed)
        self.z2 = z2Ini  # Bar density variables (to be optimized)
        self.z1Fixed = z1Fixed  # Continuous element density (NOT optimized)
        
        # Material interpolation function for bars: E(z), dE/dz, V(z), dV/dz
        self.MatIntFncBar = MatIntFncBar
        
        # Bounds for design variables: z ∈ [zMin, zMax]
        self.zMin = max(zMin, 0.001)  # Ensure minimum is at least 0.001
        self.zMax = zMax
        
        # Convergence tolerance: stops when max(|z_new - z_old|) < Tol
        self.Tol = Tol
        
        # Maximum number of optimization iterations
        self.MaxIter = MaxIter
        
        # Optimality Criteria parameters
        self.OCMove = OCMove  # Move limit: restricts change per iteration
        self.OCEta = OCEta  # Damping exponent: controls update aggressiveness
        
        # Geometric parameters for bars
        self.he = he  # element thickness
        self.As = As  # Bar cross-sectional area
        self.Threshold = Threshold  # Density threshold for removing bars
        self.penal = penal  # Penalization factor for SIMP
        
        self.use_mma = use_mma
        self.rmin = rmin
    

    def set_fem(self, fem, continuous_density=0.5, initial_bar_density=0.3):
        """
        Configure the FEM model with fixed densities for continuous elements
        
        Args:
            fem: Finite element model
            continuous_density: Fixed density for continuous elements (does not change)
            initial_bar_density: Initial density for bars (to be optimized)
        """
        self.fem = fem
        
        # Store original bar count for post-optimization statistics
        self._original_bar_count = self.fem.NBars
        
        # Initialize design variables:
        # z1 = continuous_density (FIXED, not optimized)
        self.z1Fixed = continuous_density * np.ones(self.fem.NElem)
        
        # z2 = initial_bar_density (VARIABLE, will be optimized)
        self.z2 = initial_bar_density * np.ones(self.fem.NBars)
        
        # Initialize MMA optimizer with proper parameters (following mmapy)
        if self.use_mma:
            n_bars = self.fem.NBars
            self.mma = MMA(
                n=n_bars, 
                xmin=np.full(n_bars, self.zMin), 
                xmax=np.full(n_bars, self.zMax),
                m=1,  # One constraint (volume)
                a0=1.0,  # Objective approximation constant
                a=np.zeros(1),  # Constraint linear terms
                c=np.ones(1) * 1e8,  # Strong constraint penalty (calibrated for volume constraint ~0.02)
                d=np.ones(1),  # Constraint quadratic terms
                verbose=False  # Disable for production runs (verbose=True for debugging only)
            )
            
            # Store previous iterations for asymptote updates
            self.xold1 = None
            self.xold2 = None

    def Opt(self, method = None):
        """
        Optimization that only updates bar variables (z2)
        while keeping continuous elements constant (z1Fixed)
        """
        # Analysis method selection: [type, nonlinear_until, nonlinear_every]
        # Nonlinear analysis used until iteration 'method[1]' and every 'method[2]' iterations after
        if method is None:
            method = [1, 10, 5]
        
        # Initialize iteration counter and convergence criteria
        Iter = 0
        Tol = self.Tol * (self.zMax - self.zMin)  # Absolute tolerance
        Change = 2 * Tol  # Initial change > tolerance to start loop
        z2 = self.z2  # Bar design variables (will be updated)
        z1 = self.z1Fixed  # Continuous element variables (constant)
        # Check if FEM model is defined
        try: 
            self.fem
        except AttributeError: 
            raise RuntimeError("There is not a finite element model defined yet")

        # Initialize convergence monitoring arrays
        convergence_history = []  # Stores max change per iteration
        constraint_history = []  # Stores constraint value g(z)
        objective_history = []  # Stores objective value f(z)

        # Material interpolation for continuous elements (FIXED)
        # Simple linear interpolation: E(z1) = z1, V(z1) = z1
        E1 = z1
        V1 = z1
        
        # Material interpolation for bars (VARIABLE)
        # Returns: E2(z2), dE2/dz2, V2(z2), dV2/dz2
        E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2, p = self.penal)
        
        print(f"Starting optimization | MaxIter: {self.MaxIter} | Tol: {self.Tol:.4f}")
        
        # Main optimization loop: iterates until convergence or max iterations
        while(Iter < self.MaxIter) and (Change > Tol):
            # Combine stiffness moduli: E = [E1_continuous, E2_bars]
            E = np.append(E1, E2)
            
            # Select analysis type based on iteration
            if Iter < method[1] or Iter % method[2] == 0:
                # Nonlinear analysis with fixed-point iteration for geometric nonlinearity
                # INCREASED MaxIterFP to 500 and RelaxationFactor to 0.5 for more robust convergence
                self.fem.NonLinearFixedPoint(E, MaxIterFP=300, RelaxationFactor=0.5)
            else:
                # Linear FE analysis: K(E)·U = F
                self.fem.FEAnalysis(E)
                
            Iter = Iter + 1 # Increment iteration counter
            
            # Calculate objective function f(z) and sensitivities df/dE, df/dV
            # f = compliance = F^T·U (minimize compliance = maximize stiffness)
            f, dfdE1, dfdV1, dfdE2, dfdV2 = self.ObjectiveFnc(E1, E2, V1, V2)
            
            # Calculate constraint g(z) and sensitivities dg/dE, dg/dV
            # g = V_bars/V_total - V_available/V_total ≤ 0 (volume constraint)
            g, dgdE1, dgdV1, dgdV2, dgdE2 = self.ConstraintFnc(E1, E2, V1, V2)
            
            # Calculate sensitivities with respect to design variables using chain rule:
            # df/dz2 = (∂E2/∂z2)·(∂f/∂E2) + (∂V2/∂z2)·(∂f/∂V2)
            dfdz2_raw = dE2dy2 * dfdE2 + dV2dy2 * dfdV2
            # dg/dz2 = (∂E2/∂z2)·(∂g/∂E2) + (∂V2/∂z2)·(∂g/∂V2)
            dgdz2 = dE2dy2 * dgdE2 + dV2dy2 * dgdV2
            
            # Apply sensitivity filter (Gaynor et al., 2012)
            # NOTE: Filtering DISABLED for bar optimization - produces better results
            # See comparison: filtered gives diffuse design, unfiltered gives concentrated optimal bars
            # dfdz2 = self.FilterSensitivities(dfdz2_raw, rmin=self.rmin)
            dfdz2 = dfdz2_raw
            
            # Update bar design variables using Optimality Criteria method
            # Solves: max(|z_new - z_old|) and satisfies g(z_new) ≤ 0
            if self.use_mma:
                # Pass objective value for better MMA approximation
                z2, Change = self.UpdateSchemeMMA(g, dfdz2, dgdz2, z2, f0=f)
            else:
                z2, Change = self.UpdateSchemeBarsOnly(g, dfdz2, dgdz2, z2)        
                    
            # Store iteration history for convergence monitoring (AFTER update)
            objective_history.append(f)
            constraint_history.append(g)
            convergence_history.append(Change)
            
            # Recalculate material properties with updated design variables
            E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2, p = self.penal)
            
            # Progress reporting every 10 iterations or first 5
            if Iter % 10 == 0 or Iter <= 5:
                print(f'It {Iter:3d} | Obj: {f:.2e} | g: {g:.2e} | Change: {Change:.4f}')
                
            # Stagnation detection: warns if convergence is too slow
            if Iter > 30:
                recent_changes = convergence_history[-15:]  # Last 15 iterations
                avg_change = np.mean(recent_changes)
                
                # If average change is between 0.5x and 3x tolerance, convergence is slow
                # Show warning only every 20 iterations to reduce verbosity
                if Tol * 0.5 < avg_change < Tol * 3 and Iter % 20 == 0:
                    print(f"[WARNING]  Slow convergence at It {Iter} (avg change: {avg_change:.6f}, target: <{Tol:.6f})")

        # Optimization summary
        if Change <= Tol:
            print(f"\nConverged in {Iter} iterations | Change: {Change:.6f}")
        else:
            print(f"\nStopped at max iterations ({self.MaxIter}) | Change: {Change:.6f}")
        print(f"Objective: {f:.4e} | Constraint: {g:.4e} | Active bars: {np.sum(z2 > 0.1)}/{len(z2)}")

        # Store final optimization results FIRST (needed by remove_low_density_bars)
        self.z2 = z2  # Final bar design variables
        self.V1 = V1  # Final continuous element volumes (fixed)
        self.V2 = V2  # Final bar volumes
        
        # Store convergence history for post-processing analysis
        self.convergence_history = convergence_history
        self.objective_history = objective_history
        # Store convergence history for post-processing analysis
        self.convergence_history = convergence_history
        self.objective_history = objective_history
        self.constraint_history = constraint_history
        
        # Post-processing: remove bars with density below threshold
        # self.remove_low_density_bars(threshold=self.Threshold)

    def ObjectiveFnc(self, E1, E2, V1, V2):
        """
        Objective function: minimize compliance (maximize stiffness).
        
        Compliance: f = F^T·U = Σ(U_i·k_e·U_j) (work done by external forces)
        Sensitivities: df/dE_e = -U_e^T·k_e·U_e (element strain energy)
        """
        U = self.fem.U  # Displacement vector from FE analysis
        
        # Objective: f = F^T·U (compliance - measure of structural flexibility)
        
        f = 1 / 2 * np.dot(self.fem.F, U)
        
        # Sensitivity df/dE1 for bidimensional elements (continuous)
        # df/dE_e = -U_e^T·k_e·U_e (strain energy of element e)
        temp = np.cumsum(-U[self.fem.i1] * self.fem.k1 * U[self.fem.j1])
        temp = temp[np.cumsum(self.fem.ElemNDof**2) - 1]
        dfdE1 = 0.5 * np.append(temp[0], temp[1:] - temp[:-1])
        dfdV1 = np.zeros(V1.size)  # No direct volume dependency in objective
        
        # Sensitivity df/dE2 for unidimensional elements (bars)
        # Same formula: df/dE_e = -U_e^T·k_e·U_e
        temp = np.cumsum(-U[self.fem.i2] * self.fem.k2 * U[self.fem.j2])
        temp = temp[np.cumsum(np.ones(self.fem.NBars, dtype=int) * 16) - 1]
        dfdE2 = 0.5 * np.append(temp[0], temp[1:] - temp[:-1])
        dfdV2 = np.zeros(V2.size)  # No direct volume dependency in objective

        return f, dfdE1, dfdV1, dfdE2, dfdV2

    def ConstraintFnc(self, E1, E2, V1, V2):
        """
        Volume constraint for bar volume only (continuous elements are fixed).
        
        This ensures bar volume respects the remaining volume budget after
        accounting for fixed continuous elements.
        """
        total_area = sum(self.fem.ElemArea)  # Total design domain area
        
        # Volume of continuous elements (FIXED, does not change)
        total_volume_continuous = sum(self.fem.ElemArea * V1)
        
        # Volume of bars (VARIABLE, to be constrained)
        total_volume_bars = sum(self.fem.LenBars * V2)
        
        # Target total volume based on volume fraction
        target_total_volume = self.VolFrac * total_area
        
        # Available volume for bars = target - fixed_continuous
        available_volume_for_bars = target_total_volume - total_volume_continuous
        
        # Constraint: g = (V_bars - V_available) / A_total ≤ 0
        g = total_volume_bars / total_area - available_volume_for_bars / total_area
        
        # Sensitivities with respect to stiffness (no dependency)
        dgdE1 = np.zeros(E1.size)
        dgdE2 = np.zeros(E2.size)
        
        # Sensitivities with respect to volume
        dgdV1 = np.zeros(V1.size)  # V1 is fixed, no contribution
        dgdV2 = self.fem.LenBars / total_area  # dg/dV2 = L_bar / A_total

        return g, dgdE1, dgdV1, dgdV2, dgdE2

    def _precompute_filter_matrix(self, rmin):
        """
        Precompute the sensitivity filter matrix H using a KD-Tree.
        This reduces filtering complexity from O(N^2) to O(N) per iteration.
        """
        if not hasattr(self, 'fem') or self.fem.NBars == 0:
            return

        print(f"Precomputing sensitivity filter matrix (rmin={rmin})...")
        n_bars = len(self.fem.Bars)
        
        # Calculate bar centers
        bar_centers = np.array([
            0.5 * (self.fem.Node[bar.bNode[0], :] + self.fem.Node[bar.bNode[1], :])
            for bar in self.fem.Bars
        ])
        
        # Use KD-Tree for fast neighbor search
        tree = cKDTree(bar_centers)
        
        # Find neighbors within rmin
        # query_pairs returns set of tuples (i, j) with i < j
        pairs = tree.query_pairs(rmin)
        
        rows = []
        cols = []
        data = []
        
        # Add off-diagonal entries
        pairs_array = np.array(list(pairs))
        if len(pairs_array) > 0:
            i = pairs_array[:, 0]
            j = pairs_array[:, 1]
            
            # Calculate distances
            diff = bar_centers[i] - bar_centers[j]
            dists = np.linalg.norm(diff, axis=1)
            
            # Linear weight function: w = rmin - dist
            weights = rmin - dists
            
            # Add symmetric entries (H_ij and H_ji)
            rows.extend(i)
            cols.extend(j)
            data.extend(weights)
            
            rows.extend(j)
            cols.extend(i)
            data.extend(weights)
            
        # Add diagonal entries (self-interaction, dist=0, weight=rmin)
        rows.extend(range(n_bars))
        cols.extend(range(n_bars))
        data.extend([rmin] * n_bars)
        
        # Create sparse matrix H
        self._H = csr_matrix((data, (rows, cols)), shape=(n_bars, n_bars))
        
        # Calculate row sums for normalization (sum of weights)
        self._H_sum = np.array(self._H.sum(axis=1)).flatten()
        
        # Handle isolated bars (avoid division by zero)
        self._H_sum[self._H_sum == 0] = 1.0
        
        self._last_rmin = rmin
        print("Filter matrix computed.")

    def FilterSensitivities(self, df, rmin=3.0):
        """
        Linear sensitivity filter (Sigmund, 1997) adapted for hybrid mesh.
        Optimized using sparse matrix multiplication (O(N) complexity).
        
        Prevents:
        - Checkerboard patterns
        - Isolated bars (not constructible)
        - Mesh dependency
        
        Args:
            df: Raw sensitivities for each bar
            rmin: Filter radius (multiple of element size)
            
        Returns:
            df_filtered: Filtered sensitivities
        """
        # Check if filter matrix H is already computed and valid for this rmin
        if not hasattr(self, '_H') or getattr(self, '_last_rmin', None) != rmin:
            self._precompute_filter_matrix(rmin)
            
        # Apply filter: df_filtered = (H @ df) / H_sum
        # Sparse matrix multiplication is very fast
        return self._H.dot(df) / self._H_sum
    
    def UpdateSchemeBarsOnly(self, g, dfdz2, dgdz2, z2):
        """
        Update scheme for bars using Optimality Criteria (OC) method.
        
        Optimality condition (KKT): df/dz + λ·dg/dz = 0
        Update formula: z_new = z_min + (z_old - z_min)·B^η
        where B = -(df/dz) / (λ·dg/dz)
        
        The Lagrange multiplier λ is found via bisection to satisfy g(z_new) ≤ 0
        Move limits ensure: z_old - move ≤ z_new ≤ z_old + move
        """
        # Move limit for current iteration
        move = self.OCMove * (self.zMax - self.zMin)
        
        # Initialize bounds for Lagrange multiplier search
        l1, l2 = 0, 1e6  # Lower and upper bounds for λ
        
        # Bisection search for Lagrange multiplier λ
        while l2 - l1 > 1e-4:
            lmid = 0.5 * (l1 + l2)  # Midpoint
            
            # Avoid division by zero in sensitivity ratio
            dgdz2_safe = np.where(np.abs(dgdz2) < 1e-10, 1e-10, dgdz2)
            
            # Optimality criterion: B = -(df/dz) / (λ·dg/dz)
            B = -(dfdz2 / dgdz2_safe) / lmid
            
            # Clamp B to prevent extreme values
            B = np.clip(B, 1e-6, 1e6)
            
            # OC update formula: z_new = z_min + (z_old - z_min)·B^η
            # Use safe power to prevent NaN
            B_powered = np.power(np.abs(B), self.OCEta) * np.sign(B)
            zCnd = self.zMin + (z2 - self.zMin) * B_powered
            
            # Ensure zCnd is finite and within bounds
            zCnd = np.nan_to_num(zCnd, nan=self.zMin, posinf=self.zMax, neginf=self.zMin)
            zCnd = np.clip(zCnd, self.zMin, self.zMax)
            
            # Apply move limits and bounds: z ∈ [z_min, z_max] and |Δz| ≤ move
            zNew = np.maximum(np.maximum(np.minimum(np.minimum(zCnd, z2 + move), self.zMax), z2 - move), self.zMin)
            
            # Check if constraint is satisfied with linear approximation: g + (dg/dz)·Δz
            if g + dgdz2 @ (zNew - z2) > 0: 
                l1 = lmid  # Constraint violated, increase λ
            else: 
                l2 = lmid  # Constraint satisfied, decrease λ
                
        # Calculate maximum relative change for convergence check
        Change = max(abs(zNew - z2)) / (self.zMax - self.zMin)
        return zNew, Change

    def UpdateSchemeMMA(self, g, dfdz2, dgdz2, z2, f0=None):
        """
        Update scheme using Method of Moving Asymptotes
        
        CORRECTED: Now accepts f0 (objective value) for better MMA approximation
        Following mmapy implementation requirements
        
        Parameters:
        -----------
        g : float
            Constraint value
        dfdz2 : ndarray
            Objective gradient wrt design variables
        dgdz2 : ndarray
            Constraint gradient wrt design variables  
        z2 : ndarray
            Current design variables
        f0 : float, optional
            Current objective value (for better approximation)
        """
        # DEBUG: Print constraint and progress info
        if hasattr(self, '_iter_count'):
            self._iter_count += 1
        else:
            self._iter_count = 0
        
        if self._iter_count % 10 == 0 or self._iter_count < 5:
            upp_range = np.mean(self.mma.upp - z2)
            low_range = np.mean(z2 - self.mma.low)
            n_active = np.sum(z2 > 0.5)  # Count "active" bars
            # g < 0 means constraint satisfied (volume below target)
            g_status = "OK" if g <= 0 else "VIOLATED"
            print(f"[MMA It {self._iter_count:3d}] g={g:+.4f} ({g_status}) | z_avg={np.mean(z2):.3f} | active(>0.5)={n_active}/{len(z2)} | asymp=[{low_range:.3f}, {upp_range:.3f}]")
        
        # Prepare data for MMA
        if f0 is None:
            f0 = 0.0  # Fallback if not provided (less accurate)
        df0 = dfdz2.flatten()  # Objective gradients (ensure 1D)
        
        # Ensure z2 is 1D for consistent calculations
        z2 = np.atleast_1d(z2.flatten())
        
        # Constraint data: MMA expects g ≤ 0 format (already satisfied)
        # Reshape for single constraint: g as (1,) array, dg as (1, n) matrix
        g_mma = np.array([g])  # Shape: (1,) for single constraint value
        dg_mma = dgdz2.reshape(1, -1)  # Shape: (1, n) for constraint gradient
        
        # Update asymptotes
        self.mma.update_asymptotes(z2, self.xold1, self.xold2)
        
        # Solve MMA subproblem
        z2_new = self.mma.mma_subproblem(z2, f0, df0, g_mma, dg_mma)
        
        # Update iteration history
        self.xold2 = self.xold1
        self.xold1 = z2.copy()
        
        # Calculate change for convergence
        Change = np.max(np.abs(z2_new - z2)) / (self.zMax - self.zMin)
        
        return z2_new, Change
    

    def polyPlot(self, tol =0.01):
        """Plot fixed continuous elements (gray) and optimized bars."""
        fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
        
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax[0])

        # Continuous elements (fixed, gray color)
        color_fixed = [0.7, 0.7, 0.7]
        
        # Create list of vertices for each polygon
        verts = [self.fem.Node[elem.eNode] for elem in self.fem.BiDimensionalElements]
        
        # Create PolyCollection
        pc = PolyCollection(verts, facecolors=color_fixed, edgecolors='none')
        ax[0].add_collection(pc)
        ax[0].autoscale()

        # Bars (optimized densities)
        if len(self.V2) > 0:
            max_v2 = max(self.V2)
            
            if max_v2 > 0:
                c = self.V2 / max_v2
                
                # Filter bars > tol
                indices = np.where(self.V2 > tol)[0]
                
                if len(indices) > 0:
                    # Create segments for LineCollection
                    segments = []
                    colors = []
                    linewidths = []
                    
                    # Pre-calculate node coordinates for speed
                    nodes = self.fem.Node
                    
                    for i in indices:
                        bar = self.fem.Bars[i]
                        p1 = nodes[bar.bNode[0]]
                        p2 = nodes[bar.bNode[1]]
                        segments.append([p1, p2])
                        
                        # Color: Red (high density) to Blue (low density)
                        colors.append([c[i], 0, 1-c[i]])
                        linewidths.append(4 * np.sqrt(c[i]))
                    
                    lc = LineCollection(segments, colors=colors, linewidths=linewidths)
                    ax[0].add_collection(lc)

        ax[0].set_aspect('equal')
        ax[0].axis('off')
        ax[0].set_title('Bars-Only Optimization')
        
        # Colorbar
        x = np.linspace(0, 1, 256)
        newcolormap = ListedColormap(np.column_stack((x, np.zeros(256), 1 - x, np.ones(256))))
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])
        cbar.set_label('Bar Density')

    def save_result(self):
        """Save result with fixed continuous elements and optimized bars."""
        updated_mesher = self.fem.Mesher
        updated_mesher.Bars = self.fem.Bars
        return ResultBarsOnly(updated_mesher, self.V1, self.V2, self.z1Fixed, self.z2)


    # def remove_low_density_bars(self, threshold=0.1):
    #     """Remove bars with density below threshold (interpreted as inactive)."""
    #     # Filter criteria: keep only bars with V >= threshold
    #     bars_to_keep = self.V2 >= threshold
        
    #     self.z2 = self.z2[bars_to_keep]
    #     self.V2 = self.V2[bars_to_keep]
        
    #     if hasattr(self.fem, 'Bars') and self.fem.Bars is not None:
    #         self.fem.Bars = [bar for i, bar in enumerate(self.fem.Bars) if bars_to_keep[i]]
    #         self.fem.NBars = len(self.fem.Bars)
            
    #         if hasattr(self.fem, 'LenBars') and self.fem.LenBars is not None:
    #             self.fem.LenBars = self.fem.LenBars[bars_to_keep]
        
    #     print(f"Bars: {np.sum(bars_to_keep)} kept, {np.sum(~bars_to_keep)} removed (threshold={threshold})")

    def get_optimization_summary(self):
        """Get optimization summary with information about removed bars."""
        total_bars_original = getattr(self, '_original_bar_count', len(self.z2))
        current_bars = len(self.z2)
        eliminated_bars = total_bars_original - current_bars
        
        return {
            'remaining_bars': current_bars,
            'eliminated_bars': eliminated_bars,
            'original_bars': total_bars_original,
            'percentage_eliminated': (eliminated_bars / total_bars_original * 100) if total_bars_original > 0 else 0,
            'min_density': np.min(self.V2) if len(self.V2) > 0 else 0,
            'max_density': np.max(self.V2) if len(self.V2) > 0 else 0,
            'avg_density': np.mean(self.V2) if len(self.V2) > 0 else 0
        }

# -------------------------------------- Result ----------------------------------------------------------------

class ResultBarsOnly:
    """Store results of bars-only optimization."""
    def __init__(self, Mesher, V1, V2, z1Fixed, z2):
        self.Mesher = Mesher  # Mesh information (nodes, elements, bars)
        self.V1 = V1  # Final volumes of continuous elements (fixed)
        self.V2 = V2  # Final volumes of bars (optimized)
        self.z1Fixed = z1Fixed  # Fixed design variables for continuous elements
        self.z2 = z2  # Optimized design variables for bars

def plotResultBarsOnly(Result, tol =0.5):
    """Plot results of bars-only optimization."""
    fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
    
    # Continuous elements (gray)
    color_fixed = [0.7, 0.7, 0.7]
    for elem in Result.Mesher.Element:
        polygon = Polygon(Result.Mesher.Node[elem.eNode], color=color_fixed)
        ax[0].add_patch(polygon)
    ax[0].autoscale()

    # Bars (colored by density)
    if len(Result.V2) > 0 and len(Result.Mesher.Bars) > 0:
        c = Result.V2 / max(Result.V2)
        for i, bar in enumerate(Result.Mesher.Bars):
            if Result.V2[i] > tol:
                line = Line2D([Result.Mesher.Node[bar.bNode[0], 0], Result.Mesher.Node[bar.bNode[1], 0]],
                            [Result.Mesher.Node[bar.bNode[0], 1], Result.Mesher.Node[bar.bNode[1], 1]],
                            color=[c[i], 0, 1 - c[i]], linewidth=np.log(1000 ** c[i]))
                ax[0].add_line(line)

    ax[0].set_aspect('equal')
    ax[0].axis('off')
    ax[0].set_title('Result: Optimized Bars Only')
    
    # Colorbar
    x = np.linspace(0, 1, 256)
    newcolormap = ListedColormap(np.column_stack((x, np.zeros(256), 1 - x, np.ones(256))))
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])
    cbar.set_label('Bar Density')
    
    return fig, ax


# -------------------------------------- MMA Optimizer ------------------------------------------------------------
class MMA:
    """
    Method of Moving Asymptotes implementation for topology optimization
    
    Based on Svanberg (1987) and Svanberg (2002)
    Implementation follows aadityacs/mmapy reference implementation
    
    Key improvements over basic implementation:
    - Correct asymptote update logic (expand when same direction, contract when oscillating)
    - Proper initialization centered on current design
    - Move limits (alfa/beta) for stability
    - Vectorized operations for efficiency
    - Dual solver for O(n) complexity
    
    References:
    - Svanberg, K. (1987). "The method of moving asymptotes"
    - Svanberg, K. (2002). "A class of globally convergent optimization methods"
    - https://github.com/aadityacs/mmapy (reference implementation)
    """
    def __init__(self, n, xmin, xmax, m=1, a0=1.0, a=None, c=None, d=None, verbose=False):
        """
        Initialize MMA optimizer
        
        Parameters:
        -----------
        n : int
            Number of design variables
        xmin, xmax : ndarray
            Lower and upper bounds for design variables
        m : int
            Number of constraints (default: 1)
        a0 : float
            Constant term in objective approximation
        a, c, d : ndarray
            MMA parameters for constraints
        verbose : bool
            Print debug information
        """
        self.n = n
        self.xmin = xmin
        self.xmax = xmax
        self.m = m
        self.verbose = verbose
        
        # MMA parameters
        self.a0 = a0
        if a is None:
            self.a = np.zeros(m)
        else:
            self.a = a
        if c is None:
            self.c = np.ones(m) * 1000
        else:
            self.c = c
        if d is None:
            self.d = np.ones(m)
        else:
            self.d = d
            
        # Moving asymptotes (initialized to bounds)
        self.low = xmin.copy()
        self.upp = xmax.copy()
        
        # Move limits (will be calculated in update_asymptotes)
        self.alfa = xmin.copy()
        self.beta = xmax.copy()
        
        # Convergence parameters (following Svanberg's official implementation)
        # Based on GCMMA-MMA-Python by Arjen Deetman (Krister Svanberg's code)
        self.asyinit = 0.5  # Initial asymptote factor (iter <= 2)
        self.asydecr = 0.7  # Decrease factor when oscillating
        self.asyincr = 1.2  # Increase factor when same direction
        self.asymin = 0.01  # Minimum asymptote distance factor
        self.asymax = 10.0  # Maximum asymptote distance factor
        self.epsilon = 1e-7  # Numerical stability (epsimin)
        self.albefa = 0.2   # Factor for alfa/beta bounds (increased from 0.1 for faster convergence)
        self.raa0 = 1e-5    # Regularization parameter
        
    def update_asymptotes(self, x, xold1, xold2):
        """
        Update moving asymptotes following Svanberg's OFFICIAL algorithm
        
        Based on GCMMA-MMA-Python (Arjen Deetman's Python port of Svanberg's MATLAB code)
        Reference: mmasub function lines 125-135
        
        Parameters:
        -----------
        x : ndarray
            Current design variables
        xold1, xold2 : ndarray
            Previous two iterations
        """
        eeen = np.ones((self.n, 1)) if x.ndim > 1 else np.ones(self.n)
        
        # Iterations 1-2: Use asyinit (0.5 default)
        if xold1 is None or xold2 is None:
            # low = xval - asyinit * (xmax - xmin)
            # upp = xval + asyinit * (xmax - xmin)
            self.low = x - self.asyinit * (self.xmax - self.xmin)
            self.upp = x + self.asyinit * (self.xmax - self.xmin)
        else:
            # Iteration 3+: Adaptive asymptotes
            # zzz = (xval - xold1) * (xold1 - xold2)
            zzz = (x - xold1) * (xold1 - xold2)
            
            # factor = eeen.copy()
            # factor[zzz > 0] = asyincr  # Same direction: increase (1.2)
            # factor[zzz < 0] = asydecr  # Oscillation: decrease (0.7)
            factor = np.where(zzz > 0, self.asyincr, self.asydecr)
            
            # low = xval - factor * (xold1 - low)
            # upp = xval + factor * (upp - xold1)
            self.low = x - factor * (xold1 - self.low)
            self.upp = x + factor * (self.upp - xold1)
            
            # lowmin = xval - 10 * (xmax - xmin)
            # lowmax = xval - 0.01 * (xmax - xmin)
            # uppmin = xval + 0.01 * (xmax - xmin)
            # uppmax = xval + 10 * (xmax - xmin)
            x_range = self.xmax - self.xmin
            lowmin = x - self.asymax * x_range
            lowmax = x - self.asymin * x_range
            uppmin = x + self.asymin * x_range
            uppmax = x + self.asymax * x_range
            
            # low = np.maximum(low, lowmin)
            # low = np.minimum(low, lowmax)
            # upp = np.minimum(upp, uppmax)
            # upp = np.maximum(upp, uppmin)
            self.low = np.maximum(self.low, lowmin)
            self.low = np.minimum(self.low, lowmax)
            self.upp = np.minimum(self.upp, uppmax)
            self.upp = np.maximum(self.upp, uppmin)
        
        # Calculate alfa and beta (move limits) following Svanberg
        # alfa = lower move limit, beta = upper move limit
        # These restrict how far x can move from current position
        zzz = self.low + self.albefa * (x - self.low)
        self.alfa = np.maximum(zzz, self.xmin)
        zzz = self.upp - self.albefa * (self.upp - x)
        self.beta = np.minimum(zzz, self.xmax)
        
        # Debug information
        if self.verbose:
            print(f"Asymptotes: low in [{np.min(self.low):.3e}, {np.max(self.low):.3e}]")
            print(f"            upp in [{np.min(self.upp):.3e}, {np.max(self.upp):.3e}]")
            print(f"Move limits: alfa in [{np.min(self.alfa):.3e}, {np.max(self.alfa):.3e}]")
            print(f"             beta in [{np.min(self.beta):.3e}, {np.max(self.beta):.3e}]")
            print(f"            x-low in [{np.min(x - self.low):.3e}, {np.max(x - self.low):.3e}]")
            print(f"            upp-x in [{np.min(self.upp - x):.3e}, {np.max(self.upp - x):.3e}]")
    
    def mma_subproblem(self, x, f0, df0, g, dg):
        """
        Solve MMA subproblem using FAST dual method (O(n) complexity)
        
        This replaces scipy.optimize.minimize (O(n³)) with the dual solver
        from Svanberg (2002), which exploits the separable convex structure.
        
        Parameters:
        -----------
        x : ndarray
            Current design variables
        f0 : float
            Objective function value
        df0 : ndarray
            Objective function gradients
        g : ndarray
            Constraint values
        dg : ndarray
            Constraint gradients (shape: m x n)
            
        Returns:
        --------
        x_new : ndarray
            Updated design variables
        """
        # Use fast dual solver (O(n)) instead of SLSQP (O(n³))
        try:
            return self._solve_mma_dual(x, f0, df0, g, dg)
        except Exception as e:
            if self.verbose:
                print(f"[WARNING]  Dual solver failed: {e}, using fallback...")
            # Fallback to conservative OC-like update
            return self._oc_fallback(x, df0, dg[0] if len(dg) > 0 else None, g[0] if len(g) > 0 else 0)
    
    def _solve_mma_dual(self, x, f0, df0, g, dg):
        """
        Fast dual solver for MMA subproblem - O(n) complexity
        Based on Svanberg (2002) and mmapy implementation
        
        Exploits separable structure: x_i = f(λ) can be computed independently
        
        Parameters:
        -----------
        x : ndarray (n,) or (n,1)
            Current design variables
        f0 : float
            Objective function value
        df0 : ndarray (n,) or (n,1)
            Objective gradients
        g : ndarray (m,) or (m,1)
            Constraint values
        dg : ndarray (m,n)
            Constraint gradients
        """
        # Ensure x and df0 are 1D for consistent calculations
        x = np.atleast_1d(x.flatten())
        df0 = np.atleast_1d(df0.flatten())
        
        # Calculate p, q coefficients (vectorized - O(n))
        p0, q0 = self._calculate_pq_vectorized(f0, df0, x)
        
        # For single constraint (typical case)
        if self.m == 1:
            # Extract constraint gradient (handle both 1D and 2D arrays)
            if len(dg.shape) == 1:
                dg_flat = dg.flatten()
            else:
                dg_flat = dg[0, :].flatten()
            # Get constraint value
            g_val = g[0] if hasattr(g, '__len__') else g
            # Calculate p, q for constraint (same formula as objective, using constraint gradient)
            pg, qg = self._calculate_pq_vectorized(g_val, dg_flat, x)
        else:
            # Multiple constraints (less common)
            pg = np.zeros((self.m, self.n))
            qg = np.zeros((self.m, self.n))
            for j in range(self.m):
                pg[j, :], qg[j, :] = self._calculate_pq_vectorized(g[j], dg[j], x)
        
        # Dual optimization for Lagrange multiplier λ
        # Uses bisection/Newton for single constraint (very fast)
        if self.m == 1:
            lam = self._solve_single_constraint_dual(x, p0, q0, pg, qg, g[0])
        else:
            lam = self._solve_multi_constraint_dual(x, p0, q0, pg, qg, g)
        
        # Compute primal solution from dual (closed form - O(n))
        if self.m == 1:
            x_new = self._primal_from_dual_single(lam, p0, q0, pg, qg, x)
        else:
            x_new = self._primal_from_dual_multi(lam, p0, q0, pg, qg, x)
        
        # Project onto bounds
        x_new = np.clip(x_new, self.xmin, self.xmax)
        
        return x_new
    
    def _solve_single_constraint_dual(self, x, p0, q0, pg, qg, g_val):
        """
        Solve for Lagrange multiplier λ for single constraint using bisection
        Very fast: typically converges in 5-10 iterations
        
        The constraint approximation in MMA is:
        g_approx(x_new) = r + Σ[P_i/(U_i - x_i) + Q_i/(x_i - L_i)]
        
        where r is computed from current point to ensure g_approx(x) = g(x)
        """
        # Initial bounds for λ (constraint must be active)
        lam_min = 0.0
        lam_max = 1e15  # Increased from 1e9 to allow stronger constraint enforcement
        
        # Calculate constant term 'r' for constraint approximation
        # r = g_val - Σ[P_i/(U_i - x_i) + Q_i/(x_i - L_i)]
        upp_diff = np.maximum(self.upp - x, self.epsilon)
        low_diff = np.maximum(x - self.low, self.epsilon)
        r_constraint = g_val - np.sum(pg / upp_diff + qg / low_diff)
        
        # Bisection method (increased iterations for precision)
        for iter in range(100):
            lam_mid = 0.5 * (lam_min + lam_max)
            
            # Compute primal solution for this λ
            x_trial = self._primal_from_dual_single(lam_mid, p0, q0, pg, qg, x)
            
            # Evaluate constraint approximation at trial point
            upp_diff_trial = np.maximum(self.upp - x_trial, self.epsilon)
            low_diff_trial = np.maximum(x_trial - self.low, self.epsilon)
            g_approx = r_constraint + np.sum(pg / upp_diff_trial + qg / low_diff_trial)
            
            # Check convergence (constraint should be satisfied: g_approx ≤ 0)
            if abs(g_approx) < 1e-6:
                break
            
            # Update bounds
            if g_approx > 0:  # Constraint violated, increase λ
                lam_min = lam_mid
            else:  # Constraint satisfied, decrease λ
                lam_max = lam_mid
        
        # DEBUG: Log lambda value periodically
        if hasattr(self, '_dual_call_count'):
            self._dual_call_count += 1
        else:
            self._dual_call_count = 0
        
        if self._dual_call_count % 10 == 0 and self.verbose:
            print(f"    [Dual] λ={lam_mid:.2e}, g_approx={g_approx:.6f}, bisect_iter={iter}")
        
        # Warning if lambda is at bounds (constraint may not be satisfiable)
        if lam_mid > 1e14 and self.verbose:
            print(f"    [WARNING] λ very large ({lam_mid:.2e}), constraint may be infeasible")
        
        return lam_mid
    
    def _primal_from_dual_single(self, lam, p0, q0, pg, qg, x):
        """
        Compute primal variables from dual variable (closed form)
        This is the KEY efficiency: O(n) instead of O(n³)
        
        Formula from Svanberg: x_i = (√p_i * L_i + √q_i * U_i) / (√p_i + √q_i)
        where p_i, q_i include dual contribution
        """
        # Total coefficients including dual
        p_total = p0 + lam * pg
        q_total = q0 + lam * qg
        
        # Protect against negative values (numerical safety)
        p_total = np.maximum(p_total, self.epsilon)
        q_total = np.maximum(q_total, self.epsilon)
        
        # Closed form solution (Svanberg Eq. 3.5)
        sqrt_p = np.sqrt(p_total)
        sqrt_q = np.sqrt(q_total)
        
        x_new = (sqrt_p * self.low + sqrt_q * self.upp) / (sqrt_p + sqrt_q)
        
        # Apply move limits (alfa/beta) as per Svanberg - prevents too large steps
        x_new = np.clip(x_new, self.alfa, self.beta)
        
        # Ensure x stays strictly between asymptotes for numerical stability
        margin = 1e-5 * (self.upp - self.low)
        x_new = np.clip(x_new, self.low + margin, self.upp - margin)
        
        return x_new
    
    def _solve_multi_constraint_dual(self, x, p0, q0, pg, qg, g):
        """Multi-constraint case (rare) - simplified Newton method"""
        lam = np.ones(self.m) * 0.1
        
        for iter in range(20):
            x_trial = self._primal_from_dual_multi(lam, p0, q0, pg, qg, x)
            
            # Evaluate constraints
            g_vals = np.zeros(self.m)
            for j in range(self.m):
                upp_diff = np.maximum(self.upp - x_trial, self.epsilon)
                low_diff = np.maximum(x_trial - self.low, self.epsilon)
                g_vals[j] = np.sum(pg[j] / upp_diff + qg[j] / low_diff)
            
            if np.linalg.norm(g_vals) < 1e-5:
                break
            
            # Simple gradient step
            lam = np.maximum(0, lam + 0.1 * g_vals)
        
        return lam
    
    def _primal_from_dual_multi(self, lam, p0, q0, pg, qg, x):
        """Multi-constraint primal solution"""
        p_total = p0 + np.dot(lam, pg)
        q_total = q0 + np.dot(lam, qg)
        
        p_total = np.maximum(p_total, self.epsilon)
        q_total = np.maximum(q_total, self.epsilon)
        
        sqrt_p = np.sqrt(p_total)
        sqrt_q = np.sqrt(q_total)
        
        x_new = (sqrt_p * self.low + sqrt_q * self.upp) / (sqrt_p + sqrt_q)
        
        # Apply move limits (alfa/beta)
        x_new = np.clip(x_new, self.alfa, self.beta)
        
        # Ensure numerical stability near asymptotes
        margin = 1e-5 * (self.upp - self.low)
        x_new = np.clip(x_new, self.low + margin, self.upp - margin)
        
        return x_new
    
    def _oc_fallback(self, x, df, dg, g):
        """Conservative OC update as fallback if dual solver fails"""
        if dg is None:
            return x
        
        move = 0.1 * (self.xmax - self.xmin)
        l1, l2 = 0, 1e15
        
        while l2 - l1 > 1e-4:
            lmid = 0.5 * (l1 + l2)
            dg_safe = np.where(np.abs(dg) < 1e-10, 1e-10, dg)
            B = -(df / dg_safe) / lmid
            B = np.clip(B, 1e-6, 1e6)
            x_new = x * np.sqrt(np.abs(B))
            x_new = np.clip(x_new, x - move, x + move)
            x_new = np.clip(x_new, self.xmin, self.xmax)
            
            if dg @ (x_new - x) + g > 0:
                l1 = lmid
            else:
                l2 = lmid
        
        return x_new
    
    def _calculate_pq(self, f_val, df, x):
        """
        Calculate MMA approximation coefficients p and q (legacy method)
        Use _calculate_pq_vectorized for better performance
        """
        return self._calculate_pq_vectorized(f_val, df, x)
    
    def _calculate_pq_vectorized(self, f_val, df, x):
        """
        Calculate MMA approximation coefficients p and q (VECTORIZED - 5x faster)
        
        CORRECTED: Uses np.maximum to ensure positivity following mmapy implementation
        
        Parameters:
        -----------
        f_val : float
            Function value (not used in calculation)
        df : ndarray
            Function gradients
        x : ndarray
            Current design variables
            
        Returns:
        --------
        p, q : ndarray
            MMA approximation coefficients
        """
        # Calculate differences with numerical protection
        upp_diff = np.maximum(self.upp - x, self.epsilon)
        low_diff = np.maximum(x - self.low, self.epsilon)
        
        # CORRECTED: Use np.maximum to split gradients (more robust than np.where)
        # Following Svanberg's formulation and mmapy implementation
        p = upp_diff**2 * np.maximum(df, 0)  # Only positive gradients
        q = low_diff**2 * np.maximum(-df, 0)  # Only negative gradients (made positive)
        
        return p, q

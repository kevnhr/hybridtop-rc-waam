"""
M-BESO (Modified Bi-directional Evolutionary Structural Optimization) Optimizer
for Bars-Only Hybrid Topology Optimization

Algorithm Overview:
-------------------
M-BESO is an evolutionary algorithm that:
1. Removes inefficient elements (soft-kill BESO)
2. Adds elements where needed (bi-directional)
3. Uses sensitivity filtering to avoid checkerboard patterns
4. Employs sensitivity averaging over iterations for stability
5. Gradually approaches target volume through element addition/removal

Advantages for Reinforcement Design:
------------------------------------
- Clearer 0-1 solutions (bars are either present or absent)
- More intuitive for construction (discrete member selection)
- Better convergence for truss-like structures
- No need for density thresholding post-processing
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from grandpy.GRANDpy import PlotBoundary


class BarsOnlyTopMBESO:
    """
    M-BESO optimizer for bar-only topology optimization in hybrid structures.
    
    The algorithm iteratively removes and adds bar elements based on their
    sensitivity (efficiency) until convergence to an optimal topology.
    
    Design variables: x_i ∈ {0, 1} for each bar element i
    where x_i = 1 (bar present), x_i = 0 (bar removed)
    """
    
    def __init__(self, VolFrac: float, z1Fixed=None, 
                 zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=150,
                 ER_add=0.005, ER_del=0.02, ARmax=0.05, rmin=3.0, tau=0.01, penal=3):
        """
        Initialize M-BESO optimizer.
        
        Parameters:
        -----------
        VolFrac : float
            Target volume fraction (constraint)
        z1Fixed : ndarray
            Fixed densities for continuous elements (not optimized)
        zMin : float
            Minimum density (for void elements, typically 0.001)
        zMax : float
            Maximum density (for solid elements, 1.0)
        Tol : float
            Convergence tolerance on objective change
        MaxIter : int
            Maximum number of iterations
        ER_add : float
            Evolutionary ratio for addition (0.5-1% typical)
        ER_del : float
            Evolutionary ratio for deletion (2-5% typical)
        ARmax : float
            Maximum admissible volume change ratio (5%)
            Prevents excessive changes in a single iteration
        rmin : float
            Sensitivity filter radius (multiple of element size)
            Larger → smoother topologies, smaller → more detailed
        tau : float
            Threshold for convergence check (1%)
            Algorithm stops if (C_i - C_i-5)/C_i-5 < tau for 5 consecutive iterations
        penal : float
            SIMP penalization factor for stiffness interpolation (typically 3)
        """
        # Volume fraction target
        self.VolFrac = VolFrac
        
        # Design variables
        self.z1Fixed = z1Fixed  # Continuous elements (fixed)
        self.x = None  # Bar densities (0 or 1, to be optimized)
        
        # Density bounds
        self.zMin = max(zMin, 0.001)
        self.zMax = zMax
        
        # Convergence parameters
        self.Tol = Tol  # Objective convergence tolerance
        self.MaxIter = MaxIter  # Maximum iterations
        self.tau = tau  # Volume convergence threshold
        
        # M-BESO specific parameters
        self.ER_add = ER_add # Evolutionary ratio for addition
        self.ER_del = ER_del # Evolutionary ratio for deletion
        self.ARmax = ARmax  # Maximum admissible ratio (5% typical)
        self.rmin = rmin  # Filter radius (3-5 × element size)
        
        # Material interpolation
        self.penal = penal  # SIMP penalization (p=3 standard)
        
        # History for sensitivity averaging (BESO style)
        self.alpha_old = None  # Store previous iteration sensitivities
        
    def set_fem(self, fem, continuous_density=1.0, initial_bar_density=1.0):
        """
        Configure FEM model with initial densities.
        
        Parameters:
        -----------
        fem : FiniteElementStructure
            Finite element model
        continuous_density : float
            Fixed density for continuous elements (default 1.0)
        initial_bar_density : float
            Initial density for bars (default 1.0 = all bars present)
        """
        self.fem = fem
        self.volume_continuous = np.sum(fem.ElemArea) * self.fem.he
        # Store original bar count
        self._original_bar_count = self.fem.NBars
        
        # Initialize design variables
        # z1 = continuous_density (FIXED)
        self.z1Fixed = continuous_density * np.ones(self.fem.NElem)
        
        # x = initial_bar_density (VARIABLE)
        # Start with all bars present (full design space)
        if 0 < initial_bar_density < 1:
            # Randomized initialization for M-BESO to respect the volume fraction
            # Since M-BESO forces binary 0/1, a uniform grey value < threshold would be wiped out.
            # Instead, we randomly set a fraction of bars to 1.0 to match the desired density.
            np.random.seed(42) # Fixed seed for reproducibility
            self.x = np.where(np.random.rand(self.fem.NBars) < initial_bar_density, 1.0, self.zMin)
            print(f"[M-BESO] Initialized with RANDOM distribution (density={initial_bar_density:.1%})")
        else:
            self.x = initial_bar_density * np.ones(self.fem.NBars)
        
        # Precompute bar data for M-BESO
        self.trusses = np.array([bar.bNode for bar in self.fem.Bars])
        
        # Compute bar angles
        self.truss_angles = np.zeros(self.fem.NBars)
        for i, bar in enumerate(self.fem.Bars):
            n1 = self.fem.Node[bar.bNode[0]]
            n2 = self.fem.Node[bar.bNode[1]]
            dx = n2[0] - n1[0]
            dy = n2[1] - n1[1]
            self.truss_angles[i] = np.arctan2(dy, dx)
        
    def Opt(self, method=None):
        """
        M-BESO optimization algorithm.
        
        Algorithm steps per iteration:
        1. FE Analysis: Solve K(x)·U = F
        2. Sensitivity Analysis: Calculate α_i = -∂C/∂x_i for each element
        3. Sensitivity Filtering: Smooth sensitivities to avoid checkerboard
        4. Sensitivity Averaging: Average with previous iterations for stability
        5. Volume Update: Adjust target volume V* based on ER
        6. Design Update: Add/remove elements based on sensitivity ranking
        7. Convergence Check: Stop if objective and volume stabilize
        
        Parameters:
        -----------
        method : list, optional
            FE analysis strategy [type, nonlinear_until, nonlinear_every]
            Default: [1, 10, 5]
        """
        if method is None:
            method = [1, 10, 5]
        
        # Initialize
        Iter = 0
        x = self.x.copy()  # Current design (0 or 1 for each bar)
        z1 = self.z1Fixed  # Fixed continuous elements
        
        # Check FEM model
        try:
            self.fem
        except AttributeError:
            raise RuntimeError("Finite element model not defined")
        
        # History for convergence monitoring
        objective_history = []      # Compliance values
        volume_history = []         # Volume fractions
        change_history = []         # Design changes
        
        # Target volume initialization (BESO evolutionary approach)
        # V_current = Volume_Steel
        # FIXED: Use concrete volume for proper normalization
        # This ensures V_target represents actual steel-to-concrete ratio
        V_current = np.sum(x * self.fem.LenBars * self.fem.As)
        V_target = self.VolFrac * self.volume_continuous  # Final target of the steel volume fraction
        V_iter = V_current  # Iterative target (gradually approaches V_target)

        filter_weights = self._precompute_nodal_filter_matrix(self.rmin)
        
        print("\n" + "="*60)
        print("M-BESO VOLUME VERIFICATION")
        print("="*60)
        print(f"  VolFrac (steel target): {self.VolFrac:.4f} ({self.VolFrac*100:.2f}%)")
        print(f"  volume_continuous (concrete): {self.volume_continuous:.2f} mm³")
        print(f"  V_target = VolFrac × volume_continuous = {V_target:.2f} mm³")
        print(f"  V_target as % of concrete: {V_target/self.volume_continuous*100:.2f}%")
        print(f"  Initial V_steel: {V_current:.2f} mm³ ({V_current/self.volume_continuous*100:.3f}%)")
        print(f"  Total bar length: {np.sum(self.fem.LenBars):.2f} mm")
        print(f"  Steel area per bar (As): {self.fem.As:.2f} mm²")
        print(f"  Max possible steel vol: {np.sum(self.fem.LenBars) * self.fem.As:.2f} mm³")
        print("="*60 + "\n")
        
        print("Starting M-BESO optimization")
        print(f"Parameters: ER_add={self.ER_add}, ER_del={self.ER_del}, ARmax={self.ARmax}, rmin={self.rmin}")
        print(f"Initial volume: {V_current:.3f}, Target: {V_target:.3f}")
        while Iter < self.MaxIter:
            Iter += 1
            
            # Step 1: FE Analysis
            # Material interpolation for continuous elements (fixed)
            E1 = z1  # Linear interpolation (fixed at 1.0)
            
            # Material interpolation for bars (SIMP with current design)
            E2 = self.MaterialInterpolation(x)
            
            # Combine stiffness moduli: E = [E1_continuous, E2_bars]
            E = np.append(E1, E2)
            
            # Select analysis type
            if Iter < method[1] or Iter % method[2] == 0:
                self.fem.NonLinearFixedPoint(E, MaxIterFP=300, RelaxationFactor=0.6)
            else:
                self.fem.FEAnalysis(E)
                self.fem.update_k()

            # Step 2: Objective and Sensitivity Analysis
            # Objective function: compliance (minimize), 
            # Sensitivity analysis: 
            C, alpha_raw = self.ObjectiveAndSensitivity(x)
            print(f"Iteration {Iter}: Compliance = {C:.6e}")
            objective_history.append(C)
            
            # Step 3: Sensitivity Filtering
            alpha_filtered = self.FilterSensitivities(alpha_raw, filter_weights)
            
            # ========================================
            # BESO vs M-BESO SELECTION
            # ========================================
            # Check if stress modification should be applied (M-BESO) or not (pure BESO)
            use_stress_modification = getattr(self, '_use_stress_modification', True)  # Default: M-BESO
            
            if use_stress_modification:
                # M-BESO: Modify sensitivity based on concrete stress state
                # Get the stress field of the concrete elements (2D elements)
                stress_2D_elm = np.array([elm.sigma for elm in self.fem.BiDimensionalElements])
                
                # nodal stress: filtering method
                # To smooth the stress field of the concrete, the filter method is used to obtain the stress state of each node
                # Use configurable stress filter ratio (default 1.0 = same as sensitivity filter)
                stress_filter_ratio = getattr(self, '_stress_filter_ratio', 0.35)
                rmin_stress = self.rmin * stress_filter_ratio
                stress_2D_node = self.nodal_stresses(rmin_stress, stress_2D_elm)
                
                # a. Get average stress at the center of the bar (Eq. 32)
                # Average of the bar's end nodes
                n1_indices = self.trusses[:, 0]
                n2_indices = self.trusses[:, 1]
                sigma_n1 = stress_2D_node[n1_indices] # (M, 3)
                sigma_n2 = stress_2D_node[n2_indices] # (M, 3)
                sigma_center = (sigma_n1 + sigma_n2) / 2.0  # (M, 3) [sig_x, sig_y, tau_xy]
                
                # b. Calculate normal stress in the bar's direction (Eq. 34)
                # sigma_n = 0.5(sx + sy) + 0.5(sx - sy)cos(2theta) + txy*sin(2theta)
                sx = sigma_center[:, 0]
                sy = sigma_center[:, 1]
                txy = sigma_center[:, 2]
                cos2t = np.cos(2 * self.truss_angles)
                sin2t = np.sin(2 * self.truss_angles)
                sigma_n_projected = 0.5 * (sx + sy) + 0.5 * (sx - sy) * cos2t + txy * sin2t
                
                # c. Modify sensitivity (Eq. 33)
                # Note: The paper says alpha_mod = alpha * sigma_n. 
                # If sigma_n is negative (compression), the sensitivity becomes negative 
                # and the element will be removed (BESO removes the lowest values).
                alpha_final = alpha_filtered * sigma_n_projected
                
                # DEBUG: Check ranges
                if Iter % 10 == 0:
                    print(f"  [M-BESO] It {Iter}: Alpha range [{np.min(alpha_filtered):.2e}, {np.max(alpha_filtered):.2e}]")
                    print(f"  [M-BESO] It {Iter}: Sigma_n range [{np.min(sigma_n_projected):.2e}, {np.max(sigma_n_projected):.2e}]")
                    print(f"  [M-BESO] It {Iter}: Alpha_final range [{np.min(alpha_final):.2e}, {np.max(alpha_final):.2e}]")
            else:
                # PURE BESO: Use filtered sensitivity directly (no stress modification)
                alpha_final = alpha_filtered
                
                # DEBUG: Check ranges
                if Iter % 10 == 0:
                    print(f"  [BESO] It {Iter}: Alpha range [{np.min(alpha_filtered):.2e}, {np.max(alpha_filtered):.2e}]")
            
            # Step 4: Sensitivity Averaging (improve stability)
            alpha_final = self.AverageSensitivities(alpha_final, Iter)
            
            # Step 5: Volume Update Strategy (M-BESO with separate Add/Del ratios)
            # Calculate current steel volume BEFORE update (for ER calculation)
            V_current = np.sum(x * self.fem.LenBars * self.fem.As)
            
            # Determine Evolutionary Ratios according to M-BESO formulation
            # The key insight is that ER_add and ER_del are MAXIMUM rates per iteration
            # The actual rates used should be limited by these maximum values
            
            # Use base rates from inputs
            er_add_base = self.ER_add  # Maximum addition rate (fraction of concrete volume)
            er_del_base = self.ER_del  # Maximum deletion rate (fraction of steel volume)
            
            # Calculate what we need to reach the target
            # volume_deficit > 0 means we need to ADD volume
            # volume_deficit < 0 means we need to REMOVE volume
            volume_deficit = V_target - V_current
            
            # Calculate the net change targets based on current state
            if abs(volume_deficit) < 1e-6:
                # At target: use same add/del rate for swapping only
                er_add = er_add_base
                er_del = er_del_base
            elif volume_deficit > 0:
                # Need to ADD volume: use base ER_add, reduce ER_del
                # Addition target = V_concrete × ER_add (from UpdateDesign)
                # Deletion target = V_steel × ER_del
                # For net positive growth: we want (TargetAdd - TargetDel) > 0
                # 
                # Calculate max net addition rate (using base ER_add)
                max_add_volume = self.volume_continuous * er_add_base
                max_del_volume = V_current * er_del_base
                
                # Net growth = add - del
                net_growth_needed = volume_deficit
                max_net_growth = max_add_volume - max_del_volume
                
                if net_growth_needed <= max_net_growth:
                    # Can reach target with base rates, adjust del down
                    er_add = er_add_base
                    # Find er_del such that: V_concrete*er_add - V_steel*er_del = net_growth_needed
                    # er_del = (V_concrete*er_add - net_growth_needed) / V_steel
                    if V_current > 0:
                        er_del = max(0, (self.volume_continuous * er_add_base - net_growth_needed) / V_current)
                    else:
                        er_del = 0
                else:
                    # Need more growth than max, use base rates (limited growth)
                    er_add = er_add_base
                    er_del = 0  # No deletion when aggressively adding
            else:
                # Need to REMOVE volume: use base ER_del, reduce ER_add
                net_removal_needed = -volume_deficit
                max_add_volume = self.volume_continuous * er_add_base
                max_del_volume = V_current * er_del_base
                
                max_net_removal = max_del_volume - max_add_volume
                
                if net_removal_needed <= max_net_removal:
                    # Can reach target with base rates
                    er_del = er_del_base
                    # Find er_add such that: V_steel*er_del - V_concrete*er_add = net_removal_needed
                    if self.volume_continuous > 0:
                        er_add = max(0, (V_current * er_del_base - net_removal_needed) / self.volume_continuous)
                    else:
                        er_add = 0
                else:
                    # Need more removal than max
                    er_add = 0  # No addition when aggressively removing
                    er_del = er_del_base
            
            # Step 6: Design Update (Element Addition/Removal with separate thresholds)
            x_new = self.UpdateDesign(x, alpha_final, er_add, er_del)
            
            # Calculate design change
            n_changed = np.sum(np.abs(x_new - x))  # Elements that changed state
            change_ratio = n_changed / len(x)
            change_history.append(change_ratio)
            
            # Update design
            x = x_new.copy()
            
            # Calculate volume AFTER update for history and convergence check
            V_after_update = np.sum(x * self.fem.LenBars * self.fem.As)
            volume_history.append(V_after_update)
            
            # Progress reporting
            if Iter % 10 == 0 or Iter <= 5:
                n_active = int(np.sum(x > 0.5))
                print(f'It {Iter:3d} | C: {C:.2e} | V: {V_after_update:.3f} | '
                      f'Active bars: {n_active}/{len(x)} | Changed: {n_changed}')
            
            # Step 7: Convergence Check
            converged = self.CheckConvergence(objective_history, volume_history, 
                                               V_target, Iter)
            if converged:
                print(f"\nConverged at iteration {Iter}")
                break
        
        # Finalization
        if Iter >= self.MaxIter:
            print(f"\nReached maximum iterations ({self.MaxIter})")
        
        # Store results
        self.x = x
        self.V2 = x  # For compatibility with plotting functions
        self.convergence_history = change_history
        self.objective_history = objective_history
        self.volume_history = volume_history
        
        # Summary - use final volume from history (after last update)
        V_final = volume_history[-1] if volume_history else np.sum(x * self.fem.LenBars * self.fem.As)
        n_active = int(np.sum(x > 0.5))
        print("\nOptimization complete:")
        print(f"  Final objective: {C:.4e}")
        print(f"  Final volume: {V_final:.3f} (target: {V_target:.3f})")
        print(f"  Active bars: {n_active}/{len(x)} ({n_active/len(x)*100:.1f}%)")
        
    def MaterialInterpolation(self, x):
        """
        SIMP material interpolation for bars.
        
        E(x) = E_min + x^p * (E_0 - E_min)
        
        For binary BESO: x ∈ {x_min, 1}
        where x_min is a small value to avoid singular stiffness matrix.
        
        Parameters:
        -----------
        x : ndarray
            Design variables (0 or 1 for each bar)
            
        Returns:
        --------
        E : ndarray
            Interpolated Young's moduli
        """
        x_min = self.zMin
        E = x_min + (x ** self.penal) * (1.0 - x_min)
        return E
    
    def ObjectiveAndSensitivity(self, x):
        """
        Calculate objective function (compliance) and sensitivity.
        
        Objective: C = F^T · U (compliance)
        Sensitivity: α_i = -∂C/∂x_i for each element
        
        Higher α_i means element is MORE efficient (should be kept)
        Lower α_i means element is LESS efficient (can be removed)
        
        Parameters:
        -----------
        x : ndarray
            Current design variables
            
        Returns:
        --------
        C : float
            Compliance (objective value)
        alpha : ndarray
            Sensitivities (element efficiencies - higher is better)
        """
        U = self.fem.U  # Global displacement vector
        
        # Objective: C = 0.5 * F^T · U
        C = 0.5 * np.dot(self.fem.F, U)
        
        # Calculate element strain energies (ESE)
        # ESE_i = 0.5 * u_i^T * k_i * u_i
        
        # Sensitivity: alpha_e = -dC/dx_e
        # C = sum_e (0.5 * u_e^T * (x_min + x_e^p * (1 - x_min)) * k_e_0 * u_e)
        # dC/dx_e = 0.5 * u_e^T * (p * x_e^(p-1) * (1 - x_min)) * k_e_0 * u_e
        # For BESO, we want higher alpha for elements to be kept.
        # So, we define alpha_e = -1/p * dC/dx_e
        alpha_stiffness = np.zeros(self.fem.NBars)
        
        # Calculate sensitivity using unmasked stiffness (potential energy)
        # This ensures bars in compression (BarType=0) still have sensitivity
        for i, bar in enumerate(self.fem.Bars):
            dofs = bar.eDof.flatten(order='F')
            ue = U[dofs]
            ke = bar.Ke # Unmasked stiffness
            ese = 0.5 * np.dot(ue, np.dot(ke, ue))
            
            # Sensitivity: alpha_e = -1/p * dC/dx_e
            # Formula (2):
            # If x_i = 1: alpha = 0.5 * u^T * K * u
            # If x_i = x_min: alpha = 0.5 * x_min^(p-1) * u^T * K * u
            # This is equivalent to: alpha = x_i^(p-1) * ESE
            
            alpha_stiffness[i] = (x[i] ** (self.penal - 1)) * ese

        return C, alpha_stiffness

    def nodal_stresses(self, rmin, stress_2D_elm):
        """
        Calculate the nodal stress by smoothing the stress field of the concrete
        using the filtering method
        """
        
        # Calculate centers of 2D elements
        centers = []
        for elem in self.fem.BiDimensionalElements:
            nodes = self.fem.Node[elem.eNode]
            center = np.mean(nodes, axis=0)
            centers.append(center)
        center_2D_elm = np.array(centers)

        center_2D_elm_tree = cKDTree(center_2D_elm)
        
        # stress state for each node. 
        stress_2D_node = np.zeros((self.fem.NNode, 3))
        
        # For each node, find nearby element centers and average their stresses
        for i in range(self.fem.NNode):
            node_pos = self.fem.Node[i]
            neighbor_indices = center_2D_elm_tree.query_ball_point(node_pos, rmin)
            
            # if i < 5:
            #     print(f"DEBUG: Node {i} has {len(neighbor_indices)} neighbors with rmin={rmin}")
            
            sum_weights = 0.0
            weighted_stress = np.zeros(3)
            
            for j in neighbor_indices:
                # j is index of element
                elem_center = center_2D_elm[j]
                dist = np.linalg.norm(node_pos - elem_center)
                weight = max(0.0, rmin - dist)
                
                weighted_stress += stress_2D_elm[j] * weight
                sum_weights += weight
            
            if sum_weights > 0:
                stress_2D_node[i] = weighted_stress / sum_weights
                
        return stress_2D_node
        
    def _precompute_nodal_filter_matrix(self, rmin):
        """
        Precompute the nodal sensitivity filter matrix using a KD-Tree.
        This reduces filtering complexity from O(N^2) to O(N) per iteration.
        """
        if not hasattr(self, 'fem'):
            return

        print(f"Precomputing nodal filter matrix (rmin={rmin})...")
                
        # determine the centers of the bars
        centers = 0.5 * (self.fem.Node[self.fem.bars_node1] + self.fem.Node[self.fem.bars_node2])
        # Build a KD-Tree on the bar centers for efficient neighbor lookup
        bar_center_tree = cKDTree(centers)
        
        # We will store the weights as a list of (row_idx, col_idx, value) for sparse matrix construction
        weights_data = []
        
        # Iterate over each bar's center (i)
        for i, c_i in enumerate(centers):
            # Find indices (j) of other bar centers within rmin of c_i
            # query_ball_point returns indices relative to the data used to build the tree (centers in this case)
            neighbor_indices = bar_center_tree.query_ball_point(c_i, rmin)
            
            current_bar_weights = []
            sum_weights = 0.0
            
            for j in neighbor_indices:
                # Calculate distance between center i and center j
                dist = np.linalg.norm(c_i - centers[j])
                # Linear weight based on distance
                weight = max(0.0, rmin - dist)
                current_bar_weights.append((j, weight)) # Store (neighbor_index, weight_value)
                sum_weights += weight

            # Normalize weights for the current bar i
            if sum_weights > 0: # Avoid division by zero
                for j, weight in current_bar_weights:
                    weights_data.append((i, j, weight / sum_weights))
            else: # If no neighbors or all weights are zero, assign a weight of 1 to itself (no filtering)
                weights_data.append((i, i, 1.0))

        # Create a sparse matrix from the collected weights data
        num_bars = len(centers)
        row_indices, col_indices, values = zip(*weights_data) if weights_data else ([], [], [])
        
        # Using COO format for easy construction, then convert to CSR for efficient row-wise operations
        weights_matrix = coo_matrix((values, (row_indices, col_indices)), shape=(num_bars, num_bars)).tocsr()
        
        return weights_matrix
        

    def FilterSensitivities(self, alpha, filter_weights_matrix):
        """
        Applies a precomputed filter matrix to the raw element sensitivities.
        
        Parameters:
        -----------
        alpha : ndarray
            Raw element sensitivities.
        filter_weights_matrix : scipy.sparse.csr_matrix
            A sparse matrix containing the precomputed filter weights,
            where each row corresponds to an element and its non-zero
            entries are the normalized weights of neighboring elements.
            
        Returns:
        --------
        alpha_filtered : ndarray
            Filtered sensitivities.
        """
        return filter_weights_matrix.dot(alpha)

    def AverageSensitivities(self, alpha, iteration):
        """
        Average sensitivities over iterations for stability.
        
        BESO averaging scheme (Eq. 22):
        alpha_avg = (alpha_k + alpha_{k-1} + alpha_{k-2}) / 3
        
        Parameters:
        -----------
        alpha : ndarray
            Current iteration sensitivities (alpha_k)
        iteration : int
            Current iteration number
            
        Returns:
        --------
        alpha_avg : ndarray
            Averaged sensitivities
        """
        # Store current sensitivities
        if iteration == 1:
            # First iteration: no averaging
            self.alpha_old = alpha.copy()      # alpha_{k-1} for next iter
            self.alpha_old_old = alpha.copy()  # alpha_{k-2} placeholder
            return alpha.copy()
            
        elif iteration == 2:
            # Second iteration: average current and previous
            # alpha_avg = (alpha_k + alpha_{k-1}) / 2
            alpha_prev = self.alpha_old.copy()
            
            # Update history for next iteration
            self.alpha_old_old = self.alpha_old.copy() # becomes alpha_{k-2} (which was k=1)
            self.alpha_old = alpha.copy()              # becomes alpha_{k-1} (which is k=2)
            
            return 0.5 * (alpha_prev + alpha)
            
        else:
            # Average with two previous iterations (Eq. 22)
            # alpha_avg = (alpha_k + alpha_{k-1} + alpha_{k-2}) / 3
            
            # self.alpha_old is alpha_{k-1}
            # self.alpha_old_old is alpha_{k-2}
            alpha_avg = (alpha + self.alpha_old + self.alpha_old_old) / 3.0
            
            # Update history for next iteration
            self.alpha_old_old = self.alpha_old.copy() # Shift k-1 to k-2
            self.alpha_old = alpha.copy()              # Shift k to k-1
            
            return alpha_avg
    
    def UpdateDesign(self, x, alpha, er_add, er_del):
        """
        Update design using separate addition/deletion thresholds (M-BESO).
        
        Logic:
        1. Calculate target volume to add/delete based on current steel volume.
        2. Add void elements with highest sensitivity (up to target_add).
        3. Remove solid elements with lowest sensitivity (up to target_del).
        
        Parameters:
        -----------
        x : ndarray
            Current design (0 or 1)
        alpha : ndarray
            Element sensitivities
        er_add : float
            Evolutionary ratio for addition (fraction of current volume)
        er_del : float
            Evolutionary ratio for deletion (fraction of current volume)
            
        Returns:
        --------
        x_new : ndarray
            Updated design
        """
        # Precompute bar volumes for efficiency and consistency
        bar_vols = self.fem.LenBars * self.fem.As
        
        # Calculate current steel volume directly from design variable
        # This works with continuous x values (0 to 1) for grey/intermediate states
        current_steel_vol = np.sum(x * bar_vols)
        
        # Calculate target volumes to change according to M-BESO formulation:
        # - ER_add: fraction of CONCRETE volume (reference domain) → controls absolute addition rate
        # - ER_del: fraction of CURRENT STEEL volume → controls relative removal rate
        # This ensures proper balance: adding bars proportional to domain size,
        # removing bars proportional to current steel content.
        target_vol_add = self.volume_continuous * er_add  # Based on concrete volume (domain)
        target_vol_del = current_steel_vol * er_del       # Based on current steel volume
        
        # DEBUG
        print(f"CurrentSteelVol={current_steel_vol:.2f}, ConcreteVol={self.volume_continuous:.2f}, TargetAdd={target_vol_add:.2f}, TargetDel={target_vol_del:.2f}")
        
        # Identify void and solid elements for addition/deletion
        # Use 0.5 as threshold for binary BESO (consistent with plotting)
        void_indices = np.where(x <= 0.5)[0]
        solid_indices = np.where(x > 0.5)[0]

        # Determine optimization phase
        is_growing = target_vol_add > target_vol_del
        is_shrinking = target_vol_del > target_vol_add
        
        # --- ADDITION (Void -> Solid) ---
        add_indices = []
        if len(void_indices) > 0 and target_vol_add > 0:
            # Sort void elements by sensitivity (Descending: High alpha is better)
            void_alphas = alpha[void_indices]
            # argsort gives ascending, so reverse for descending
            sorted_void_args = np.argsort(void_alphas)[::-1]
            
            vol_accum = 0.0
            for idx in sorted_void_args:
                real_idx = void_indices[idx]
                bar_vol = bar_vols[real_idx]
                
                # Add element if we haven't exceeded target
                # Force 1 if growing and nothing added yet
                if vol_accum + bar_vol <= target_vol_add or (is_growing and len(add_indices) == 0):
                    vol_accum += bar_vol
                    add_indices.append(real_idx)
                else:
                    break
        
        # --- DELETION (Solid -> Void) ---
        del_indices = []
        if len(solid_indices) > 0 and target_vol_del > 0:
            # Sort solid elements by sensitivity (Ascending: Low alpha is worse)
            solid_alphas = alpha[solid_indices]
            sorted_solid_args = np.argsort(solid_alphas)
            
            vol_accum = 0.0
            for idx in sorted_solid_args:
                real_idx = solid_indices[idx]
                bar_vol = bar_vols[real_idx]
                
                # Remove element if we haven't exceeded target
                # Force 1 if shrinking and nothing removed yet
                if vol_accum + bar_vol <= target_vol_del or (is_shrinking and len(del_indices) == 0):
                    vol_accum += bar_vol
                    del_indices.append(real_idx)
                else:
                    break
        
        # Apply changes and enforce binary state
        x_new = x.copy()
        
        # 1. Clean up "grey" values (intermediate densities)
        # Force everything to binary limits before applying changes
        x_new[void_indices] = self.zMin
        x_new[solid_indices] = 1.0
        
        # 2. Apply additions (0 -> 1)
        if add_indices:
            x_new[add_indices] = 1.0
            
        # 3. Apply deletions (1 -> 0)
        if del_indices:
            x_new[del_indices] = self.zMin
            
        # Debug info
        # print(f"DEBUG: Added {len(add_indices)} bars, Removed {len(del_indices)} bars")
        
        return x_new
    
    def CheckConvergence(self, objective_history, volume_history, V_target, Iter):
        """
        Check convergence criteria for M-BESO.
        
        M-BESO converges when BOTH conditions are met:
        1. Volume constraint satisfied: |V - V_target| / V_target < vol_tol (e.g., 2%)
        2. Objective stabilized: Using Eq. (30) from BESO paper
           |sum(C_{k-M+1:k}) - sum(C_{k-2M+1:k-M})| / sum(C_{k-M+1:k}) <= tau
        
        Additional stability check:
        3. Volume also stabilized (not oscillating around target)
        
        Parameters:
        -----------
        objective_history : list
            History of compliance values
        volume_history : list
            History of steel volumes [mm³]
        V_target : float
            Target steel volume [mm³]
        Iter : int
            Current iteration number
            
        Returns:
        --------
        converged : bool
            True if converged
        """
        # Need minimum iterations for convergence check
        M = 5  # Window size as per BESO literature
        min_iter_for_check = 2 * M + 5  # Need enough history
        
        if Iter < min_iter_for_check:
            return False
        
        # ===== Criterion 1: Volume Constraint =====
        V_current = volume_history[-1]
        if V_target > 0:
            volume_error = abs(V_current - V_target) / V_target
        else:
            volume_error = abs(V_current - V_target)
        
        # Volume tolerance: 2% of target (stricter than before)
        vol_tol = 0.02
        volume_satisfied = volume_error <= vol_tol
        
        # ===== Criterion 2: Objective Convergence (Eq. 30) =====
        # | sum(C_last_M) - sum(C_previous_M) | / sum(C_last_M) <= tau
        objective_converged = False
        convergence_metric = float('inf')
        
        if len(objective_history) >= 2 * M:
            # Sum of last M iterations: k, k-1, ..., k-M+1
            sum_current = sum(objective_history[-M:])
            
            # Sum of previous M iterations: k-M, k-M-1, ..., k-2M+1
            sum_previous = sum(objective_history[-2*M:-M])
            
            if sum_current > 1e-10:
                convergence_metric = abs(sum_current - sum_previous) / sum_current
                objective_converged = convergence_metric <= self.tau
        
        # ===== Criterion 3: Volume Stability =====
        # Check that volume is not oscillating around target
        volume_stable = False
        if len(volume_history) >= M:
            recent_volumes = volume_history[-M:]
            vol_std = np.std(recent_volumes)
            vol_mean = np.mean(recent_volumes)
            if vol_mean > 0:
                vol_cv = vol_std / vol_mean  # Coefficient of variation
                volume_stable = vol_cv < 0.02  # Less than 2% variation
            else:
                volume_stable = vol_std < 1e-6
        
        # Print convergence status every iteration after minimum
        print(f"Convergence check: VolError={volume_error:.4f} (tol={vol_tol}), "
              f"ObjMetric={convergence_metric:.6e} (tau={self.tau}), "
              f"VolStable={volume_stable}")
        
        # Converge only if ALL criteria are met
        if volume_satisfied and objective_converged and volume_stable:
            print("Converged! (All criteria met: Volume, Objective, Stability)")
            return True
        
        # Alternative: Converge if very close to target and objective stable
        # This handles cases where volume oscillates slightly around target
        if volume_error <= 0.01 and objective_converged:
            print("Converged! (Volume within 1% and objective stable)")
            return True
            
        return False
    
    def polyPlot(self, tol=0.5):
        """
        Plot optimization results.
        
        Shows:
        - Fixed continuous elements (gray)
        - Active bars (colored by presence: red = present, blue = removed)
        """
        fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax[0])
        
        # Continuous elements (fixed, gray)
        color_fixed = [0.7, 0.7, 0.7]
        for elem in self.fem.BiDimensionalElements:
            polygon = Polygon(self.fem.Node[elem.eNode], color=color_fixed)
            ax[0].add_patch(polygon)
        ax[0].autoscale()
        
        # Bars (M-BESO results: binary presence)
        if len(self.x) > 0:
            for i, bar in enumerate(self.fem.Bars):
                if self.x[i] > 0.5:  # Bar is present
                    color = [1, 0, 0]  # Red for active bars
                    linewidth = 3
                    line = Line2D([self.fem.Node[bar.bNode[0], 0], self.fem.Node[bar.bNode[1], 0]],
                                  [self.fem.Node[bar.bNode[0], 1], self.fem.Node[bar.bNode[1], 1]],
                                  color=color, linewidth=linewidth)
                    ax[0].add_line(line)
        
        ax[0].set_aspect('equal')
        ax[0].axis('off')
        ax[0].set_title('M-BESO Optimization Result')
        
        # Legend instead of continuous colorbar (binary result)
        legend_elements = [
            Line2D([0], [0], color='red', linewidth=3, label='Active bars'),
            Line2D([0], [0], color='gray', linewidth=5, label='Fixed concrete')
        ]
        ax[0].legend(handles=legend_elements, loc='upper right')
        ax[1].axis('off')
        
        return fig, ax
    
    def save_result(self):
        """Save optimization result."""
        updated_mesher = self.fem.Mesher
        updated_mesher.Bars = self.fem.Bars
        return ResultBarsMBESO(updated_mesher, self.z1Fixed, self.x)
    
    def get_optimization_summary(self):
        """Get optimization summary with M-BESO statistics."""
        n_active = int(np.sum(self.x > 0.5))
        n_total = len(self.x)
        
        return {
            'active_bars': n_active,
            'removed_bars': n_total - n_active,
            'total_bars': n_total,
            'percentage_active': (n_active / n_total * 100) if n_total > 0 else 0,
            'final_volume': np.sum(self.x) / n_total if n_total > 0 else 0,
            'algorithm': 'M-BESO'
        }


# -------------------------------------- Extended Class with Steel Target --------------------------------

class BarsOnlyTopMBESOSteelTarget(BarsOnlyTopMBESO):
    """
    M-BESO optimizer with steel volume target constraint.
    
    Extends BarsOnlyTopMBESO to handle steel-specific volume constraints
    based on structural code requirements (e.g., maximum reinforcement ratio).
    
    Optimization problem:
    ---------------------
    minimize:   C = compliance
    subject to: V_steel / V_concrete ≤ ρ_max (e.g., 2.5%)
                V_steel / V_concrete ≈ ρ_target (e.g., 2.0%)
                x_i ∈ {0, 1}
    """
    
    def __init__(self, VolFrac, SteelTargetFrac, **kwargs):
        """
        Initialize M-BESO optimizer with steel target.
        
        Parameters:
        -----------
        VolFrac : float
            Total volume fraction (inherited but not directly used)
        SteelTargetFrac : float
            Target steel fraction: V_steel / V_total
        **kwargs : dict
            Additional parameters passed to parent class
        """
        super().__init__(VolFrac, **kwargs)
        self.SteelTargetFrac = SteelTargetFrac
        
        # Override target volume to match steel target
        self.VolFrac = SteelTargetFrac
        
    def set_fem_with_steel_params(self, fem, continuous_density, initial_bar_density,
                                    steel_area, concrete_volume, beam_thickness):
        """
        Configure FEM with steel-specific parameters.
        
        Parameters:
        -----------
        fem : FiniteElementStructure
            Finite element model
        continuous_density : float
            Fixed density for concrete elements
        initial_bar_density : float
            Initial bar density
        steel_area : float
            Cross-sectional area of steel per bar [mm²]
        concrete_volume : float
            Total concrete volume [mm³]
        beam_thickness : float
            Out-of-plane thickness [mm]
        """
        # Store steel-specific parameters
        self.steel_area = steel_area
        self.concrete_volume = concrete_volume
        self.beam_thickness = beam_thickness
        
        # Calculate total possible steel volume (if all bars are present)
        total_steel_volume = np.sum(fem.LenBars) * steel_area
        
        # Calculate required fraction of bars to meet steel target
        # TargetSteelVolume = SteelTargetFrac * ConcreteVolume
        # RequiredBarFraction = TargetSteelVolume / TotalSteelVolume
        target_steel_volume = self.SteelTargetFrac * concrete_volume
        required_bar_fraction = target_steel_volume / total_steel_volume
        
        print(f"[M-BESO Config] Steel Target: {self.SteelTargetFrac:.2%}")
        print(f"[M-BESO Config] Total Possible Steel Volume: {total_steel_volume:.2e}")
        print(f"[M-BESO Config] Target Steel Volume: {target_steel_volume:.2e}")
        print(f"[M-BESO Config] Adjusted Bar Fraction Target: {required_bar_fraction:.2%}")
        
        # Update VolFrac for the optimizer
        # FIXED: Use SteelTargetFrac directly because parent class now normalizes by concrete volume
        self.VolFrac = self.SteelTargetFrac
        # self.VolFrac = required_bar_fraction
        
        # Call parent set_fem
        self.set_fem(fem, continuous_density, initial_bar_density)
        
        # IMPORTANT: Override volume_continuous with the correct 3D concrete volume
        # The parent class calculates it from 2D element areas, but we need the actual 3D volume
        # for proper ER_add calculation (target_vol_add = volume_continuous * ER_add)
        self.volume_continuous = concrete_volume
    
    def Opt(self, method=None):
        """
        M-BESO optimization with steel volume monitoring.
        
        Overrides parent to add steel volume tracking and constraint checking.
        """
        # Call parent optimization
        super().Opt(method)
        
        # Calculate final steel volume and verify constraint
        if hasattr(self, 'steel_area') and hasattr(self, 'concrete_volume'):
            n_active = int(np.sum(self.x > 0.5))
            V_steel_final = sum(self.fem.LenBars * self.x) * self.steel_area
            steel_fraction_final = V_steel_final / self.concrete_volume
            
            print("\nSteel volume verification:")
            print(f"  Target fraction: {self.SteelTargetFrac:.4f}")
            print(f"  Achieved fraction: {steel_fraction_final:.4f}")
            print(f"  Error: {abs(steel_fraction_final - self.SteelTargetFrac):.4f}")
            print(f"  Active bars: {n_active}/{len(self.x)}")


# -------------------------------------- Result Class ------------------------------------------------

class ResultBarsMBESO:
    """Store M-BESO optimization results."""
    def __init__(self, Mesher, z1Fixed, x):
        self.Mesher = Mesher  # Mesh information
        self.z1Fixed = z1Fixed  # Fixed continuous element densities
        self.x = x  # Binary bar design variables (0 or 1)
        self.V2 = x  # For compatibility with existing plot functions


def plotResultBarsMBESO(Result, tol=0.5):
    """Plot M-BESO results."""
    fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
    
    # Continuous elements (gray)
    color_fixed = [0.7, 0.7, 0.7]
    for elem in Result.Mesher.Element:
        polygon = Polygon(Result.Mesher.Node[elem.eNode], color=color_fixed)
        ax[0].add_patch(polygon)
    ax[0].autoscale()
    
    # Bars (binary: present or absent)
    if len(Result.x) > 0 and len(Result.Mesher.Bars) > 0:
        for i, bar in enumerate(Result.Mesher.Bars):
            if Result.x[i] > tol:
                color = [1, 0, 0]  # Red for active
                line = Line2D([Result.Mesher.Node[bar.bNode[0], 0], Result.Mesher.Node[bar.bNode[1], 0]],
                              [Result.Mesher.Node[bar.bNode[0], 1], Result.Mesher.Node[bar.bNode[1], 1]],
                              color=color, linewidth=3)
                ax[0].add_line(line)
    
    ax[0].set_aspect('equal')
    ax[0].axis('off')
    ax[0].set_title('M-BESO Result')
    
    # Legend
    legend_elements = [
        Line2D([0], [0], color='red', linewidth=3, label='Active bars'),
        Line2D([0], [0], color='gray', linewidth=5, label='Fixed concrete')
    ]
    ax[0].legend(handles=legend_elements)
    ax[1].axis('off')
    
    return fig, ax

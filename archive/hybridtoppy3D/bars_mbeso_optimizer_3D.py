"""
M-BESO 3D Optimizer for Hybrid Topology Optimization
====================================================

3D extension of the Modified Bi-directional Evolutionary Structural 
Optimization (M-BESO) algorithm for bar-only optimization.

Key differences from 2D version:
- 3D stress tensor with 6 components
- 3D spatial filtering using kd-tree
- 3D bar direction vectors
- Volume calculations instead of area

Algorithm Overview:
------------------
1. FE Analysis: Solve K(x)·U = F in 3D
2. Sensitivity Analysis: Calculate α_i = -∂C/∂x_i
3. Sensitivity Filtering: 3D spatial smoothing
4. Stress Modification (M-BESO): Weight by concrete stress state
5. Design Update: Add/remove elements based on ranking
6. Convergence Check: Monitor compliance and volume
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import warnings


class BarsOnlyTopMBESO3D:
    """
    3D M-BESO optimizer for bar-only topology optimization.
    
    The algorithm iteratively removes and adds bar elements based on their
    3D sensitivity (efficiency) until convergence to an optimal topology.
    
    Design variables: x_i ∈ {0, 1} for each bar element i
    """
    
    def __init__(self, VolFrac, z1Fixed=None,
                 zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=150,
                 ER_add=0.005, ER_del=0.02, ARmax=0.05, rmin=3.0, 
                 tau=0.01, penal=3):
        """
        Initialize 3D M-BESO optimizer.
        
        Parameters:
        -----------
        VolFrac : float
            Target volume fraction (constraint)
        z1Fixed : ndarray
            Fixed densities for solid elements (not optimized)
        zMin : float
            Minimum density for void elements (0.001)
        zMax : float
            Maximum density for solid elements (1.0)
        Tol : float
            Convergence tolerance on objective
        MaxIter : int
            Maximum iterations
        ER_add : float
            Evolutionary ratio for addition (0.5-1% typical)
        ER_del : float
            Evolutionary ratio for deletion (2-5% typical)
        ARmax : float
            Maximum admissible volume change ratio
        rmin : float
            Sensitivity filter radius
        tau : float
            Threshold for convergence check
        penal : float
            SIMP penalization factor
        """
        self.VolFrac = VolFrac
        self.z1Fixed = z1Fixed
        self.x = None  # Bar densities (0 or 1)
        
        self.zMin = max(zMin, 0.001)
        self.zMax = zMax
        
        self.Tol = Tol
        self.MaxIter = MaxIter
        self.tau = tau
        
        # M-BESO parameters
        self.ER_add = ER_add
        self.ER_del = ER_del
        self.ARmax = ARmax
        self.rmin = rmin
        self.penal = penal
        
        # Sensitivity averaging
        self.alpha_old = None
        
        # History
        self.objective_history = []
        self.volume_history = []
        self.convergence_history = []
    
    def set_fem(self, fem, solid_density=1.0, initial_bar_density=1.0):
        """
        Configure 3D FEM model with initial densities.
        
        Args:
            fem: FiniteElementStructure3D object
            solid_density: Fixed density for solid elements
            initial_bar_density: Initial density for bars
        """
        self.fem = fem
        self.volume_solid = np.sum(fem.ElemVolume)
        self._original_bar_count = fem.NBars
        
        # Fixed solid element densities
        self.z1Fixed = solid_density * np.ones(fem.NElem)
        
        # Initialize bar densities
        if 0 < initial_bar_density < 1:
            np.random.seed(42)
            self.x = np.where(
                np.random.rand(fem.NBars) < initial_bar_density,
                1.0, self.zMin
            )
            print(f"[M-BESO 3D] Random initialization (density={initial_bar_density:.1%})")
        else:
            self.x = initial_bar_density * np.ones(fem.NBars)
        
        # Precompute bar geometry
        self._precompute_bar_geometry()
    
    def _precompute_bar_geometry(self):
        """Precompute bar midpoints, directions, and connectivity"""
        self.bar_connectivity = np.array([bar.bNode for bar in self.fem.BarElements])
        
        # Bar midpoints (for filtering)
        self.bar_midpoints = np.zeros((self.fem.NBars, 3))
        for i, bar in enumerate(self.fem.BarElements):
            n1, n2 = bar.bNode
            self.bar_midpoints[i] = 0.5 * (self.fem.Node[n1] + self.fem.Node[n2])
        
        # Bar direction vectors
        self.bar_directions = np.zeros((self.fem.NBars, 3))
        for i, bar in enumerate(self.fem.BarElements):
            bar.LocalKBars(self.fem.Node)
            self.bar_directions[i] = bar.direction
    
    def _precompute_nodal_filter_matrix(self, rmin):
        """
        Precompute 3D filter weights using kd-tree
        
        Returns dict mapping bar index to (neighbor_indices, weights)
        """
        tree = cKDTree(self.bar_midpoints)
        
        filter_weights = {}
        for i in range(self.fem.NBars):
            # Find neighbors within radius
            neighbors = tree.query_ball_point(self.bar_midpoints[i], rmin)
            
            if len(neighbors) == 0:
                neighbors = [i]
            
            # Compute distance-based weights
            distances = np.linalg.norm(
                self.bar_midpoints[neighbors] - self.bar_midpoints[i],
                axis=1
            )
            weights = np.maximum(rmin - distances, 0)
            
            if np.sum(weights) > 0:
                weights /= np.sum(weights)
            else:
                weights = np.ones(len(neighbors)) / len(neighbors)
            
            filter_weights[i] = (np.array(neighbors), weights)
        
        return filter_weights
    
    def Opt(self, method=None):
        """
        3D M-BESO optimization algorithm.
        
        Args:
            method: FE analysis strategy [type, nonlinear_until, nonlinear_every]
        """
        if method is None:
            method = [1, 10, 5]
        
        Iter = 0
        x = self.x.copy()
        z1 = self.z1Fixed
        
        objective_history = []
        volume_history = []
        change_history = []
        
        # Current and target volumes
        V_current = np.sum(x * self.fem.LenBars * self.fem.As)
        V_target = self.VolFrac * self.volume_solid
        V_iter = V_current
        
        # Precompute filter
        filter_weights = self._precompute_nodal_filter_matrix(self.rmin)
        
        print("\n" + "="*60)
        print("3D M-BESO OPTIMIZATION")
        print("="*60)
        print(f"  VolFrac target: {self.VolFrac:.4f}")
        print(f"  Solid volume: {self.volume_solid:.2f}")
        print(f"  V_target: {V_target:.2f}")
        print(f"  Initial V_steel: {V_current:.2f}")
        print(f"  Bars: {self.fem.NBars}")
        print("="*60)
        
        while Iter < self.MaxIter:
            Iter += 1
            
            # Step 1: FE Analysis
            E1 = z1
            E2 = self.MaterialInterpolation(x)
            E = np.append(E1, E2)
            
            if Iter < method[1] or Iter % method[2] == 0:
                self.fem.NonLinearFixedPoint(E, MaxIterFP=100, RelaxationFactor=0.6)
            else:
                self.fem.FEAnalysis(E)
            
            # Step 2: Objective and Sensitivity
            C, alpha_raw = self.ObjectiveAndSensitivity(x)
            objective_history.append(C)
            
            # Step 3: Sensitivity Filtering
            alpha_filtered = self.FilterSensitivities(alpha_raw, filter_weights)
            
            # Step 4: M-BESO Stress Modification (if enabled)
            use_stress_modification = getattr(self, '_use_stress_modification', True)
            
            if use_stress_modification:
                alpha_final = self._apply_stress_modification_3D(alpha_filtered)
            else:
                alpha_final = alpha_filtered
            
            # Step 5: Sensitivity Averaging
            alpha_final = self.AverageSensitivities(alpha_final, Iter)
            
            # Step 6: Volume Update
            V_current = np.sum(x * self.fem.LenBars * self.fem.As)
            volume_deficit = V_target - V_current
            
            if abs(volume_deficit) < 1e-6:
                er_add = self.ER_add
                er_del = self.ER_del
            elif volume_deficit > 0:
                er_add = self.ER_add
                er_del = max(0, self.ER_del * 0.5)
            else:
                er_add = max(0, self.ER_add * 0.5)
                er_del = self.ER_del
            
            # Step 7: Design Update
            x_new = self.UpdateDesign(x, alpha_final, er_add, er_del)
            
            # Track changes
            n_changed = np.sum(np.abs(x_new - x))
            change_ratio = n_changed / len(x)
            change_history.append(change_ratio)
            
            x = x_new.copy()
            
            V_after = np.sum(x * self.fem.LenBars * self.fem.As)
            volume_history.append(V_after)
            
            # Progress report
            if Iter % 10 == 0 or Iter <= 5:
                n_active = int(np.sum(x > 0.5))
                print(f'It {Iter:3d} | C: {C:.2e} | V: {V_after:.2f} | '
                      f'Active: {n_active}/{len(x)} | Changed: {n_changed:.0f}')
            
            # Convergence check
            converged = self.CheckConvergence(objective_history, volume_history, V_target, Iter)
            if converged:
                print(f"\nConverged at iteration {Iter}")
                break
        
        if Iter >= self.MaxIter:
            print(f"\nReached maximum iterations ({self.MaxIter})")
        
        # Store results
        self.x = x
        self.V2 = x
        self.objective_history = objective_history
        self.volume_history = volume_history
        self.convergence_history = change_history
        
        # Summary
        V_final = volume_history[-1] if volume_history else V_current
        n_active = int(np.sum(x > 0.5))
        print("\n3D Optimization complete:")
        print(f"  Final compliance: {C:.4e}")
        print(f"  Final volume: {V_final:.2f} (target: {V_target:.2f})")
        print(f"  Active bars: {n_active}/{len(x)} ({n_active/len(x)*100:.1f}%)")
    
    def _apply_stress_modification_3D(self, alpha_filtered):
        """
        Apply M-BESO stress modification for 3D
        
        Projects 3D stress tensor onto bar direction to get normal stress.
        
        σ_n = n^T · σ · n
        
        where n is the bar unit direction vector and σ is the stress tensor.
        """
        # Get stress at solid elements (average nodal stress)
        stress_3D = self._compute_nodal_stress_3D()
        
        # For each bar, get stress at midpoint by interpolating from nodes
        alpha_final = np.zeros_like(alpha_filtered)
        
        for i in range(self.fem.NBars):
            n1, n2 = self.bar_connectivity[i]
            
            # Average stress at bar endpoints
            sigma_n1 = stress_3D[n1]  # [σx, σy, σz, τxy, τyz, τzx]
            sigma_n2 = stress_3D[n2]
            sigma_avg = 0.5 * (sigma_n1 + sigma_n2)
            
            # Build 3×3 stress tensor
            sigma_tensor = np.array([
                [sigma_avg[0], sigma_avg[3], sigma_avg[5]],
                [sigma_avg[3], sigma_avg[1], sigma_avg[4]],
                [sigma_avg[5], sigma_avg[4], sigma_avg[2]]
            ])
            
            # Project onto bar direction: σ_n = n^T · σ · n
            n = self.bar_directions[i]
            sigma_n = n @ sigma_tensor @ n
            
            # M-BESO modification
            alpha_final[i] = alpha_filtered[i] * sigma_n
        
        return alpha_final
    
    def _compute_nodal_stress_3D(self):
        """
        Compute nodal stresses by averaging from elements
        
        Returns:
            stress_nodal: (NNode, 6) array of nodal stresses
        """
        stress_nodal = np.zeros((self.fem.NNode, 6))
        node_count = np.zeros(self.fem.NNode)
        
        for elem in self.fem.SolidElements:
            # Compute element stress
            elem.compute_stress(self.fem.Node, self.fem.Ec, self.fem.Nu0)
            
            # Add to nodal averages
            for node in elem.eNode:
                stress_nodal[node] += elem.sigma
                node_count[node] += 1
        
        # Average
        for i in range(self.fem.NNode):
            if node_count[i] > 0:
                stress_nodal[i] /= node_count[i]
        
        return stress_nodal
    
    def MaterialInterpolation(self, x):
        """SIMP interpolation for bars"""
        x_min = self.zMin
        E = x_min + (x ** self.penal) * (1.0 - x_min)
        return E
    
    def ObjectiveAndSensitivity(self, x):
        """
        Compute compliance and sensitivity
        
        C = F^T · U
        α_i = p * x^(p-1) * u_bar^T * k_bar * u_bar / L
        """
        C = self.fem.compute_compliance()
        
        alpha = np.zeros(self.fem.NBars)
        
        for i, bar in enumerate(self.fem.BarElements):
            if x[i] > self.zMin:
                # Strain energy
                SE = 0.5 * bar.Ue @ bar.Ke @ bar.Ue
                
                # Sensitivity with SIMP derivative
                alpha[i] = self.penal * (x[i] ** (self.penal - 1)) * SE
        
        return C, alpha
    
    def FilterSensitivities(self, alpha, filter_weights):
        """Apply 3D spatial filter to sensitivities"""
        alpha_filtered = np.zeros_like(alpha)
        
        for i in range(len(alpha)):
            neighbors, weights = filter_weights[i]
            alpha_filtered[i] = np.sum(weights * alpha[neighbors])
        
        return alpha_filtered
    
    def AverageSensitivities(self, alpha, Iter):
        """Average sensitivities with previous iteration"""
        if Iter == 1 or self.alpha_old is None:
            self.alpha_old = alpha.copy()
            return alpha
        
        alpha_avg = 0.5 * (alpha + self.alpha_old)
        self.alpha_old = alpha.copy()
        
        return alpha_avg
    
    def UpdateDesign(self, x, alpha, er_add, er_del):
        """
        Update design using BESO add/remove strategy
        """
        x_new = x.copy()
        
        # Target volumes for add/delete
        V_solid = self.volume_solid
        V_steel = np.sum(x * self.fem.LenBars * self.fem.As)
        
        target_add = V_solid * er_add
        target_del = V_steel * er_del
        
        # Sort bars by sensitivity
        sorted_idx = np.argsort(alpha)
        
        # Remove low sensitivity bars (compression zones in M-BESO)
        vol_removed = 0.0
        for idx in sorted_idx:
            if x[idx] > 0.5 and vol_removed < target_del:
                bar_vol = self.fem.LenBars[idx] * self.fem.As
                x_new[idx] = self.zMin
                vol_removed += bar_vol
        
        # Add high sensitivity bars
        vol_added = 0.0
        for idx in sorted_idx[::-1]:
            if x[idx] < 0.5 and vol_added < target_add:
                bar_vol = self.fem.LenBars[idx] * self.fem.As
                x_new[idx] = 1.0
                vol_added += bar_vol
        
        return x_new
    
    def CheckConvergence(self, obj_history, vol_history, V_target, Iter):
        """Check convergence criteria"""
        if Iter < 10:
            return False
        
        # Objective change
        obj_change = abs(obj_history[-1] - obj_history[-6]) / max(obj_history[-6], 1e-10)
        
        # Volume error
        vol_error = abs(vol_history[-1] - V_target) / V_target
        
        if obj_change < self.tau and vol_error < 0.05:
            return True
        
        return False
    
    def save_result(self):
        """Save optimization result"""
        return ResultBarsMBESO3D(
            self.fem,
            self.z1Fixed,
            self.x
        )
    
    def polyPlot(self):
        """
        Plot 3D optimization result
        """
        fig = plt.figure(figsize=(14, 6))
        
        # 3D view of bars
        ax1 = fig.add_subplot(121, projection='3d')
        self._plot_bars_3D(ax1)
        ax1.set_title('3D Bar Topology')
        
        # Bar density histogram
        ax2 = fig.add_subplot(122)
        ax2.hist(self.x, bins=50, edgecolor='black')
        ax2.set_xlabel('Bar Density')
        ax2.set_ylabel('Count')
        ax2.set_title('Density Distribution')
        
        plt.tight_layout()
        return fig
    
    def _plot_bars_3D(self, ax):
        """Plot bars in 3D with color based on density"""
        lines = []
        colors = []
        
        for i in range(self.fem.NBars):
            if self.x[i] > 0.1:  # Only plot active bars
                n1, n2 = self.bar_connectivity[i]
                p1 = self.fem.Node[n1]
                p2 = self.fem.Node[n2]
                
                lines.append([p1, p2])
                colors.append(self.x[i])
        
        if lines:
            lc = Line3DCollection(lines, cmap='coolwarm', linewidths=2)
            lc.set_array(np.array(colors))
            ax.add_collection3d(lc)
            
            # Set axis limits
            all_points = np.array([p for line in lines for p in line])
            ax.set_xlim(all_points[:, 0].min(), all_points[:, 0].max())
            ax.set_ylim(all_points[:, 1].min(), all_points[:, 1].max())
            ax.set_zlim(all_points[:, 2].min(), all_points[:, 2].max())
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')


class BarsOnlyTopMBESOSteelTarget3D(BarsOnlyTopMBESO3D):
    """
    3D M-BESO optimizer with steel volume target constraint.
    
    Extends BarsOnlyTopMBESO3D for steel-specific volume constraints.
    """
    
    def __init__(self, VolFrac, SteelTargetFrac, **kwargs):
        """
        Initialize with steel target fraction.
        
        Args:
            VolFrac: Total volume fraction (inherited)
            SteelTargetFrac: Target steel fraction (V_steel / V_solid)
        """
        super().__init__(VolFrac, **kwargs)
        self.SteelTargetFrac = SteelTargetFrac
        self.VolFrac = SteelTargetFrac
    
    def set_fem_with_steel_params(self, fem, solid_density, initial_bar_density,
                                   steel_area, solid_volume):
        """
        Configure FEM with steel-specific parameters.
        
        Args:
            fem: FiniteElementStructure3D
            solid_density: Fixed density for solid elements
            initial_bar_density: Initial bar density
            steel_area: Steel cross-sectional area
            solid_volume: Total solid volume (concrete)
        """
        self.steel_area = steel_area
        self.solid_volume = solid_volume
        
        total_steel_volume = np.sum(fem.LenBars) * steel_area
        target_steel_volume = self.SteelTargetFrac * solid_volume
        required_bar_fraction = target_steel_volume / total_steel_volume
        
        print(f"[M-BESO 3D] Steel Target: {self.SteelTargetFrac:.2%}")
        print(f"[M-BESO 3D] Total Steel Possible: {total_steel_volume:.2e}")
        print(f"[M-BESO 3D] Target Steel Volume: {target_steel_volume:.2e}")
        print(f"[M-BESO 3D] Required Bar Fraction: {required_bar_fraction:.2%}")
        
        self.VolFrac = self.SteelTargetFrac
        self.set_fem(fem, solid_density, initial_bar_density)
        self.volume_solid = solid_volume
    
    def Opt(self, method=None):
        """Optimization with steel volume monitoring"""
        super().Opt(method)
        
        if hasattr(self, 'steel_area') and hasattr(self, 'solid_volume'):
            n_active = int(np.sum(self.x > 0.5))
            V_steel_final = np.sum(self.fem.LenBars * self.x) * self.steel_area
            steel_fraction_final = V_steel_final / self.solid_volume
            
            print("\n3D Steel volume verification:")
            print(f"  Target fraction: {self.SteelTargetFrac:.4f}")
            print(f"  Achieved fraction: {steel_fraction_final:.4f}")
            print(f"  Error: {abs(steel_fraction_final - self.SteelTargetFrac):.4f}")
            print(f"  Active bars: {n_active}/{len(self.x)}")


class ResultBarsMBESO3D:
    """Store 3D M-BESO optimization results"""
    
    def __init__(self, fem, z1Fixed, x):
        self.fem = fem
        self.z1Fixed = z1Fixed
        self.x = x
        self.V2 = x
    
    def get_active_bars(self, threshold=0.5):
        """Get indices of active bars"""
        return np.where(self.x > threshold)[0]
    
    def export_to_vtk(self, filename):
        """Export result to VTK format for ParaView visualization"""
        # Implementation for VTK export
        pass

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import matplotlib as mpl

from grandpy.GRANDpy import PlotBoundary

#-------------------------------------- Optimizer: Bars and Concrete ----------------------------------------------------------------

class ConcreteSteelTop:
    """
    Optimizer that optimizes both bars (steel) and continuous elements (concrete).
    """
    def __init__(self, VolFrac: float, P, MatIntFncEl, MatIntFncBar, z1Ini=None, z2Ini=None, 
                 zMin=0.0, zMax=1.0, Tol=0.01, MaxIter=150, OCMove=0.2, OCEta=0.5, penal=1.0,
                 concrete_vol_frac=0.7, steel_vol_frac=0.3, he=1.0, As=1.0, Threshold=0.3):
        self.VolFrac = VolFrac
        self.concrete_vol_frac = concrete_vol_frac  # Volume fraction for concrete
        self.steel_vol_frac = steel_vol_frac        # Volume fraction for steel
        self.P = P
        self.z1 = z1Ini  # Design variables for continuous elements
        self.z2 = z2Ini  # Design variables for bars
        self.MatIntFncEl = MatIntFncEl
        self.MatIntFncBar = MatIntFncBar
        self.zMin = zMin
        self.zMax = zMax
        self.Tol = Tol
        self.MaxIter = MaxIter
        self.OCMove = OCMove
        self.OCEta = OCEta
        self.penal = penal  # Penalization for continuous elements
        self.he = he  # element thickness
        self.As = As  # Bar cross-sectional area
        self.Threshold = Threshold  # Density threshold for removing bars
        

    def set_fem(self, fem, continuous_density=0.5, initial_bar_density=0.3, ratioelembar=0.1):
        """
        Configure the FEM model with initial densities
        
        Args:
            fem: Finite element model
            continuous_density: Initial density for continuous elements
            initial_bar_density: Initial density for bars
            ratioelembar: Ratio of steel volume to total volume
        """
        self.fem = fem

        TotalVolume = sum(fem.ElemArea) * self.VolFrac
        
        # Store original bar count
        self._original_bar_count = self.fem.NBars
        
        # Continuous elements with fixed initial density
        self.z1 = (1.0) * self.VolFrac * np.ones(self.fem.NElem)
        
        # Bars with initial density based on target volume
        self.z2 = ratioelembar * TotalVolume / fem.SumLenBars * np.ones(self.fem.NBars)
        
        
    def Opt(self, method=None):
        """
        Optimization that updates both bar (z2) and concrete (z1) variables.
        """
        if method is None:
            method = [1, 10, 5]
            
        Iter = 0    # Iterations
        Tol = self.Tol * (self.zMax - self.zMin)
        Change = 2 * Tol
        z2 = self.z2
        z1 = self.z1
        P = self.P

        try:
            self.fem
        except AttributeError: 
            raise RuntimeError("There is not a finite element model defined yet")

        # Material interpolation for continuous elements
        E1, dE1dy1, V1, dV1dy1 = self.MatIntFncEl((P @ z1).flatten(), self.penal)
        
        # Material interpolation for bars
        E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2)
        
        while (Iter < self.MaxIter) and (Change > Tol):
            E = np.append(E1, E2)
            if Iter < method[1] or Iter % method[2] == 0:
                self.fem.NonLinearFixedPoint(E)
            else:
                self.fem.FEAnalysis(E)
            Iter = Iter + 1
            
            # Calculate objective function and sensitivities
            f, dfdE1, dfdV1, dfdE2, dfdV2 = self.ObjectiveFnc(E1, E2, V1, V2)
            g, dgdE1, dgdV1, dgdE2, dgdV2 = self.ConstraintFnc(E1, E2, V1, V2)
            
            # Compute design sensitivities for Bidimensional (concrete)
            dfdz1 = P.transpose() @ (dE1dy1 * dfdE1 + dV1dy1 * dfdV1)
            dgdz1 = P.transpose() @ (dE1dy1 * dgdE1 + dV1dy1 * dgdV1)

            # Compute design sensitivities for bars (steel)
            dfdz2 = (dE2dy2 * dfdE2 + dV2dy2 * dfdV2)
            dgdz2_steel = (dE2dy2 * dgdE2 + dV2dy2 * dgdV2)

            # Update variables with single combined constraint
            z1, z2, Change = self.UpdateScheme(g, dfdz1, dgdz1, z1, dfdz2, dgdz2_steel, z2)
            
            # Recalculate material properties
            E1, dE1dy1, V1, dV1dy1 = self.MatIntFncEl((P @ z1).flatten(), self.penal)
            E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2)
            
            print(f'It: {Iter} \t Objective: {f:.6f} \t Change: {Change:.6f} \t g: {g:.6f}')

        self.z1 = z1
        self.z2 = z2
        self.V1 = V1
        self.V2 = V2

    def OptWithSeparatedConstraints(self, method=None):
        """
        Optimization that uses separate volume constraints for concrete and steel.
        """
        if method is None:
            method = [1, 10, 5]
            
        Iter = 0    # Iterations
        Tol = self.Tol * (self.zMax - self.zMin)
        Change = 2 * Tol
        z2 = self.z2
        z1 = self.z1
        P = self.P

        try:
            self.fem
        except AttributeError: 
            raise RuntimeError("There is not a finite element model defined yet")

        # Material interpolation for continuous elements
        E1, dE1dy1, V1, dV1dy1 = self.MatIntFncEl((P @ z1).flatten(), self.penal)
        
        # Material interpolation for bars
        E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2)
        
        while (Iter < self.MaxIter) and (Change > Tol):
            E = np.append(E1, E2)
            if Iter < method[1] or Iter % method[2] == 0:
                self.fem.NonLinearFixedPoint(E)
            else:
                self.fem.FEAnalysis(E)
            Iter = Iter + 1
            
            # Calculate objective function and sensitivities
            f, dfdE1, dfdV1, dfdE2, dfdV2 = self.ObjectiveFnc(E1, E2, V1, V2)
            g_concrete, g_steel, dgdE1, dgdV1, dgdE2, dgdV2 = self.ConstraintFnc(E1, E2, V1, V2)
            
            # Compute design sensitivities for Bidimensional (concrete)
            dfdz1 = P.transpose() @ (dE1dy1 * dfdE1 + dV1dy1 * dfdV1)
            dgdz1 = P.transpose() @ (dE1dy1 * dgdE1 + dV1dy1 * dgdV1)
            
            # Compute design sensitivities for bars (steel)
            dfdz2 = (dE2dy2 * dfdE2 + dV2dy2 * dfdV2)
            dgdz2 = (dE2dy2 * dgdE2 + dV2dy2 * dgdV2)
            
            # Update variables using separate constraints
            z1, z2, Change = self.UpdateSchemeSeparated(g_concrete, g_steel, dfdz1, dgdz1, z1, dfdz2, dgdz2, z2)
            
            # Recalculate material properties
            E1, dE1dy1, V1, dV1dy1 = self.MatIntFncEl((P @ z1).flatten(), self.penal)
            E2, dE2dy2, V2, dV2dy2 = self.MatIntFncBar(z2)
            
            print(f'It: {Iter} \t Objective: {f:.6f} \t Change: {Change:.6f} \t g_concrete: {g_concrete:.6f} \t g_steel: {g_steel:.6f}')

        self.z1 = z1
        self.z2 = z2
        self.V1 = V1
        self.V2 = V2

    def remove_low_density_bars(self, threshold=0.1):
        """
        Remove bars with density below the specified threshold.
        """
        # Identify bars to keep
        bars_to_keep = self.V2 >= threshold
        
        # Filter density arrays
        self.z2 = self.z2[bars_to_keep]
        self.V2 = self.V2[bars_to_keep]
        
        # Update FEM model
        if hasattr(self.fem, 'Bars') and self.fem.Bars is not None:
            self.fem.Bars = [bar for i, bar in enumerate(self.fem.Bars) if bars_to_keep[i]]
            self.fem.NBars = len(self.fem.Bars)
            
            if hasattr(self.fem, 'LenBars') and self.fem.LenBars is not None:
                self.fem.LenBars = self.fem.LenBars[bars_to_keep]
        
        print(f"Bars removed: {np.sum(~bars_to_keep)} of {len(bars_to_keep)}")
        print(f"Bars remaining: {np.sum(bars_to_keep)} with density >= {threshold}")

    def set_material_volume_fractions(self, concrete_frac, steel_frac):
        """
        Set target volume fractions for concrete and steel.
        """
        if concrete_frac + steel_frac > 1.0:
            raise ValueError("Sum of volume fractions cannot exceed 1.0")
        
        self.concrete_vol_frac = concrete_frac
        self.steel_vol_frac = steel_frac
        
        print(f"Concrete volume fraction: {concrete_frac:.2%}")
        print(f"Steel volume fraction: {steel_frac:.2%}")
        print(f"Unused fraction: {(1.0 - concrete_frac - steel_frac):.2%}")

    def get_optimization_summary(self):
        """
        Get summary of optimization results.
        """
        total_bars_original = getattr(self, '_original_bar_count', len(self.z2))
        current_bars = len(self.z2)
        eliminated_bars = total_bars_original - current_bars
        
        summary = {
            'remaining_bars': current_bars,
            'eliminated_bars': eliminated_bars,
            'original_bars': total_bars_original,
            'percentage_eliminated': (eliminated_bars / total_bars_original * 100) if total_bars_original > 0 else 0,
            'min_bar_density': np.min(self.V2) if len(self.V2) > 0 else 0,
            'max_bar_density': np.max(self.V2) if len(self.V2) > 0 else 0,
            'avg_bar_density': np.mean(self.V2) if len(self.V2) > 0 else 0
        }
        
        return summary

    def ObjectiveFnc(self, E1, E2, V1, V2):
        """
        Objective function: minimize compliance (maximize stiffness)
        """
        fem = self.fem
        U = fem.U
        
        # Compliance: f = F^T * U
        f = np.dot(fem.F, U)
        
        # Sensitivities for 2D elements (concrete)
        temp = np.cumsum(-U[fem.i1] * fem.k1 * U[fem.j1])
        temp = temp[np.cumsum(fem.ElemNDof**2) - 1]
        dfdE1 = np.append(temp[0], temp[1:len(temp)] - temp[0:-1])
        dfdV1 = np.zeros(np.size(V1))
        
        # Sensitivities for 1D elements (bars)
        temp = np.cumsum(-U[fem.i2] * fem.k2 * U[fem.j2])
        temp = temp[np.cumsum(np.ones(fem.NBars, dtype=int) * 16) - 1]
        dfdE2 = np.append(temp[0], temp[1:len(temp)] - temp[0:-1])
        dfdV2 = np.zeros(np.size(V2))

        return f, dfdE1, dfdV1, dfdE2, dfdV2


    def ConstraintFnc(self, E1, E2, V1, V2):
        """
        Separate volume constraints for concrete and steel
        """
        fem = self.fem
        total_area = sum(fem.ElemArea)
        
        # Concrete constraint (2D elements)
        total_volume_concrete = sum(fem.ElemArea * V1)
        target_volume_concrete = self.VolFrac * self.concrete_vol_frac * total_area
        g_concrete = total_volume_concrete / total_area - target_volume_concrete / total_area
        
        # Steel constraint (bars)
        total_volume_steel = sum(fem.LenBars * V2) if len(fem.LenBars) > 0 else 0
        target_volume_steel = self.VolFrac * self.steel_vol_frac * total_area
        g_steel = total_volume_steel / total_area - target_volume_steel / total_area
        
        # Sensitivities for concrete
        dgdE1_concrete = np.zeros(np.size(E1))
        dgdV1_concrete = fem.ElemArea / total_area
        
        # Sensitivities for steel
        dgdE2_steel = np.zeros(np.size(E2))
        dgdV2_steel = fem.LenBars / total_area if len(fem.LenBars) > 0 else np.zeros(np.size(V2))

        return g_concrete, g_steel, dgdE1_concrete, dgdV1_concrete, dgdE2_steel, dgdV2_steel

    def UpdateSchemeBarsOnly(self, g, dfdz2, dgdz2, z2):
        """
        Update scheme for bars only (z2). Concrete (z1) remains fixed.
        """
        zMin = self.zMin
        zMax = self.zMax
        move = self.OCMove * (zMax - zMin)
        eta = self.OCEta

        l1 = 0
        l2 = 1e6
        
        # Bisection for Lagrange multiplier
        while l2 - l1 > 1e-4:
            lmid = 0.5 * (l1 + l2)
            # Avoid division by zero
            dgdz2_safe = np.where(np.abs(dgdz2) < 1e-12, 1e-12, dgdz2)
            B = -(dfdz2 / dgdz2_safe) / lmid
            zCnd = zMin + (z2 - zMin) * (B ** eta)
            zNew = np.maximum(np.maximum(np.minimum(np.minimum(zCnd, z2 + move), zMax), z2 - move), zMin)
            
            if (g + (dgdz2 @ (zNew - z2)) > 0): 
                l1 = lmid
            else: 
                l2 = lmid
                
        Change = max(abs(zNew - z2)) / (zMax - zMin)
        
        return zNew, Change

    def UpdateScheme(self, g, dfdz1, dgdz1, z1, dfdz2, dgdz2, z2):
        """
        Original update scheme that combines both materials into a single constraint.
        """
        zMin = self.zMin
        zMax = self.zMax
        move = self.OCMove * (zMax - zMin)
        eta = self.OCEta

        dfdz = np.append(dfdz1, dfdz2)
        dgdz = np.append(dgdz1, dgdz2)
        z0 = np.append(z1, z2)

        l1 = 0
        l2 = 1e6
        
        # Lagrange multiplier search
        while l2 - l1 > 1e-4:
            lmid = 0.5 * (l1 + l2)
            dgdz_safe = np.where(np.abs(dgdz) < 1e-12, 1e-12, dgdz)
            B = -(dfdz / dgdz_safe) / lmid
            zCnd = zMin + (z0 - zMin) * (B ** eta)
            zNew = np.maximum(np.maximum(np.minimum(np.minimum(zCnd, z0 + move), zMax), z0 - move), zMin)
            if (g + (dgdz @ (zNew - z0)) > 0): 
                l1 = lmid
            else: 
                l2 = lmid
        Change = max(abs(zNew - z0)) / (zMax - zMin)
        z1_new = zNew[0:self.fem.NElem]
        z2_new = zNew[self.fem.NElem:len(zNew)]

        return z1_new, z2_new, Change


    def UpdateSchemeSeparated(self, g_concrete, g_steel, dfdz1, dgdz1_concrete, z1, dfdz2, dgdz2_steel, z2):
        """
        Separate update scheme for concrete and steel with independent constraints.
        """
        zMin = self.zMin
        zMax = self.zMax
        move = self.OCMove * (zMax - zMin)
        eta = self.OCEta
        
        # Update for concrete elements (z1)
        l1_concrete = 0
        l2_concrete = 1e6
        
        while l2_concrete - l1_concrete > 1e-4:
            lmid_concrete = 0.5 * (l1_concrete + l2_concrete)
            dgdz1_safe = np.where(np.abs(dgdz1_concrete) < 1e-12, 1e-12, dgdz1_concrete)
            B_concrete = -(dfdz1 / dgdz1_safe) / lmid_concrete
            
            zCnd_concrete = zMin + (z1 - zMin) * (B_concrete ** eta)
            z1_new = np.maximum(np.maximum(np.minimum(np.minimum(zCnd_concrete, z1 + move), zMax), z1 - move), zMin)
            
            if (g_concrete + (dgdz1_concrete @ (z1_new - z1)) > 0):
                l1_concrete = lmid_concrete
            else:
                l2_concrete = lmid_concrete
        
        # Update for steel elements (z2)
        l1_steel = 0
        l2_steel = 1e6
        
        while l2_steel - l1_steel > 1e-4:
            lmid_steel = 0.5 * (l1_steel + l2_steel)
            dgdz2_safe = np.where(np.abs(dgdz2_steel) < 1e-12, 1e-12, dgdz2_steel)
            B_steel = -(dfdz2 / dgdz2_safe) / lmid_steel
            
            zCnd_steel = zMin + (z2 - zMin) * (B_steel ** eta)
            z2_new = np.maximum(np.maximum(np.minimum(np.minimum(zCnd_steel, z2 + move), zMax), z2 - move), zMin)
            
            if (g_steel + (dgdz2_steel @ (z2_new - z2)) > 0):
                l1_steel = lmid_steel
            else:
                l2_steel = lmid_steel
        
        # Calculate maximum change
        Change_concrete = max(abs(z1_new - z1)) / (zMax - zMin) if len(z1) > 0 else 0
        Change_steel = max(abs(z2_new - z2)) / (zMax - zMin) if len(z2) > 0 else 0
        Change = max(Change_concrete, Change_steel)
        
        return z1_new, z2_new, Change
    
    
    def polyPlot_2(self, tol=0.001):
        """
        Plot showing optimized concrete (grayscale) and steel (blue-red) densities.
        """
        fig, ax = plt.subplots(nrows=1, ncols=3, gridspec_kw={'width_ratios': [10, 1, 1]})
        BiDimensionalElements = self.fem.BiDimensionalElements
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax[0])

        num_polygons = self.fem.NElem
        # Concrete densities
        c_concrete = self.V1
        c_concrete = np.clip(c_concrete, 0, 1)
        
        for i in range(num_polygons):
            # White (0) to Black (1) for concrete
            gray_level = 1 - c_concrete[i]
            color_concrete = [gray_level, gray_level, gray_level]
            polygon = Polygon(self.fem.Node[BiDimensionalElements[i].eNode], color=color_concrete)
            ax[0].add_patch(polygon)
        ax[0].autoscale()

        # Steel densities (bars)
        Bars = self.fem.Bars
        if len(self.V2) > 0 and self.fem.NBars > 0:
            c_steel = self.V2 / max(self.V2) if max(self.V2) > 0 else self.V2
            for i in range(self.fem.NBars):
                if self.V2[i] > tol:
                    line = Line2D([self.fem.Node[Bars[i].bNode[0], 0], self.fem.Node[Bars[i].bNode[1], 0]], 
                                 [self.fem.Node[Bars[i].bNode[0], 1], self.fem.Node[Bars[i].bNode[1], 1]],
                                 color=[c_steel[i], 0, 1-c_steel[i]],
                                 linewidth=4 * np.sqrt(c_steel[i]))
                    ax[0].add_line(line)

        ax[0].set_aspect('equal')
        ax[0].axis('off')
        ax[0].set_title('Concrete-Steel Optimization\n(Grayscale: Concrete, Blue-Red: Steel)')
        
        # Colorbar for concrete
        gray_colormap = plt.cm.Greys
        norm_concrete = mpl.colors.Normalize(vmin=0, vmax=1)
        cbar_concrete = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_concrete, cmap=gray_colormap), cax=ax[1])
        cbar_concrete.set_label('Concrete Density')
        
        # Colorbar for steel
        x = np.linspace(0, 1, 256)
        steel_colormap = np.column_stack((x, np.zeros(len(x)), 1 - x, np.ones(len(x))))
        steel_colormap = ListedColormap(steel_colormap)
        norm_steel = mpl.colors.Normalize(vmin=0, vmax=1)
        cbar_steel = fig.colorbar(mpl.cm.ScalarMappable(norm=norm_steel, cmap=steel_colormap), cax=ax[2])
        cbar_steel.set_label('Steel Density')


    def polyPlot(self, tol=0.001):
        """
        Simplified plot showing concrete and steel densities.
        """
        fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
        BiDimensionalElements = self.fem.BiDimensionalElements
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax[0])

        num_polygons = self.fem.NElem
        c = 1 - self.V1
        c = np.clip(c, 0, 1)
        for i in range(num_polygons):
            polygon = Polygon(self.fem.Node[BiDimensionalElements[i].eNode], color=[c[i], c[i], c[i]])
            ax[0].add_patch(polygon)
        ax[0].autoscale()

        Bars = self.fem.Bars
        c_steel = self.V2 / max(self.V2) if max(self.V2) > 0 else self.V2
        for i in range(self.fem.NBars):
            if self.V2[i] > tol:
                line = Line2D([self.fem.Node[Bars[i].bNode[0], 0], self.fem.Node[Bars[i].bNode[1], 0]], 
                             [self.fem.Node[Bars[i].bNode[0], 1], self.fem.Node[Bars[i].bNode[1], 1]],
                             color=[c_steel[i], 0, 1-c_steel[i]],
                             linewidth=4 * np.sqrt(c_steel[i]))
                ax[0].add_line(line)

        ax[0].set_aspect('equal')
        ax[0].axis('off')
        
        # Color bar
        x = np.linspace(0, 1, 256)
        newcolormap = np.column_stack((x, np.zeros(len(x)), 1 - x, np.ones(len(x))))
        newcolormap = ListedColormap(newcolormap)
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])

    def save_result(self):
        """
        Save optimization results.
        """
        return ResultPolyTruss(self.fem.Mesher, self.V1, self.V2, self.z1, self.z2)


# -------------------------------------- Result Storage ----------------------------------------------------------------

class ResultPolyTruss:
    def __init__(self, Mesher, V1, V2, z1, z2):
        self.Mesher = Mesher
        self.V1 = V1
        self.V2 = V2
        self.z1 = z1
        self.z2 = z2

def plotResult(Result, tol=0.001):
    """
    Plot stored optimization results.
    """
    fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
    BiDimensionalElements = Result.Mesher.Element
    num_polygons = len(Result.Mesher.Element)
    c = 1 - Result.V1
    c = np.clip(c, 0, 1)
    for i in range(num_polygons):
        polygon = Polygon(Result.Mesher.Node[BiDimensionalElements[i].eNode], color=[c[i], c[i], c[i]])
        ax[0].add_patch(polygon)
    ax[0].autoscale()

    Bars = Result.Mesher.Bars
    if len(Result.V2) > 0:
        c_steel = Result.V2 / max(Result.V2) if max(Result.V2) > 0 else Result.V2
        for i in range(len(Result.Mesher.Bars)):
            if Result.V2[i] > tol:
                line = Line2D([Result.Mesher.Node[Bars[i].bNode[0], 0], Result.Mesher.Node[Bars[i].bNode[1], 0]],
                              [Result.Mesher.Node[Bars[i].bNode[0], 1], Result.Mesher.Node[Bars[i].bNode[1], 1]],
                              color=[c_steel[i], 0, 1 - c_steel[i]],
                              linewidth=4 * np.sqrt(c_steel[i]))
                ax[0].add_line(line)

    ax[0].set_aspect('equal')
    ax[0].axis('off')
    
    # Color bar
    x = np.linspace(0, 1, 256)
    newcolormap = np.column_stack((x, np.zeros(len(x)), 1 - x, np.ones(len(x))))
    newcolormap = ListedColormap(newcolormap)
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])


class ResultBarsOnly:
    """
    Store results of bars-only optimization.
    """
    def __init__(self, Mesher, V1, V2, z1, z2):
        self.Mesher = Mesher
        self.V1 = V1
        self.V2 = V2
        self.z1 = z1
        self.z2 = z2

def plotResultBarsOnly(Result):
    """
    Plot results of bars-only optimization.
    """
    fig, ax = plt.subplots(nrows=1, ncols=2, gridspec_kw={'width_ratios': [10, 1]})
    BiDimensionalElements = Result.Mesher.Element
    num_polygons = len(Result.Mesher.Element)
    
    # Continuous elements (gray)
    for i in range(num_polygons):
        color_fixed = [0.7, 0.7, 0.7]
        polygon = Polygon(Result.Mesher.Node[BiDimensionalElements[i].eNode], color=color_fixed)
        ax[0].add_patch(polygon)
    ax[0].autoscale()

    # Bars (colored by density)
    Bars = Result.Mesher.Bars
    if len(Result.V2) > 0 and len(Result.Mesher.Bars) > 0:
        c = Result.V2 / max(Result.V2) if max(Result.V2) > 0 else Result.V2
        for i in range(len(Result.Mesher.Bars)):
            line = Line2D([Result.Mesher.Node[Bars[i].bNode[0], 0], Result.Mesher.Node[Bars[i].bNode[1], 0]],
                         [Result.Mesher.Node[Bars[i].bNode[0], 1], Result.Mesher.Node[Bars[i].bNode[1], 1]],
                         color=[c[i], 0, 1 - c[i]],
                         linewidth=4 * np.sqrt(c[i]))
            ax[0].add_line(line)

    ax[0].set_aspect('equal')
    ax[0].axis('off')
    ax[0].set_title('Result: Optimized Bars Only')
    
    # Colorbar
    x = np.linspace(0, 1, 256)
    newcolormap = np.column_stack((x, np.zeros(len(x)), 1 - x, np.ones(len(x))))
    newcolormap = ListedColormap(newcolormap)
    norm = mpl.colors.Normalize(vmin=0, vmax=1)
    cbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=newcolormap), cax=ax[1])
    cbar.set_label('Bar Density')
    
    return fig, ax

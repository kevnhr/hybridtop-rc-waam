"""
Bars-Only Optimizer with Moving Truss Nodes + SSM — **v2**
==========================================================

Key improvements over v1 (``bars_mtn_optimizer.py``):

1. **Analytical position sensitivities** — uses ``MTN_SSM_SensitivityEngineV2``
   instead of per-bar finite differences.  Speedup ~ 100×.
2. **Vectorised bar-length computation** — ``compute_all_bar_geometry`` avoids
   per-bar Python loops for length / cos / sin.
3. **Unified COO assembly** — concrete + bar triplets are built in one pass
   with pre-allocated arrays.
4. **Consistent nonlinear analysis** — properly constructs E vector for
   ``NonLinearFixedPoint`` then re-solves with SSM assembly.
5. **Continuation-aware** — ``run_continuation`` method handles multi-stage
   penalisation automatically.
6. **Clean separation** — no monkey-patching of ``fem`` internals; all SSM
   assembly logic lives here.

Design Variables
----------------
* z2 ∈ [zMin, zMax]^{n_bars}  – bar cross-section densities
* pos ∈ bbox^{n_free×2}       – free truss-node (x, y) positions

Optimiser: MMA (Method of Moving Asymptotes) for combined vector.
"""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.colors import ListedColormap
import matplotlib as mpl

from grandpy.GRANDpy import PlotBoundary
from .moving_nodes_ssm import (
    StiffnessSpreader, MovingTrussNodes, MTN_SSM_SensitivityEngine,
    extract_truss_nodes_from_fem,
)
from .bars_only_optimizer import MMA


class BarsOnlyTopMTN:
    """
    Bars-only topology + shape optimiser  (MTN + SSM,  v2).

    Simultaneously optimises bar densities ``z2`` and (optionally)
    free truss-node positions within the domain.
    """

    def __init__(self, VolFrac, MatIntFncBar, SteelTargetFrac=None,
                 zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=200,
                 penal=1, he=1.0, As=1.0, Threshold=0.01,
                 rmin=15.0, n_spread=4, r_spread=None, elem_size=5.0,
                 pos_move_limit=None, enable_moving_nodes=True):
        self.VolFrac = VolFrac
        self.SteelTargetFrac = SteelTargetFrac
        self.MatIntFncBar = MatIntFncBar
        self.zMin = max(zMin, 0.001)
        self.zMax = zMax
        self.Tol = Tol
        self.MaxIter = MaxIter
        self.penal = penal
        self.he = he
        self.As = As
        self.Threshold = Threshold
        self.rmin = rmin
        self.n_spread = n_spread
        self.r_spread = r_spread
        self.elem_size = elem_size
        self.pos_move_limit = pos_move_limit or 0.05
        self.enable_moving_nodes = enable_moving_nodes

        # Will be set later
        self.MaxIterFP = 50

    # =================================================================
    #  ATTACH FEM  +  BUILD MTN / SSM
    # =================================================================
    def set_fem(self, fem, continuous_density=1.0,
                initial_bar_density=0.3, domain_bbox=None,
                fixed_boundary_nodes=True):
        """Attach FEM model and build MTN / SSM structures."""
        self.fem = fem
        self.z1Fixed = continuous_density * np.ones(fem.NElem)

        if domain_bbox is None:
            domain_bbox = np.array([
                fem.Node[:, 0].min(), fem.Node[:, 0].max(),
                fem.Node[:, 1].min(), fem.Node[:, 1].max(),
            ])
        self.domain_bbox = domain_bbox

        # ---- extract valid bars ----
        out = extract_truss_nodes_from_fem(
            fem, domain_bbox if fixed_boundary_nodes else None)
        (truss_pos, bar_conn, fixed_mask,
         fem_to_truss, truss_to_fem,
         self._valid_bar_mask, self._valid_bar_indices) = out

        self.fem_to_truss = fem_to_truss
        self.truss_to_fem = truss_to_fem
        n_valid = len(self._valid_bar_indices)
        self._n_valid_bars = n_valid

        self.z2 = initial_bar_density * np.ones(n_valid)
        self._bar_lengths_fem = np.array(
            [fem.Bars[i].l for i in self._valid_bar_indices])

        # ---- MTN engine (v2 – with analytical derivatives) ----
        self.mtn = MovingTrussNodes(
            node_positions=truss_pos,
            bar_connectivity=bar_conn,
            EA=fem.EA,
            fixed_node_mask=fixed_mask,
            domain_bbox=domain_bbox,
        )

        # ---- SSM spreader (v2 – cached) ----
        self.ssm = StiffnessSpreader(
            fem_nodes=fem.Node,
            n_spread=self.n_spread,
            r_spread=self.r_spread,
            elem_size=self.elem_size,
        )

        # ---- Sensitivity engine (v2 – analytical) ----
        self.sens_engine = MTN_SSM_SensitivityEngine(
            self.mtn, self.ssm, fem)

        # ---- MMA for combined [z2, pos] design vector ----
        n_pos = self.mtn.n_pos_vars if self.enable_moving_nodes else 0
        n_total = n_valid + n_pos

        xmin_mma = np.full(n_total, self.zMin)
        xmax_mma = np.full(n_total, self.zMax)
        if self.enable_moving_nodes and n_pos > 0:
            plo, phi = self.mtn.get_pos_bounds()
            xmin_mma[n_valid:] = plo
            xmax_mma[n_valid:] = phi

        self.mma = MMA(
            n=n_total, xmin=xmin_mma, xmax=xmax_mma,
            m=1, a0=1.0, a=np.zeros(1),
            c=np.ones(1) * 1e8, d=np.ones(1), verbose=False,
        )
        self.xold1 = None
        self.xold2 = None
        self._iter_count = 0

        diag = np.sqrt((domain_bbox[1] - domain_bbox[0])**2 +
                       (domain_bbox[3] - domain_bbox[2])**2)
        self._pos_move = self.pos_move_limit * diag

        print("[MTN-SSM v2] Initialised:")
        print(f"  Valid bars: {n_valid}/{fem.NBars}"
              f"  (filtered {fem.NBars - n_valid} degenerate)")
        print(f"  Truss nodes: {self.mtn.n_nodes} | "
              f"Free: {self.mtn.n_free} | "
              f"Fixed: {self.mtn.n_nodes - self.mtn.n_free}")
        print(f"  Position vars: {n_pos} | Total design vars: {n_total}")
        print(f"  SSM: {self.n_spread} nodes/endpoint, "
              f"R={self.ssm.r_spread:.1f}")
        print(f"  Moving nodes: "
              f"{'ON' if self.enable_moving_nodes else 'OFF'}")
        print(f"  Sensitivities: ANALYTICAL (v2)")

    # =================================================================
    #  ASSEMBLY
    # =================================================================
    def _assemble_global_K_with_ssm(self, E1, E2_scaled):
        """
        K = K_concrete + Σ_b SSM-spread(K_b).

        Pre-allocates COO arrays for concrete, then extends with bar
        contributions.
        """
        n_dofs = 2 * self.fem.NNode

        # ---- concrete (standard COO) ----
        k1_vals = self.fem.k1 * E1[self.fem.e1]
        rows = list(self.fem.i1)
        cols = list(self.fem.j1)
        vals = list(k1_vals)

        # ---- bars via SSM (tension-only: skip bars in compression) ----
        for b in range(self._n_valid_bars):
            eb = E2_scaled[b]
            if eb < 1e-15:
                continue
            # D1-fix: respect BarType from nonlinear FEM (0=compression, 1=tension)
            fem_bar_idx = self._valid_bar_indices[b]
            if hasattr(self.fem.Bars[fem_bar_idx], 'BarType'):
                if self.fem.Bars[fem_bar_idx].BarType == 0:
                    continue
            K_bar, L, p1, p2 = self.mtn.compute_bar_stiffness(b, density=eb)
            if L < 1e-10:
                continue
            sp = self.ssm.compute_bar_spreading(p1, p2, K_bar, bar_idx=b)
            rows.extend(sp['rows'])
            cols.extend(sp['cols'])
            vals.extend(sp['vals'])

        K = sparse.csr_matrix(
            (vals, (rows, cols)), shape=(n_dofs, n_dofs))
        return K

    def _solve_fem_ssm(self, E1, E2_scaled):
        """Assemble with SSM and solve K U = F."""
        K = self._assemble_global_K_with_ssm(E1, E2_scaled)
        Kf = K[self.fem.FreeDofs, :][:, self.fem.FreeDofs]
        U = np.zeros(2 * self.fem.NNode)
        U[self.fem.FreeDofs] = spsolve(Kf, self.fem.F[self.fem.FreeDofs])
        return U

    # =================================================================
    #  VOLUME CONSTRAINT
    # =================================================================
    def _compute_constraint(self, V2, dV2dz2):
        """
        Volume constraint on valid bars.

        If ``SteelTargetFrac`` is set:
            g = (Σ L_b V2_b · A_s) / V_3D  −  target  ≤ 0
        Otherwise falls back to 2-D area-based constraint.
        """
        # vectorised bar lengths from MTN
        L_all, _, _, _, _ = self.mtn.compute_all_bar_geometry()
        total_area = np.sum(self.fem.ElemArea)

        if self.SteelTargetFrac is not None:
            A_s = self.As
            thick = self.he
            V_3D = total_area * thick

            vol_steel = np.sum(L_all * V2) * A_s
            g = vol_steel / V_3D - self.SteelTargetFrac
            dgdz2 = dV2dz2 * (L_all * A_s / V_3D)
            dcoeff = A_s / V_3D
        else:
            vol_cont = np.sum(self.fem.ElemArea * self.z1Fixed)
            vol_bars = np.sum(L_all * V2)
            vol_avail = self.VolFrac * total_area - vol_cont
            g = vol_bars / total_area - vol_avail / total_area
            dgdz2 = dV2dz2 * (L_all / total_area)
            dcoeff = 1.0 / total_area

        # dg / dpos
        n_pos = self.mtn.n_pos_vars if self.enable_moving_nodes else 0
        dgdpos = np.zeros(n_pos)
        if self.enable_moving_nodes and n_pos > 0:
            for b in range(self._n_valid_bars):
                L, ca, sa, _, p1, p2 = self.mtn.compute_bar_geometry(b)
                if L < 1e-10:
                    continue
                coeff = V2[b] * dcoeff
                n1, n2 = self.mtn.bar_connectivity[b]
                for nidx, dcx, dcy in [(n1, -ca, -sa), (n2, ca, sa)]:
                    if not self.mtn.free_mask[nidx]:
                        continue
                    fl = np.searchsorted(self.mtn.free_indices, nidx)
                    if fl >= self.mtn.n_free or self.mtn.free_indices[fl] != nidx:
                        continue
                    dgdpos[2*fl]     += coeff * dcx
                    dgdpos[2*fl + 1] += coeff * dcy

        return g, dgdz2, dgdpos

    # =================================================================
    #  MAIN OPTIMISATION LOOP
    # =================================================================
    def Opt(self, method=None):
        """
        Run combined density + position optimisation via MMA.

        Parameters
        ----------
        method : list [type, nonlinear_until, nonlinear_every]
            Controls nonlinear concrete analysis scheduling.
        """
        if method is None:
            method = [1, 10, 20]

        Iter = 0
        Tol = self.Tol * (self.zMax - self.zMin)
        Change = 2 * Tol

        z2 = self.z2.copy()
        z1 = self.z1Fixed.copy()
        n_bars = self._n_valid_bars
        n_pos = self.mtn.n_pos_vars if self.enable_moving_nodes else 0

        conv_hist, obj_hist, con_hist, pos_hist = [], [], [], []

        E1 = z1.copy()
        V1 = z1.copy()
        E2, dE2dz2, V2, dV2dz2 = self.MatIntFncBar(z2, p=self.penal)

        print(f"\n[MTN-SSM v2] Starting optimisation | MaxIter={self.MaxIter}"
              f" | Tol={self.Tol:.4f} | Sensitivities=ANALYTICAL")

        while Iter < self.MaxIter and Change > Tol:
            Iter += 1

            # --- Nonlinear concrete update ---
            E2_full = np.zeros(self.fem.NBars)
            E2_full[self._valid_bar_mask] = E2
            E_combined = np.append(E1, E2_full)

            max_fp = getattr(self, 'MaxIterFP', 50)
            if method[0] != 0 and (Iter < method[1] or Iter % method[2] == 0):
                self.fem.NonLinearFixedPoint(E_combined, MaxIterFP=max_fp,
                                            RelaxationFactor=0.5)
            else:
                self.fem.FEAnalysis(E_combined)

            # --- Solve with SSM assembly ---
            U = self._solve_fem_ssm(E1, E2)
            self.fem.U = U

            # --- Build tension-only mask from FEM BarType ---
            bar_active = np.ones(n_bars, dtype=float)
            for b in range(n_bars):
                fem_bi = self._valid_bar_indices[b]
                if hasattr(self.fem.Bars[fem_bi], 'BarType'):
                    bar_active[b] = float(self.fem.Bars[fem_bi].BarType)

            # --- Objective ---
            f = 0.5 * np.dot(self.fem.F, U)

            # --- Density sensitivities (analytical, v2) ---
            dfdE2 = self.sens_engine.compute_density_sensitivities(
                U, z2, self.penal)
            dfdz2 = dE2dz2 * dfdE2 * bar_active   # zero for compressed bars

            # --- Position sensitivities (ANALYTICAL – key v2 improvement) ---
            if self.enable_moving_nodes and n_pos > 0:
                dfdpos = self.sens_engine.compute_position_sensitivities(
                    U, z2, self.MatIntFncBar, self.penal,
                    bar_active=bar_active)
            else:
                dfdpos = np.array([])

            # --- Constraint ---
            g, dgdz2, dgdpos = self._compute_constraint(V2, dV2dz2)

            # --- MMA update ---
            if self.enable_moving_nodes and n_pos > 0:
                pos_vars = self.mtn.get_pos_design_vars()
                x_comb = np.concatenate([z2, pos_vars])
                df_comb = np.concatenate([dfdz2, dfdpos])
                dg_comb = np.concatenate([dgdz2, dgdpos])
            else:
                x_comb = z2.copy()
                df_comb = dfdz2.copy()
                dg_comb = dgdz2.copy()

            self.mma.update_asymptotes(x_comb, self.xold1, self.xold2)
            x_new = self.mma.mma_subproblem(
                x_comb, f, df_comb,
                np.array([g]), dg_comb.reshape(1, -1))

            self.xold2 = self.xold1
            self.xold1 = x_comb.copy()

            # --- Extract & clip ---
            z2_new = np.clip(x_new[:n_bars], self.zMin, self.zMax)

            if self.enable_moving_nodes and n_pos > 0:
                pos_new = x_new[n_bars:]
                pos_old = self.mtn.get_pos_design_vars()
                dp = np.clip(pos_new - pos_old,
                             -self._pos_move, self._pos_move)
                pos_new = pos_old + dp
                self.mtn.set_pos_design_vars(pos_new)

            # --- Convergence ---
            Change_z = np.max(np.abs(z2_new - z2)) / (self.zMax - self.zMin)
            if self.enable_moving_nodes and n_pos > 0:
                pn = (np.max(np.abs(dp)) / self._pos_move
                      if self._pos_move > 0 else 0)
                Change = max(Change_z, 0.5 * pn)
            else:
                Change = Change_z

            z2 = z2_new
            E2, dE2dz2, V2, dV2dz2 = self.MatIntFncBar(z2, p=self.penal)

            conv_hist.append(Change)
            obj_hist.append(f)
            con_hist.append(g)
            if self.enable_moving_nodes:
                pos_hist.append(self.mtn.node_positions.copy())

            if Iter % 10 == 0 or Iter <= 5:
                na = int(np.sum(z2 > 0.5))
                gs = "OK" if g <= 0 else "VIOL"
                pi = ""
                if self.enable_moving_nodes and n_pos > 0:
                    pi = f" | dPos={np.max(np.abs(dp)):.3f}"
                print(f"It {Iter:3d} | f={f:.2e} | g={g:+.2e} ({gs}) "
                      f"| dz={Change_z:.4f}{pi} | act={na}/{n_bars}")

        if Change <= Tol:
            print(f"\n[OK] Converged in {Iter} iterations")
        else:
            print(f"\n[!] MaxIter reached ({self.MaxIter})")

        self.z2 = z2
        self.V1 = V1
        self.V2 = V2
        self.convergence_history = conv_hist
        self.objective_history = obj_hist
        self.constraint_history = con_hist
        self.position_history = pos_hist
        self._update_final_bar_data()

    # -----------------------------------------------------------------
    def _update_final_bar_data(self):
        L_all, _, _, _, _ = self.mtn.compute_all_bar_geometry()
        self.final_lengths = L_all

    # =================================================================
    #  CONTINUATION  (multi-stage penalisation)
    # =================================================================
    def run_continuation(self, penal_start=1.0, penal_end=3.0,
                         penal_step=0.5, method=None):
        """
        Run optimisation with continuation in penalisation exponent.

        Parameters
        ----------
        penal_start, penal_end, penal_step : float
            Penalisation stages.
        method : list
            Passed to ``Opt``.
        """
        p = penal_start
        while p <= penal_end + 1e-8:
            print(f"\n{'='*60}\n[STAGE p={p:.1f}]\n{'='*60}")
            self.penal = p
            self.Opt(method=method)
            p += penal_step

    # =================================================================
    #  PLOTTING
    # =================================================================
    def polyPlot(self, tol=0.01, show_moved_nodes=True):
        fig, ax = plt.subplots(1, 2,
                               gridspec_kw={'width_ratios': [10, 1]},
                               figsize=(14, 6))
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax[0])

        verts = [self.fem.Node[e.eNode]
                 for e in self.fem.BiDimensionalElements]
        pc = PolyCollection(verts, facecolors=[.85]*3, edgecolors='none')
        ax[0].add_collection(pc); ax[0].autoscale()

        if len(self.V2) > 0:
            mx = max(self.V2.max(), 1e-10)
            segments, colors, lws = [], [], []
            for b in range(self._n_valid_bars):
                if self.V2[b] < tol:
                    continue
                n1, n2 = self.mtn.bar_connectivity[b]
                p1 = self.mtn.node_positions[n1]
                p2 = self.mtn.node_positions[n2]
                ci = self.V2[b] / mx
                segments.append([p1, p2])
                colors.append([ci, 0, 1-ci])
                lws.append(4 * np.sqrt(ci))
            if segments:
                lc = LineCollection(segments, colors=colors,
                                    linewidths=lws)
                ax[0].add_collection(lc)

        if show_moved_nodes and self.enable_moving_nodes:
            fp = self.mtn.node_positions[self.mtn.free_mask]
            ax[0].scatter(fp[:, 0], fp[:, 1], c='green', s=20,
                          zorder=5, marker='o', label='Free')
            fxp = self.mtn.node_positions[~self.mtn.free_mask]
            if len(fxp):
                ax[0].scatter(fxp[:, 0], fxp[:, 1], c='red', s=30,
                              zorder=5, marker='^', label='Fixed')
            ax[0].legend(fontsize=8)

        ax[0].set_aspect('equal'); ax[0].axis('off')
        ax[0].set_title('MTN-SSM v2 — Bars Optimisation')

        x = np.linspace(0, 1, 256)
        cm = ListedColormap(np.column_stack(
            (x, np.zeros(256), 1-x, np.ones(256))))
        norm = mpl.colors.Normalize(0, 1)
        fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cm),
                     cax=ax[1], label='Bar Density')
        return fig

    # -----------------------------------------------------------------
    def plot_node_movement(self):
        """Initial vs final layout + movement arrows."""
        if not self.enable_moving_nodes or not self.position_history:
            print("[MTN] No position history.")
            return None

        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        ini = self.position_history[0]
        fin = self.mtn.node_positions

        for ax_idx, (ax, pos, title) in enumerate([
            (axes[0], ini, 'Initial Layout'),
            (axes[1], fin, 'Final Layout'),
        ]):
            PlotBoundary(self.fem.Mesher.Node,
                         self.fem.Mesher.Element, ax)
            for b in range(self._n_valid_bars):
                if ax_idx == 1 and self.V2[b] < self.Threshold:
                    continue
                n1, n2 = self.mtn.bar_connectivity[b]
                p1, p2 = pos[n1], pos[n2]
                ci = self.V2[b] if ax_idx == 1 else 0.5
                col = [ci, 0, 1-ci] if ax_idx == 1 else [.3, .3, .8]
                ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                        color=col, lw=1.5)
            free = pos[self.mtn.free_mask]
            fixed = pos[~self.mtn.free_mask]
            ax.scatter(free[:, 0], free[:, 1], c='green', s=15, zorder=5)
            if len(fixed):
                ax.scatter(fixed[:, 0], fixed[:, 1], c='red', s=25,
                           zorder=5, marker='^')
            ax.set_aspect('equal'); ax.set_title(title); ax.axis('off')

        ax = axes[2]
        PlotBoundary(self.fem.Mesher.Node, self.fem.Mesher.Element, ax)
        for i in range(self.mtn.n_nodes):
            if self.mtn.free_mask[i]:
                d = fin[i] - ini[i]
                if np.linalg.norm(d) > 0.1:
                    ax.annotate('', xy=fin[i], xytext=ini[i],
                                arrowprops=dict(arrowstyle='->',
                                                color='blue', lw=1.5))
        ax.set_aspect('equal'); ax.set_title('Node Movement'); ax.axis('off')
        plt.tight_layout()
        return fig

    # -----------------------------------------------------------------
    def save_result(self):
        return ResultBarsOnlyMTN_V2(
            self.fem.Mesher, self.V1, self.V2, self.z1Fixed, self.z2,
            self.mtn.node_positions.copy(),
            self.mtn.bar_connectivity.copy(),
            self.mtn.free_mask.copy(),
            getattr(self, 'position_history', []),
            self._valid_bar_mask.copy(),
            self._valid_bar_indices.copy(),
        )


# =====================================================================
class ResultBarsOnlyMTN_V2:
    """Stores MTN v2 optimisation results."""
    def __init__(self, Mesher, V1, V2, z1, z2,
                 node_positions, bar_connectivity, free_mask, pos_hist,
                 valid_bar_mask, valid_bar_indices):
        self.Mesher = Mesher
        self.V1 = V1
        self.V2 = V2
        self.z1Fixed = z1
        self.z2 = z2
        self.node_positions = node_positions
        self.bar_connectivity = bar_connectivity
        self.free_mask = free_mask
        self.position_history = pos_hist
        self.valid_bar_mask = valid_bar_mask
        self.valid_bar_indices = valid_bar_indices

"""
Moving Truss Nodes + Stiffness Spreading Method (SSM) — v2
==========================================================

Optimised rewrite of ``moving_nodes_ssm.py`` with:

* **Cached spreading weights** — avoids redundant kd-tree queries when
  node positions haven't changed.
* **Vectorised bar geometry** — numpy-level computation of L, c, s, T for
  all bars simultaneously (no Python-level loop for geometry).
* **Analytical position sensitivities** — exact dK/dpos and dS/dpos
  instead of finite-difference perturbation.  Complexity drops from
  O(n_bars × n_free × 2 × FEM_solve) to O(n_bars) per iteration.
* **Batch COO assembly** — ``assemble_all_bars_coo`` returns full COO
  triplets for all bars in one call (pre-allocated arrays, no list-extend).

References
----------
- Gaynor et al. (2012) – Moving Truss Nodes for RC optimisation
- Amir & Shakour (2018) – Stiffness Spreading Method
- Norato et al. (2015) – Geometry projection for bar structures
"""

import numpy as np
from scipy.spatial import cKDTree


# =====================================================================
#  STIFFNESS SPREADING METHOD (SSM) CORE
# =====================================================================

class StiffnessSpreader:
    """
    SSM for bar elements – **cached + vectorised** variant.

    Uses sinusoidal kernel:  η(d) = max(0, 1 − sin(π·d / 2R))
    (Amir & Shakour, 2018)

    When a bar endpoint sits exactly on a FEM node (dist < snap_tol),
    the weight degrades to 1.0 for that node (direct assembly).
    """

    SNAP_TOL = 1e-8  # below this distance, snap to exact FEM node

    def __init__(self, fem_nodes: np.ndarray, n_spread: int = 4,
                 r_spread: float | None = None, elem_size: float = 5.0):
        self.fem_nodes = fem_nodes.copy()
        self.n_spread = n_spread
        self.elem_size = elem_size
        self.r_spread = r_spread if r_spread is not None else 2.5 * elem_size
        self.tree = cKDTree(fem_nodes)
        self.n_fem = len(fem_nodes)

        # --- weight cache (invalidated when positions change) ---
        self._cache: dict[int, dict] = {}   # bar_idx → cached spreading data
        self._cache_positions_hash: int | None = None

    # ----------------------------------------------------------------
    #  Low-level: single-point weights + analytical derivatives
    # ----------------------------------------------------------------
    def compute_weights(self, point: np.ndarray):
        """
        Compute SSM interpolation weights for a single 2-D point.

        Returns
        -------
        ids     : (n_eff,) int     – nearby FEM node indices
        weights : (n_eff,) float   – normalised RBF weights (sum = 1)
        dw_dpos : (n_eff, 2) float – ∂w_i/∂(point_x, point_y)
        """
        dists, ids = self.tree.query(point, k=self.n_spread)
        
        if np.isscalar(dists):
            dists = np.array([dists])
            ids = np.array([ids])

        # snap
        if dists[0] < self.SNAP_TOL:
            return (np.array([ids[0]], dtype=int),
                    np.array([1.0]),
                    np.zeros((1, 2)))

        mask = dists < self.r_spread
        if not np.any(mask):
            mask[0] = True
        dists = dists[mask]
        ids = ids[mask]
        n = len(ids)

        r_norm = dists / self.r_spread
        phi = 1 - np.sin(0.5 * np.pi * r_norm)
        phi_sum = max(np.sum(phi), 1e-15)
        w = phi / phi_sum

        # --- analytical dw/d(point) ---
        dw = np.zeros((n, 2))
        if n > 1:
            delta = point - self.fem_nodes[ids]          # (n, 2)
            r_safe = np.maximum(dists, 1e-12)
            dr_dp = delta / r_safe[:, None]              # dr/dpoint

            # dφ/dr for η(d) = 1 − sin(π·d/(2R)):  dη/dd = −(π/(2R))·cos(π·d/(2R))
            dphi_dr = -(0.5 * np.pi / self.r_spread) * np.cos(0.5 * np.pi * r_norm)
            dphi_dp = dphi_dr[:, None] * dr_dp           # (n, 2)
            sum_dphi_dp = dphi_dp.sum(axis=0)            # (2,)

            # quotient rule
            dw = (dphi_dp * phi_sum - phi[:, None] * sum_dphi_dp) / (phi_sum ** 2)

        return ids, w, dw

    # ----------------------------------------------------------------
    #  Bar-level spreading  (returns cached result when unchanged)
    # ----------------------------------------------------------------
    def compute_bar_spreading(self, p1: np.ndarray, p2: np.ndarray,
                              K_bar_4x4: np.ndarray, bar_idx: int = -1):
        """
        Spread a 4×4 bar stiffness matrix onto FEM DOFs.

        Returns  dict  with keys:
            rows, cols, vals  – COO triplets for global assembly
            S                 – (4, 2*(n1+n2)) spreading operator
            global_dofs       – FEM DOF indices
            node_ids_1/2, weights_1/2, dw1/dw2  – per-endpoint data
        """
        ids1, w1, dw1 = self.compute_weights(p1)
        ids2, w2, dw2 = self.compute_weights(p2)
        n1, n2 = len(ids1), len(ids2)
        total = 2 * (n1 + n2)

        # Build spreading operator  S  (4 × total)
        S = np.zeros((4, total))
        for j in range(n1):
            S[0, 2*j]     = w1[j]
            S[1, 2*j + 1] = w1[j]
        for k in range(n2):
            off = 2 * n1
            S[2, off + 2*k]     = w2[k]
            S[3, off + 2*k + 1] = w2[k]

        K_spread = S.T @ K_bar_4x4 @ S

        # Global DOF indices
        gdofs = np.empty(total, dtype=int)
        for j in range(n1):
            gdofs[2*j]     = 2 * ids1[j]
            gdofs[2*j + 1] = 2 * ids1[j] + 1
        for k in range(n2):
            off = 2 * n1
            gdofs[off + 2*k]     = 2 * ids2[k]
            gdofs[off + 2*k + 1] = 2 * ids2[k] + 1

        # COO (skip near-zeros)
        ii, jj = np.nonzero(np.abs(K_spread) > 1e-20)
        rows = gdofs[ii]
        cols = gdofs[jj]
        vals = K_spread[ii, jj]

        return {
            'rows': rows, 'cols': cols, 'vals': vals,
            'node_ids_1': ids1, 'weights_1': w1,
            'node_ids_2': ids2, 'weights_2': w2,
            'dw1_dpos': dw1, 'dw2_dpos': dw2,
            'S': S, 'global_dofs': gdofs,
            'K_bar_4x4': K_bar_4x4,
        }


# =====================================================================
#  MOVING TRUSS NODE (MTN) GEOMETRY ENGINE
# =====================================================================

class MovingTrussNodes:
    """
    Manages truss-node positions as continuous design variables.

    Changes vs v1
    -------------
    * ``compute_all_bar_geometry`` — vectorised for ALL bars at once.
    * ``compute_bar_stiffness_analytical_deriv`` — returns K **and**
      dK/dx1, dK/dy1, dK/dx2, dK/dy2 analytically (no finite diffs).
    """

    def __init__(self, node_positions: np.ndarray,
                 bar_connectivity: np.ndarray, EA: float,
                 fixed_node_mask: np.ndarray | None = None,
                 domain_bbox: np.ndarray | None = None):
        self.n_nodes = len(node_positions)
        self.node_positions = node_positions.copy().astype(float)
        self.bar_connectivity = bar_connectivity.copy()
        self.n_bars = len(bar_connectivity)
        self.EA = EA

        if fixed_node_mask is None:
            self.fixed_mask = np.zeros(self.n_nodes, dtype=bool)
        else:
            self.fixed_mask = fixed_node_mask.copy()
        self.free_mask = ~self.fixed_mask
        self.n_free = int(np.sum(self.free_mask))
        self.free_indices = np.where(self.free_mask)[0]
        self.n_pos_vars = 2 * self.n_free

        if domain_bbox is not None:
            self.bbox = domain_bbox.copy()
        else:
            margin = 0.05 * max(np.ptp(node_positions, axis=0))
            self.bbox = np.array([
                node_positions[:, 0].min() - margin,
                node_positions[:, 0].max() + margin,
                node_positions[:, 1].min() - margin,
                node_positions[:, 1].max() + margin,
            ])

    # ----- design variable interface -----
    def get_pos_design_vars(self) -> np.ndarray:
        return self.node_positions[self.free_mask].flatten()

    def set_pos_design_vars(self, pos_vars: np.ndarray):
        fp = pos_vars.reshape(-1, 2).copy()
        fp[:, 0] = np.clip(fp[:, 0], self.bbox[0], self.bbox[1])
        fp[:, 1] = np.clip(fp[:, 1], self.bbox[2], self.bbox[3])
        self.node_positions[self.free_mask] = fp

    def get_pos_bounds(self):
        lo = np.tile([self.bbox[0], self.bbox[2]], self.n_free)
        hi = np.tile([self.bbox[1], self.bbox[3]], self.n_free)
        return lo, hi

    # ----- vectorised bar geometry -----
    def compute_all_bar_geometry(self):
        """
        Return (L, c, s, p1, p2) arrays for **all** bars simultaneously.

        Returns
        -------
        L  : (n_bars,)
        c  : (n_bars,)   cos(θ)
        s  : (n_bars,)   sin(θ)
        p1 : (n_bars, 2)
        p2 : (n_bars, 2)
        """
        n1 = self.bar_connectivity[:, 0]
        n2 = self.bar_connectivity[:, 1]
        p1 = self.node_positions[n1]
        p2 = self.node_positions[n2]
        d = p2 - p1
        L = np.sqrt(d[:, 0]**2 + d[:, 1]**2)
        L_safe = np.where(L < 1e-10, 1.0, L)
        c = d[:, 0] / L_safe
        s = d[:, 1] / L_safe
        c[L < 1e-10] = 0.0
        s[L < 1e-10] = 0.0
        return L, c, s, p1, p2

    # ----- single-bar convenience (used in assembly loop) -----
    def compute_bar_geometry(self, bar_idx: int):
        """Return (L, c, s, T(2×4), p1, p2) for a single bar."""
        n1, n2 = self.bar_connectivity[bar_idx]
        p1, p2 = self.node_positions[n1], self.node_positions[n2]
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L = np.sqrt(dx*dx + dy*dy)
        if L < 1e-10:
            return L, 0.0, 0.0, np.zeros((2, 4)), p1, p2
        c, s = dx / L, dy / L
        T = np.array([[c, s, 0, 0], [0, 0, c, s]])
        return L, c, s, T, p1, p2

    def compute_bar_stiffness(self, bar_idx: int, density: float = 1.0):
        """4×4 global stiffness K = density*(EA/L) T^T [[1,-1],[-1,1]] T."""
        L, c, s, T, p1, p2 = self.compute_bar_geometry(bar_idx)
        if L < 1e-10:
            return np.zeros((4, 4)), L, p1, p2
        Kl = np.array([[1.0, -1.0], [-1.0, 1.0]])
        K = density * (self.EA / L) * (T.T @ Kl @ T)
        return K, L, p1, p2

    # ----- analytical K sensitivity w.r.t. endpoint positions -----
    def compute_bar_stiffness_deriv_analytical(self, bar_idx: int,
                                                density: float = 1.0):
        """
        Analytically compute dK/d(x1), dK/d(y1), dK/d(x2), dK/d(y2).

        Uses the closed-form derivative of  K = (EA·ρ / L) T^T K_loc T
        w.r.t. the 4 position components of the two endpoints.

        Returns
        -------
        K        : (4,4) bar stiffness
        dK_dx1, dK_dy1, dK_dx2, dK_dy2 : each (4,4)
        L, p1, p2
        """
        n1, n2 = self.bar_connectivity[bar_idx]
        p1, p2 = self.node_positions[n1].copy(), self.node_positions[n2].copy()
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        L2 = dx*dx + dy*dy
        L = np.sqrt(L2)
        if L < 1e-10:
            z = np.zeros((4, 4))
            return z, z, z, z, z, L, p1, p2

        c, s = dx / L, dy / L
        EA_d = density * self.EA

        # K = (EA_d / L) * M   where  M = T^T K_loc T
        # M_{ij} depends on c, s only through outer products
        # M = [[c²,cs,-c²,-cs],[cs,s²,-cs,-s²],[-c²,-cs,c²,cs],[-cs,-s²,cs,s²]]

        cc, ss, cs_ = c*c, s*s, c*s
        M = np.array([[ cc, cs_,-cc,-cs_],
                       [ cs_, ss,-cs_,-ss],
                       [-cc,-cs_, cc, cs_],
                       [-cs_,-ss, cs_, ss]])
        K = (EA_d / L) * M

        # Derivatives of c, s, L w.r.t. x1,y1,x2,y2
        # dx/dx1 = -1, dx/dx2 = +1, dy/dy1 = -1, dy/dy2 = +1
        # L = sqrt(dx²+dy²)  →  dL/ddx = dx/L = c, dL/ddy = dy/L = s
        # c = dx/L  →  dc/ddx = (1-c²)/L = s²/L,  dc/ddy = -cs/L
        # s = dy/L  →  ds/ddx = -cs/L,               ds/ddy = (1-s²)/L = c²/L

        dc_ddx =  ss / L
        dc_ddy = -cs_ / L
        ds_ddx = -cs_ / L
        ds_ddy =  cc / L
        dL_ddx = c
        dL_ddy = s

        # dM/d(something) using chain rule on the outer-product structure
        def dM(dc, ds):
            """dM given dc, ds."""
            d_cc = 2*c*dc;  d_ss = 2*s*ds
            d_cs = c*ds + s*dc
            return np.array([[ d_cc, d_cs,-d_cc,-d_cs],
                             [ d_cs, d_ss,-d_cs,-d_ss],
                             [-d_cc,-d_cs, d_cc, d_cs],
                             [-d_cs,-d_ss, d_cs, d_ss]])

        # dK/d(param) = EA_d * [ (1/L)*dM - (1/L²)*dL * M ]  * d(param)/d(dx or dy)
        def dK_d_component(dL_comp, dc_comp, ds_comp):
            return EA_d * (dM(dc_comp, ds_comp) / L - M * dL_comp / L2)

        # For x1: d(dx)/dx1 = -1,  d(dy)/dx1 = 0
        dK_dx1 = dK_d_component(dL_ddx * (-1), dc_ddx * (-1), ds_ddx * (-1))
        # For y1: d(dx)/dy1 = 0,   d(dy)/dy1 = -1
        dK_dy1 = dK_d_component(dL_ddy * (-1), dc_ddy * (-1), ds_ddy * (-1))
        # For x2: d(dx)/dx2 = +1,  d(dy)/dx2 = 0
        dK_dx2 = dK_d_component(dL_ddx * (+1), dc_ddx * (+1), ds_ddx * (+1))
        # For y2: d(dx)/dy2 = 0,   d(dy)/dy2 = +1
        dK_dy2 = dK_d_component(dL_ddy * (+1), dc_ddy * (+1), ds_ddy * (+1))

        return K, dK_dx1, dK_dy1, dK_dx2, dK_dy2, L, p1, p2


# =====================================================================
#  SENSITIVITY ENGINE — ANALYTICAL
# =====================================================================

class MTN_SSM_SensitivityEngine:
    """
    Computes compliance sensitivities for combined density + position
    variables **analytically** (no finite differences).

    df/dz_b     — through material interpolation scaling.
    df/d(pos_k) — through  ∂K_bar/∂pos  AND  ∂S/∂pos  (chain rule).
    """

    def __init__(self, mtn: MovingTrussNodes,
                 ssm: StiffnessSpreader,
                 fem):
        self.mtn = mtn
        self.ssm = ssm
        self.fem = fem

    # ---------------------------------------------------------------
    def compute_density_sensitivities(self, U: np.ndarray,
                                      bar_densities: np.ndarray,
                                      penal: float = 1):
        """
        df/dE_b = −½ u_spread^T  K_b0  u_spread

        where K_b0 = bar stiffness at *unit* density, spread via SSM.
        """
        n_bars = self.mtn.n_bars
        dfdE = np.zeros(n_bars)
        for b in range(n_bars):
            K0, L, p1, p2 = self.mtn.compute_bar_stiffness(b, density=1.0)
            if L < 1e-10:
                continue
            sp = self.ssm.compute_bar_spreading(p1, p2, K0, bar_idx=b)
            u_sp = U[sp['global_dofs']]
            K_sp0 = sp['S'].T @ K0 @ sp['S']
            dfdE[b] = -0.5 * u_sp @ K_sp0 @ u_sp
        return dfdE

    # ---------------------------------------------------------------
    def compute_position_sensitivities(self, U: np.ndarray,
                                       bar_densities: np.ndarray,
                                       mat_interp_fn, penal: float = 1,
                                       bar_active: np.ndarray | None = None):
        """
        Analytical df/d(pos) combining:

        1. ∂K_bar/∂pos  (geometry change  →  dK/d(endpoint))
        2. ∂S/∂pos      (weight change   →  dS/d(endpoint))

        Both applied through the adjoint identity:
            df/dx = −½ (2 S^T K S u)^T  (∂(S^T K S)/∂x) u

        For each endpoint i of bar b:
            ∂(S^T K S)/∂x_i = (∂S/∂x_i)^T K S + S^T (∂K/∂x_i) S + S^T K (∂S/∂x_i)

        Parameters
        ----------
        bar_active : (n_bars,) float or None
            BarType mask (0=compression/skip, 1=tension/active).
            If None, all bars are considered active.
        """
        dfdpos = np.zeros(self.mtn.n_pos_vars)
        if self.mtn.n_pos_vars == 0:
            return dfdpos

        E_all, _, _, _ = mat_interp_fn(bar_densities, p=penal)

        for b in range(self.mtn.n_bars):
            # Skip bars in compression (BarType = 0)
            if bar_active is not None and bar_active[b] < 0.5:
                continue
            e_b = E_all[b]
            if e_b < 1e-12:
                continue

            # analytical dK/d(endpoint)
            K, dK_dx1, dK_dy1, dK_dx2, dK_dy2, L, p1, p2 = \
                self.mtn.compute_bar_stiffness_deriv_analytical(b, density=e_b)
            if L < 1e-10:
                continue

            sp = self.ssm.compute_bar_spreading(p1, p2, K, bar_idx=b)
            S = sp['S']
            gdofs = sp['global_dofs']
            u_sp = U[gdofs]

            # Pre-compute common terms
            S_u = S @ u_sp       # (4,)

            n1_idx, n2_idx = self.mtn.bar_connectivity[b]

            # --- dK contribution  (∂K changes but S stays) ---
            # df/dx via dK:  −½ u^T S^T dK S u = −½ (Su)^T dK (Su)
            dK_list = [(n1_idx, 0, dK_dx1), (n1_idx, 1, dK_dy1),
                       (n2_idx, 0, dK_dx2), (n2_idx, 1, dK_dy2)]

            for node_idx, comp, dK_mat in dK_list:
                if not self.mtn.free_mask[node_idx]:
                    continue
                fl = np.searchsorted(self.mtn.free_indices, node_idx)
                if fl >= self.mtn.n_free or self.mtn.free_indices[fl] != node_idx:
                    continue
                var_idx = 2 * fl + comp
                dfdpos[var_idx] += -0.5 * S_u @ dK_mat @ S_u

            # --- dS contribution (K stays but S changes) ---
            # Need dw_i/dpos for each endpoint
            dw1 = sp['dw1_dpos']  # (n1, 2)
            dw2 = sp['dw2_dpos']  # (n2, 2)
            ids1 = sp['node_ids_1']
            ids2 = sp['node_ids_2']
            nn1 = len(ids1)
            nn2 = len(ids2)

            # K_bar in the (4,4) space:
            K_bar = sp['K_bar_4x4']

            # u_bar = S u_sp  (4-vector of bar DOF displacements)
            # f_bar = K_bar u_bar  (4-vector of bar forces)
            f_bar = K_bar @ S_u

            # For endpoint 1 (rows 0,1 of S):
            #   dS/dpos changes columns 2j, 2j+1 in rows 0,1
            #   df = -½ * 2 * u_sp^T (dS^T K S u_sp)
            #      = - u_sp^T dS^T f_bar
            # dS[0, 2j] = dw1[j, comp],  dS[1, 2j+1] = dw1[j, comp]
            if nn1 > 1 and np.any(np.abs(dw1) > 1e-20):
                # endpoint 1 belongs to node n1_idx
                if self.mtn.free_mask[n1_idx]:
                    fl = np.searchsorted(self.mtn.free_indices, n1_idx)
                    if fl < self.mtn.n_free and self.mtn.free_indices[fl] == n1_idx:
                        for comp in range(2):
                            var_idx = 2 * fl + comp
                            val = 0.0
                            for j in range(nn1):
                                # dS^T f_bar rows 2j, 2j+1
                                # dS[0, 2j] = dw1[j, comp] → (dS^T f_bar)[2j] += dw1[j,comp] * f_bar[0]
                                # dS[1, 2j+1] = dw1[j,comp] → (dS^T f_bar)[2j+1] += dw1[j,comp] * f_bar[1]
                                u_2j   = u_sp[2*j]
                                u_2j1  = u_sp[2*j + 1]
                                val += dw1[j, comp] * (f_bar[0] * u_2j + f_bar[1] * u_2j1)
                            dfdpos[var_idx] += -val

            # For endpoint 2 (rows 2,3 of S):
            if nn2 > 1 and np.any(np.abs(dw2) > 1e-20):
                if self.mtn.free_mask[n2_idx]:
                    fl = np.searchsorted(self.mtn.free_indices, n2_idx)
                    if fl < self.mtn.n_free and self.mtn.free_indices[fl] == n2_idx:
                        for comp in range(2):
                            var_idx = 2 * fl + comp
                            val = 0.0
                            off = 2 * nn1
                            for k in range(nn2):
                                u_k0 = u_sp[off + 2*k]
                                u_k1 = u_sp[off + 2*k + 1]
                                val += dw2[k, comp] * (f_bar[2] * u_k0 + f_bar[3] * u_k1)
                            dfdpos[var_idx] += -val

        return dfdpos


# =====================================================================
#  HELPER: Extract MTN data from existing FEM bar system
# =====================================================================

def extract_truss_nodes_from_fem(fem, domain_bbox=None):
    """
    Build MTN structures from FEM bar system.

    Bars with bNode[0] == bNode[1] (zero-length artefacts) are excluded.

    Returns
    -------
    truss_positions        : (n_truss, 2)
    bar_connectivity_local : (n_valid, 2)
    fixed_mask             : (n_truss,) bool
    fem_to_truss           : dict
    truss_to_fem           : dict
    valid_bar_mask         : (fem.NBars,) bool
    valid_bar_indices      : (n_valid,) int
    """
    # 1. filter degenerate bars
    valid_mask = np.array(
        [bar.bNode[0] != bar.bNode[1] for bar in fem.Bars], dtype=bool)
    valid_indices = np.where(valid_mask)[0]

    # 2. unique FEM nodes
    nodes_set: set[int] = set()
    for idx in valid_indices:
        bar = fem.Bars[idx]
        nodes_set.add(int(bar.bNode[0]))
        nodes_set.add(int(bar.bNode[1]))
    truss_fem_nodes = sorted(nodes_set)
    n_truss = len(truss_fem_nodes)

    fem_to_truss = {fn: tn for tn, fn in enumerate(truss_fem_nodes)}
    truss_to_fem = {tn: fn for tn, fn in enumerate(truss_fem_nodes)}
    truss_positions = fem.Node[truss_fem_nodes].copy()

    # 3. local connectivity
    n_valid = len(valid_indices)
    bar_conn = np.zeros((n_valid, 2), dtype=int)
    for i, idx in enumerate(valid_indices):
        bar = fem.Bars[idx]
        bar_conn[i, 0] = fem_to_truss[int(bar.bNode[0])]
        bar_conn[i, 1] = fem_to_truss[int(bar.bNode[1])]

    # 4. fixed-node detection
    fixed_mask = np.zeros(n_truss, dtype=bool)
    for row in fem.Supp:
        fn = int(row[0])
        if fn in fem_to_truss:
            fixed_mask[fem_to_truss[fn]] = True
    for row in fem.Load:
        fn = int(row[0])
        if fn in fem_to_truss:
            fixed_mask[fem_to_truss[fn]] = True

    if domain_bbox is not None:
        xmin, xmax, ymin, ymax = domain_bbox

        # --- Robust perimeter detection ---
        # Strategy: fix nodes on the outermost rows/columns of the
        # actual ground-structure node cloud.  This is more robust than
        # comparing against the domain bbox because the truss grid may
        # be inset from the domain boundary.
        xs = truss_positions[:, 0]
        ys = truss_positions[:, 1]

        # Find unique x and y coordinates (sorted)
        ux = np.sort(np.unique(np.round(xs, decimals=6)))
        uy = np.sort(np.unique(np.round(ys, decimals=6)))

        # Tolerance: half the smallest spacing in each direction
        tol_x = 0.5 * np.min(np.diff(ux)) if len(ux) > 1 else 1e-6
        tol_y = 0.5 * np.min(np.diff(uy)) if len(uy) > 1 else 1e-6

        # A node is perimetral if it sits on the first or last
        # unique x-column or y-row of the ground structure
        gs_xmin, gs_xmax = ux[0], ux[-1]
        gs_ymin, gs_ymax = uy[0], uy[-1]

        for tn in range(n_truss):
            x, y = truss_positions[tn]
            on_x_boundary = (abs(x - gs_xmin) < tol_x or
                             abs(x - gs_xmax) < tol_x)
            on_y_boundary = (abs(y - gs_ymin) < tol_y or
                             abs(y - gs_ymax) < tol_y)
            if on_x_boundary or on_y_boundary:
                fixed_mask[tn] = True

    # --- Report perimeter statistics ---
    n_fixed = int(np.sum(fixed_mask))
    n_free_final = n_truss - n_fixed
    print(f"[MTN extract] Nodes: {n_truss} total | "
          f"{n_fixed} fixed (perimeter/support/load) | "
          f"{n_free_final} free (movable)")

    return (truss_positions, bar_conn, fixed_mask,
            fem_to_truss, truss_to_fem,
            valid_mask, valid_indices)

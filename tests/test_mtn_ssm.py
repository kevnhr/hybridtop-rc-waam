"""
Comprehensive test suite for the corrected MTN + SSM implementation.

Tests:
  T1  – extract_truss_nodes_from_fem: degenerate bar filtering
  T2  – StiffnessSpreader: weights, snap-to-node, partition of unity
  T3  – Weight derivative accuracy (finite differences)
  T4  – SSM assembly reproduces standard FEM (on-mesh bars)
  T5  – MovingTrussNodes: geometry, stiffness, bounds
"""
import sys, pickle, time
import numpy as np

# ---- boiler-plate for pickle import ----
import hybridmesherpy.hybridmesher as polytrussmesher
sys.modules['polytrussmesher'] = polytrussmesher
sys.modules['polytrussmesher.polytrussmesher'] = polytrussmesher

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.moving_nodes_ssm import (
    StiffnessSpreader, MovingTrussNodes, MTN_SSM_SensitivityEngine,
    extract_truss_nodes_from_fem,
)

# ==================================================================
# LOAD REAL MESH
# ==================================================================
mesh_file = r'savedMeshersHybridMesher_new\HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16.pickle'
with open(mesh_file, 'rb') as f:
    hr = pickle.load(f)

N, E, Su, Lo, B = hr.get()
if isinstance(E, list):
    E = [np.array(e, dtype=int) for e in E]
if isinstance(B, list):
    B = np.array(B, dtype=int)


class _CM:
    def __init__(s, N, E, Su, L, B):
        s.Node = N; s.Element = E; s.Supp = Su; s.Load = L; s.Bars = B
    def get(s):
        return s.Node, s.Element, s.Supp, s.Load, s.Bars


m = _CM(N, E, Su, Lo, B)
for i in range(len(m.Load)):
    if m.Load[i, 1] != 0:
        m.Load[i, 1] *= 34_000
    if m.Load[i, 2] != 0:
        m.Load[i, 2] *= 34_000

Ec = 22000 * ((48) / 10) ** 0.3
Et = 0.025 * Ec
As = np.pi * 16 * 2

fem = FiniteElementStructure(m, Nu0=0.2, Ec=Ec, Et=Et, Es=200000, As=As, thickness=100)

bbox = np.array([np.min(fem.Node[:, 0]), np.max(fem.Node[:, 0]),
                 np.min(fem.Node[:, 1]), np.max(fem.Node[:, 1])])

PASS = 0
FAIL = 0

def check(label, cond, info=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {label}")
    else:
        FAIL += 1
        print(f"  [FAIL] {label}  {info}")


# ==================================================================
print("\n" + "=" * 60)
print("T1: extract_truss_nodes_from_fem (degenerate filtering)")
print("=" * 60)

out = extract_truss_nodes_from_fem(fem, bbox)
truss_pos, bar_conn, fixed_mask, f2t, t2f, valid_mask, valid_idx = out

n_degen = int(np.sum(~valid_mask))
n_valid = int(np.sum(valid_mask))

print(f"  Total FEM bars: {fem.NBars}")
print(f"  Degenerate (filtered): {n_degen}")
print(f"  Valid bars: {n_valid}")
print(f"  Truss nodes: {len(truss_pos)}")
print(f"  Fixed nodes: {int(np.sum(fixed_mask))}")
print(f"  Free nodes:  {int(np.sum(~fixed_mask))}")

check("T1a: some degenerate bars detected", n_degen > 0)
check("T1b: valid bar count consistent", n_valid == len(valid_idx))
check("T1c: bar_conn shape", bar_conn.shape == (n_valid, 2))

# All valid bars must have distinct endpoints in truss-local space
all_distinct = np.all(bar_conn[:, 0] != bar_conn[:, 1])
check("T1d: all valid bars have distinct truss-node endpoints", all_distinct)

# Fixed nodes > 0 (boundary nodes should be caught with tol=1e-3)
check("T1e: fixed nodes detected", int(np.sum(fixed_mask)) > 0,
      f"got {int(np.sum(fixed_mask))}")

# Valid bar lengths > 0
valid_lens = np.array([fem.Bars[i].l for i in valid_idx])
check("T1f: all valid bars have L > 0",
      np.all(valid_lens > 1e-6),
      f"min L = {np.min(valid_lens):.6e}")


# ==================================================================
print("\n" + "=" * 60)
print("T2: StiffnessSpreader – weights & snap-to-node")
print("=" * 60)

ssm = StiffnessSpreader(fem.Node, n_spread=4, r_spread=2.5 * 5.0, elem_size=5.0)

# 2a: Point exactly on a FEM node → snap → weight=1
p_on = fem.Node[100].copy()
ids, w, dw = ssm.compute_weights(p_on)
check("T2a: snap to node → 1 neighbor", len(ids) == 1)
check("T2b: snap weight = 1", abs(w[0] - 1.0) < 1e-12)
check("T2c: snap dw = 0", np.max(np.abs(dw)) < 1e-12)

# 2d: Point slightly off a FEM node → partition of unity
p_off = fem.Node[100].copy() + np.array([0.5, 0.3])
ids2, w2, dw2 = ssm.compute_weights(p_off)
check("T2d: off-node partition of unity", abs(np.sum(w2) - 1.0) < 1e-12,
      f"sum(w) = {np.sum(w2):.15e}")
check("T2e: off-node has >1 neighbor", len(ids2) > 1)


# ==================================================================
print("\n" + "=" * 60)
print("T3: Weight derivative accuracy (finite differences)")
print("=" * 60)

p_test = fem.Node[500].copy() + np.array([1.2, 0.8])
ids_t, w_t, dw_t = ssm.compute_weights(p_test)

eps = 1e-6
max_err = 0.0
for comp in range(2):
    pp = p_test.copy(); pp[comp] += eps
    pm = p_test.copy(); pm[comp] -= eps
    _, wp, _ = ssm.compute_weights(pp)
    _, wm, _ = ssm.compute_weights(pm)
    dw_fd = (wp - wm) / (2 * eps)
    err = np.max(np.abs(dw_t[:, comp] - dw_fd))
    max_err = max(max_err, err)

print(f"  Max derivative error: {max_err:.4e}")
check("T3a: dw/dpos accurate (tol=1e-4)", max_err < 1e-4,
      f"err={max_err:.4e}")


# ==================================================================
print("\n" + "=" * 60)
print("T4: SSM assembly reproduces standard FEM (on-mesh bars)")
print("=" * 60)

# --- Reference: build K manually from FEM data INCLUDING bars ---
# Standard FEM doesn't include bars in k2 for linear analysis because 
# update_k sets k2 = Ke * BarType where BarType is 0 at start.
# So we build our own reference WITH bars to compare against SSM.

z1 = np.ones(fem.NElem)
z2_all = np.ones(fem.NBars)

# First do a linear solve to populate k1 (concrete stiffness)
fem.FEAnalysis(np.append(z1, z2_all))

# Build reference K manually: concrete + valid bars directly
from scipy import sparse
from scipy.sparse.linalg import spsolve

# Concrete part
k1_ref = fem.k1 * z1[fem.e1]
rows_ref = list(fem.i1)
cols_ref = list(fem.j1)
vals_ref = list(k1_ref)

# Add valid bars directly (using their standard DOFs, no SSM)
for idx in valid_idx:
    bar = fem.Bars[idx]
    if bar.l < 1e-10:
        continue
    Ke = bar.Ke  # Already computed from LocalKBars
    eDof = np.append([2 * bar.bNode], [2 * bar.bNode + 1],
                     axis=0).reshape((4, 1), order='F')
    I = np.repeat(eDof, 4, axis=1)
    J = I.T
    rows_ref.extend(I.flatten(order='F'))
    cols_ref.extend(J.flatten(order='F'))
    vals_ref.extend(Ke.flatten(order='F'))

K_ref = sparse.csr_matrix((vals_ref, (rows_ref, cols_ref)),
                           shape=(2 * fem.NNode, 2 * fem.NNode))
Kf_ref = K_ref[fem.FreeDofs, :][:, fem.FreeDofs]
U_ref = np.zeros(2 * fem.NNode)
U_ref[fem.FreeDofs] = spsolve(Kf_ref, fem.F[fem.FreeDofs])
f_ref = 0.5 * np.dot(fem.F, U_ref)
print(f"  Reference compliance (direct + bars): {f_ref:.4e}")

# --- SSM assembly (bars on-mesh, no movement) ---
# Concrete part: use k1 from the analysis just done
k1_vals = fem.k1 * z1[fem.e1]
rows = list(fem.i1)
cols = list(fem.j1)
vals = list(k1_vals)

# SSM engine for valid bars only
mtn = MovingTrussNodes(truss_pos, bar_conn, fem.EA,
                       fixed_node_mask=fixed_mask, domain_bbox=bbox)
ssm4 = StiffnessSpreader(fem.Node, n_spread=4, r_spread=2.5 * 5.0, elem_size=5.0)

n_spread_ok = 0
n_assembled = 0
n_spread_total = n_valid
for b in range(n_valid):
    K_bar, L, p1, p2 = mtn.compute_bar_stiffness(b, density=1.0)
    if L < 1e-10:
        continue
    # In the MTN optimizer, ALL valid bars are assembled (BarType is handled
    # by the nonlinear loop separately). Here we assemble all of them.
    sp = ssm4.compute_bar_spreading(p1, p2, K_bar, bar_idx=b)
    rows.extend(sp['rows'])
    cols.extend(sp['cols'])
    vals.extend(sp['vals'])
    n_assembled += 1
    # Count how many bars used multi-node spreading (vs snap)
    if len(sp['node_ids_1']) > 1 or len(sp['node_ids_2']) > 1:
        n_spread_ok += 1

print(f"  Bars assembled via SSM: {n_assembled}/{n_valid}")
print(f"  Of which multi-node spread: {n_spread_ok}")
print(f"  (Snap-to-node means exact FEM assembly → expected when on mesh)")

K_ssm = sparse.csr_matrix((vals, (rows, cols)),
                           shape=(2 * fem.NNode, 2 * fem.NNode))
Kf = K_ssm[fem.FreeDofs, :][:, fem.FreeDofs]
U_ssm = np.zeros(2 * fem.NNode)
U_ssm[fem.FreeDofs] = spsolve(Kf, fem.F[fem.FreeDofs])
f_ssm = 0.5 * np.dot(fem.F, U_ssm)
print(f"  SSM compliance:                {f_ssm:.4e}")

rel_err = abs(f_ssm - f_ref) / abs(f_ref)
print(f"  Relative error: {rel_err:.4e}")

check("T4a: bars assembled > 0", n_assembled > 0,
      f"{n_assembled}/{n_valid}")
check("T4b: SSM compliance matches ref (<5%)", rel_err < 0.05,
      f"err={rel_err:.4e}")
check("T4c: SSM compliance matches ref (<1%)", rel_err < 0.01,
      f"err={rel_err:.4e}")

# Displacement comparison
disp_err = np.max(np.abs(U_ssm - U_ref)) / max(np.max(np.abs(U_ref)), 1e-15)
print(f"  Max displacement relative error: {disp_err:.4e}")
check("T4d: displacement match (<5%)", disp_err < 0.05,
      f"err={disp_err:.4e}")


# ==================================================================
print("\n" + "=" * 60)
print("T5: MovingTrussNodes – geometry & stiffness")
print("=" * 60)

# 5a: Bar geometry for a valid bar
L0, c0, s0, T0, p1_0, p2_0 = mtn.compute_bar_geometry(0)
check("T5a: valid bar has L > 0", L0 > 1e-6, f"L={L0:.6e}")

# 5b: Bar stiffness is symmetric PSD
K0, _, _, _ = mtn.compute_bar_stiffness(0, density=1.0)
sym_err = np.max(np.abs(K0 - K0.T))
eigvals = np.linalg.eigvalsh(K0)
check("T5b: K symmetric", sym_err < 1e-12, f"err={sym_err:.4e}")
check("T5c: K positive semi-definite", np.all(eigvals >= -1e-10),
      f"min_eig={np.min(eigvals):.4e}")

# 5d: Position design variable round-trip
pos0 = mtn.get_pos_design_vars().copy()
mtn.set_pos_design_vars(pos0)
pos1 = mtn.get_pos_design_vars()
check("T5d: pos round-trip", np.max(np.abs(pos0 - pos1)) < 1e-12)

# 5e: Bounds
lo, hi = mtn.get_pos_bounds()
check("T5e: lo < hi", np.all(lo < hi))


# ==================================================================
print("\n" + "=" * 60)
print(f"SUMMARY:  {PASS} PASS  /  {FAIL} FAIL")
print("=" * 60)

sys.exit(0 if FAIL == 0 else 1)

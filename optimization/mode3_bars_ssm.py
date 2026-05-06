"""
Mode 3: Bars-only size + shape optimisation with SSM  [PRIMARY METHOD]
=======================================================================
Design variables:
  z2  — bar cross-section densities  (size optimisation)
  x^p — truss node positions         (shape optimisation via MTN)

Optimizer  : BarsOnlyTopMTN (MMA + Moving Truss Nodes + Stiffness Spreading)
Sensitivities : Analytical (no finite differences, ~100x faster than v1)
Material   : modified_vts_penalization — Jewett Eq. 51, m = 0.16 (WAAM-adapted)

References
----------
- Gaynor et al. (2013)  — bilinear hybrid TO framework
- Wei, Ma, Wang (2014)  — Stiffness Spreading Method (SSM)
- Jewett (2024 MIT)     — Moving nodes + SSM + modified interpolation (Eq. 51)
"""

import os
import sys
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt

# Ensure project root is importable when this file is run directly
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Pickle compatibility patch for legacy mesh files
import hybridmesherpy.hybridmesher as _compat_mesher
sys.modules.setdefault('polytrussmesher', _compat_mesher)
sys.modules.setdefault('polytrussmesher.polytrussmesher', _compat_mesher)

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_mtn_optimizer import BarsOnlyTopMTN
from hybridtoppy import matIntFncBar

# Default mesh (cantilever 500x100 mm, 5 mm elements, 16x16 truss grid)
_DEFAULT_MESH = 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16'


def run(config: dict) -> None:
    """Run Mode 3 optimisation with the given configuration dictionary.

    Parameters accepted from config (all optional — defaults match the
    primary WAAM beam configuration from the methodology):
        MESH_FILE           str   mesh base name (without path/extension)
        BEAM_LENGTH         float beam in-plane length [mm]
        BEAM_DEPTH          float beam in-plane depth [mm]
        BEAM_THICKNESS      float beam out-of-plane width [mm]
        STEEL_FRAC          float target steel volume fraction (e.g. 0.008 = 0.8%)
        LOAD_P              float point load magnitude [N]
        BAR_DIAMETER        float reference bar diameter d0 [mm]
        ELEMENT_SIZE        float nominal FEM element size [mm]
        ENABLE_MOVING_NODES bool  activate Moving Truss Nodes (shape optimisation)
        N_SPREAD            int   FEM nodes per bar endpoint for SSM radius
        POS_MOVE_LIMIT      float max position change per iteration / domain diagonal
        OUTPUT_DIR          str   root output directory
    """
    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    mesh_name     = config.get('MESH_FILE') or _DEFAULT_MESH
    beam_length   = config.get('BEAM_LENGTH', 500.0)
    beam_depth    = config.get('BEAM_DEPTH', 100.0)
    thickness     = config.get('BEAM_THICKNESS', 100.0)
    max_steel_frac = config.get('STEEL_FRAC', 0.008)
    load_p        = config.get('LOAD_P', 34000.0)
    bar_diameter  = config.get('BAR_DIAMETER', 8.0)
    element_size  = config.get('ELEMENT_SIZE', 5.0)
    enable_mtn    = config.get('ENABLE_MOVING_NODES', True)
    n_spread      = config.get('N_SPREAD', 4)
    pos_limit     = config.get('POS_MOVE_LIMIT', 0.03)
    output_dir    = os.path.join(config.get('OUTPUT_DIR', 'results'), 'mode3_bars_ssm')

    # Continuation schedule (penalisation p stays at 1 for WAAM — linear interpolation)
    penal_start, penal_end, penal_step = 1, 1, 0.5
    V_fs = 0.8
    target_steel_frac = max_steel_frac * V_fs

    print("=" * 60)
    print("MODE 3 — BARS-ONLY + SSM  (MMA + Moving Truss Nodes)")
    print("=" * 60)
    print("  Concrete : FIXED density")
    print("  Bars     : OPTIMISED — density + node positions")
    print("  Method   : MMA + Moving Truss Nodes + SSM (analytical sensitivities)")
    print(f"  Moving nodes : {'ENABLED' if enable_mtn else 'DISABLED'}")

    # ------------------------------------------------------------------
    # Load mesh
    # ------------------------------------------------------------------
    print(f"\n[1/6] Loading hybrid mesh: {mesh_name}")
    mesh_path = os.path.join(_ROOT, 'savedMeshersHybridMesher_new', mesh_name + '.pickle')
    try:
        with open(mesh_path, 'rb') as fh:
            hybrid_result = pickle.load(fh)
        Node, Element, Supp, Load, Bars = hybrid_result.get()
        if isinstance(Element, list):
            Element = [np.array(e, dtype=int) for e in Element]
        if isinstance(Bars, list):
            Bars = np.array(Bars, dtype=int)

        class _Mesh:
            def __init__(self, N, E, S, L, B):
                self.Node = N; self.Element = E; self.Supp = S
                self.Load = L; self.Bars = B
            def get(self): return self.Node, self.Element, self.Supp, self.Load, self.Bars

        mesh = _Mesh(Node, Element, Supp, Load, Bars)
        print(f"  [OK] {len(Element)} elements, {len(Bars)} bars")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Mesh file not found: {mesh_path}\n"
            "Run mesh/generate_cantilever.py first, or set MESH_FILE in optimize.py."
        )

    if not hasattr(mesh, 'Bars') or len(mesh.Bars) == 0:
        raise ValueError("Mesh has no bar elements. A hybrid mesh is required for Mode 3.")

    # ------------------------------------------------------------------
    # Materials and geometry
    # ------------------------------------------------------------------
    print("\n[2/6] Configuring materials and geometry")
    bar_area        = np.pi * (bar_diameter / 2) ** 2
    total_steel_area = bar_area * 2          # 2 equivalent bars per truss element
    concrete_modulus = 22000 * ((40 + 8) / 10) ** 0.3   # EC2 C40/50 [MPa]
    tension_modulus  = 1e-4 * concrete_modulus            # cracked tension stiffness
    steel_modulus    = 200_000                            # [MPa]
    poisson          = 0.2

    Load_scaled = Load.copy()
    for i in range(len(Load_scaled)):
        if Load_scaled[i, 1] != 0: Load_scaled[i, 1] *= load_p
        if Load_scaled[i, 2] != 0: Load_scaled[i, 2] *= load_p
    mesh.Load = Load_scaled

    print(f"  Ec = {concrete_modulus:.0f} MPa  |  Es = {steel_modulus} MPa")
    print(f"  Load = {load_p/1000:.1f} kN  |  d0 = {bar_diameter} mm  |  As = {total_steel_area:.1f} mm²")

    # ------------------------------------------------------------------
    # FEM
    # ------------------------------------------------------------------
    print("\n[3/6] Initialising FEM structure")
    fem = FiniteElementStructure(
        mesh,
        Nu0=poisson,
        Ec=concrete_modulus,
        Et=tension_modulus,
        Es=steel_modulus,
        As=total_steel_area,
        thickness=thickness,
    )
    print(f"  {fem.NElem} elements | {fem.NBars} bars | {fem.NNode} nodes | {len(fem.FreeDofs)} free DOFs")

    # Volume targets
    vol_concrete  = beam_length * beam_depth * thickness
    vol_steel_max = vol_concrete * max_steel_frac
    vol_steel_tgt = vol_steel_max * V_fs
    print(f"  Steel target : {target_steel_frac*100:.3f}% ({vol_steel_tgt:.0f} mm³)")

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    print("\n[4/6] Creating BarsOnlyTopMTN optimizer")

    initial_bar_density = max(0.001, min(0.50, target_steel_frac))

    def _mat_fnc(z, p=1):
        return matIntFncBar.simp_penalized(z, p=p)

    optimizer = BarsOnlyTopMTN(
        VolFrac=1.0,
        MatIntFncBar=_mat_fnc,
        SteelTargetFrac=target_steel_frac,
        zMin=0.001,
        zMax=1.0,
        Tol=0.01,
        MaxIter=200,
        penal=penal_start,
        he=thickness,
        As=total_steel_area,
        Threshold=0.01,
        rmin=3 * element_size,
        n_spread=n_spread,
        r_spread=None,              # auto: 2.5 × element_size
        elem_size=element_size,
        pos_move_limit=pos_limit,
        enable_moving_nodes=enable_mtn,
    )

    domain_bbox = np.array([
        fem.Node[:, 0].min(), fem.Node[:, 0].max(),
        fem.Node[:, 1].min(), fem.Node[:, 1].max(),
    ])
    optimizer.set_fem(
        fem,
        continuous_density=1.0,
        initial_bar_density=initial_bar_density,
        domain_bbox=domain_bbox,
        fixed_boundary_nodes=True,
    )

    # ------------------------------------------------------------------
    # Run optimisation
    # ------------------------------------------------------------------
    print(f"\n[5/6] Running optimisation  (moving nodes: {'ON' if enable_mtn else 'OFF'})")
    t0 = time.time()
    try:
        optimizer.MaxIterFP = 50
        optimizer.run_continuation(
            penal_start=penal_start,
            penal_end=penal_end,
            penal_step=penal_step,
            method=[1, 5, 20],
        )
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise RuntimeError(f"Optimisation failed: {exc}") from exc
    elapsed = time.time() - t0
    print(f"  [OK] Completed in {elapsed:.1f} s")

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    final_bars    = optimizer.z2
    final_lengths = optimizer.final_lengths

    HIGH_THR  = 0.30
    ACT_THR   = 0.01
    n_active  = int(np.sum(final_bars > ACT_THR))
    n_high    = int(np.sum(final_bars > HIGH_THR))

    vol_achieved  = np.sum(final_lengths * final_bars) * total_steel_area
    vol_concrete_ = np.sum(fem.ElemArea) * thickness
    frac_achieved = vol_achieved / vol_concrete_

    print(f"\n{'='*60}")
    print(f"  Active bars (>{ACT_THR})  : {n_active}/{len(final_bars)}")
    print(f"  High-density (>{HIGH_THR}) : {n_high}/{len(final_bars)}")
    print(f"  Steel fraction : target={target_steel_frac*100:.3f}%  "
          f"achieved={frac_achieved*100:.3f}%  "
          f"error={abs(frac_achieved-target_steel_frac)*100:.4f}%")

    if enable_mtn and len(optimizer.position_history) > 0:
        movements = np.linalg.norm(
            optimizer.mtn.node_positions - optimizer.position_history[0], axis=1
        )
        free_mov = movements[optimizer.mtn.free_mask]
        print(f"  Node movement: max={free_mov.max():.2f} mm  mean={free_mov.mean():.2f} mm")

    # ------------------------------------------------------------------
    # Visualisation + save
    # ------------------------------------------------------------------
    print(f"\n[6/6] Saving outputs to '{output_dir}/'")
    os.makedirs(output_dir, exist_ok=True)

    run_tag = (f"mode3_p{penal_end}_steel{int(max_steel_frac*100):03d}"
               f"_mtn{'ON' if enable_mtn else 'OFF'}")

    try:
        fig = optimizer.polyPlot(tol=ACT_THR)
        plt.suptitle(
            f"Mode 3 — Bars-only + SSM (p={penal_end})\n"
            f"Steel: target={target_steel_frac:.3%}  achieved={frac_achieved:.3%}\n"
            f"Active: {n_active}/{len(final_bars)}  |  MTN: {'ON' if enable_mtn else 'OFF'}",
            fontsize=10, y=0.98,
        )
        for ext in ('png', 'svg'):
            plt.savefig(f'{output_dir}/{run_tag}.{ext}',
                        dpi=300, bbox_inches='tight', format=ext if ext == 'svg' else None)
        plt.show()

        if enable_mtn:
            fig2 = optimizer.plot_node_movement()
            if fig2 is not None:
                plt.savefig(f'{output_dir}/{run_tag}_movement.png', dpi=300, bbox_inches='tight')
                plt.show()

        if getattr(optimizer, 'objective_history', None):
            fig_h, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
            iters = range(1, len(optimizer.objective_history) + 1)
            axes[0].plot(iters, optimizer.objective_history, 'b-', lw=2)
            axes[0].set_ylabel('Compliance'); axes[0].set_title('Mode 3 Convergence'); axes[0].grid(alpha=0.3)
            if getattr(optimizer, 'constraint_history', None):
                axes[1].plot(iters, optimizer.constraint_history, 'g-', lw=2)
                axes[1].axhline(0, color='r', ls='--'); axes[1].set_ylabel('Constraint g'); axes[1].grid(alpha=0.3)
            if getattr(optimizer, 'convergence_history', None):
                ch = optimizer.convergence_history
                axes[2].plot(range(1, len(ch)+1), ch, 'm-', lw=2)
                axes[2].set_ylabel('Design Change'); axes[2].set_xlabel('Iteration')
                axes[2].set_yscale('log'); axes[2].grid(alpha=0.3)
            plt.tight_layout()
            for ext in ('png', 'svg'):
                plt.savefig(f'{output_dir}/{run_tag}_history.{ext}',
                            dpi=300, bbox_inches='tight', format=ext if ext == 'svg' else None)
            plt.show()
    except Exception as exc:
        print(f"  [WARNING] Visualisation error: {exc}")

    try:
        result = optimizer.save_result()
        pkl_path = f'{output_dir}/{run_tag}.pickle'
        with open(pkl_path, 'wb') as fh:
            pickle.dump(result, fh)
        print(f"  [OK] Results saved: {pkl_path}")
    except Exception as exc:
        print(f"  [WARNING] Save error: {exc}")

    try:
        import winsound; winsound.Beep(1000, 500)
    except Exception:
        pass

    print(f"\n{'='*60}")
    print(f"MODE 3 DONE — {elapsed:.1f} s")
    print(f"  Steel: target={target_steel_frac*100:.3f}%  achieved={frac_achieved*100:.3f}%")
    print(f"  Active bars: {n_active}/{len(final_bars)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    run({})

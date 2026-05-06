"""
Mode 1: Bars-only size optimisation (no node movement, no SSM)
==============================================================
Design variables:
  z2 — bar cross-section densities only

Supports three sub-methods selectable via OPT_METHOD:
  'MBESO' — Modified Bi-directional Evolutionary (discrete 0-1, default)
  'SIMP'  — Density-based with SIMP penalisation and OC update
  'MMA'   — Method of Moving Asymptotes (gradient-based)

Concrete elements are kept at full density (fixed).
Material interpolation: modified_vts_penalization (Jewett Eq. 51, m=0.16).
"""

import os
import sys
import pickle

import numpy as np
import matplotlib.pyplot as plt

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import hybridmesherpy.hybridmesher as _compat_mesher
sys.modules.setdefault('polytrussmesher', _compat_mesher)
sys.modules.setdefault('polytrussmesher.polytrussmesher', _compat_mesher)

from hybridtoppy.finiteElement import FiniteElementStructure
from hybridtoppy.bars_only_optimizer import BarsOnlyTop
from hybridtoppy.bars_mbeso_optimizer import BarsOnlyTopMBESO, BarsOnlyTopMBESOSteelTarget
from hybridtoppy import matIntFncBar

_DEFAULT_MESH = 'HybridMesh_Clean_lvl_1_300x100_300x80_e5_trss4x4'


def run(config: dict) -> None:
    """Run Mode 1 optimisation.

    Extra config keys (beyond the shared ones in optimize.py):
        OPT_METHOD  str  'MBESO' | 'SIMP' | 'MMA'  (default: 'MBESO')
    """
    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    mesh_name      = config.get('MESH_FILE') or _DEFAULT_MESH
    beam_length    = config.get('BEAM_LENGTH', 300.0)
    beam_depth     = config.get('BEAM_DEPTH', 100.0)
    thickness      = config.get('BEAM_THICKNESS', 100.0)
    max_steel_frac = config.get('STEEL_FRAC', 0.025)
    load_p         = config.get('LOAD_P', 50_000.0)
    bar_diameter   = config.get('BAR_DIAMETER', 10.0)
    output_dir     = os.path.join(config.get('OUTPUT_DIR', 'results'), 'mode1_bars_only')
    opt_method     = config.get('OPT_METHOD', 'MBESO')

    V_fs               = 0.8
    target_steel_frac  = max_steel_frac * V_fs
    continuous_density = 1.0
    penal_start        = 1
    penal_end          = 1

    print("=" * 60)
    print(f"MODE 1 — BARS-ONLY  [{opt_method}]")
    print("=" * 60)
    print("  Concrete : FIXED at 100%")
    print(f"  Bars     : OPTIMISED — density only  (method: {opt_method})")

    # ------------------------------------------------------------------
    # Load mesh
    # ------------------------------------------------------------------
    print(f"\n[1/5] Loading mesh: {mesh_name}")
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
            "Run mesh/generate_simply_supported.py first, or set MESH_FILE in optimize.py."
        )

    if not hasattr(mesh, 'Bars') or len(mesh.Bars) == 0:
        raise ValueError("Mesh has no bar elements.")

    # ------------------------------------------------------------------
    # Materials
    # ------------------------------------------------------------------
    print("\n[2/5] Configuring materials")
    bar_area         = np.pi * (bar_diameter / 2) ** 2
    total_steel_area = bar_area * 2
    concrete_modulus = 22000 * ((40 + 8) / 10) ** 0.3
    tension_modulus  = 0.01 * concrete_modulus
    steel_modulus    = 200_000
    poisson          = 0.2

    Load_scaled = Load.copy()
    for i in range(len(Load_scaled)):
        if Load_scaled[i, 1] != 0: Load_scaled[i, 1] *= load_p
        if Load_scaled[i, 2] != 0: Load_scaled[i, 2] *= load_p
    mesh.Load = Load_scaled

    # ------------------------------------------------------------------
    # FEM
    # ------------------------------------------------------------------
    print("\n[3/5] Initialising FEM")
    fem = FiniteElementStructure(
        mesh,
        Nu0=poisson,
        Ec=concrete_modulus,
        Et=tension_modulus,
        Es=steel_modulus,
        As=total_steel_area,
        thickness=thickness,
    )
    print(f"  {fem.NElem} elements | {fem.NBars} bars | {len(fem.FreeDofs)} free DOFs")

    vol_concrete = beam_length * beam_depth * thickness
    initial_bar_density = max(0.001, min(0.50, target_steel_frac))

    def _mat_fnc(z, p=1):
        return matIntFncBar.modified_vts_penalization(z, p=p)

    # ------------------------------------------------------------------
    # Optimizer
    # ------------------------------------------------------------------
    print(f"\n[4/5] Creating {opt_method} optimizer")
    ACT_THR = 0.01

    if opt_method in ('SIMP', 'MMA'):
        class _BarsOnlyTopSteelTarget(BarsOnlyTop):
            def __init__(self, *args, steel_target, **kwargs):
                super().__init__(*args, **kwargs)
                self._steel_tgt = steel_target

            def ConstraintFnc(self, E1, E2, V1, V2):
                vol_bars = np.sum(fem.LenBars * V2) * total_steel_area
                vol_conc = np.sum(fem.ElemArea) * thickness
                g       = vol_bars / vol_conc - self._steel_tgt
                dgdE1   = np.zeros_like(E1)
                dgdV1   = np.zeros_like(V1)
                dgdE2   = np.zeros_like(E2)
                dgdV2   = (fem.LenBars * total_steel_area) / vol_conc
                return g, dgdE1, dgdV1, dgdV2, dgdE2

        optimizer = _BarsOnlyTopSteelTarget(
            1.0, _mat_fnc,
            steel_target=target_steel_frac,
            zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=250,
            penal=penal_start, OCMove=0.05, OCEta=0.5,
            he=thickness, As=total_steel_area, Threshold=ACT_THR,
            use_mma=(opt_method == 'MMA'), rmin=12.5,
        )
        optimizer.set_fem(fem, continuous_density, initial_bar_density)

    elif opt_method == 'MBESO':
        optimizer = BarsOnlyTopMBESOSteelTarget(
            VolFrac=1.0,
            SteelTargetFrac=target_steel_frac,
            zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=200,
            tau=0.001, ER_add=0.0003, ER_del=0.015, ARmax=0.01,
            rmin=10.0, penal=3,
        )
        optimizer.set_fem_with_steel_params(
            fem, continuous_density, initial_bar_density,
            total_steel_area, vol_concrete, thickness,
        )
    else:
        raise ValueError(f"Unknown OPT_METHOD: {opt_method!r}. Use 'MBESO', 'SIMP', or 'MMA'.")

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------
    print(f"\n[5/5] Running {opt_method} optimisation")
    try:
        if opt_method == 'MBESO':
            optimizer.penal = penal_end
            optimizer.Opt(method=[1, 10, 20])
        else:
            penal = penal_start
            while penal <= penal_end:
                optimizer.penal = penal
                optimizer.Opt(method=[1, 10, 5])
                penal += 1
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise RuntimeError(f"Optimisation failed: {exc}") from exc

    final_bars = optimizer.x if (opt_method == 'MBESO' and hasattr(optimizer, 'x')) else optimizer.z2

    # Results
    n_high = int(np.sum(final_bars > 0.3))
    vol_achieved = np.sum(fem.LenBars * np.array(final_bars)) * total_steel_area
    vol_conc_   = np.sum(fem.ElemArea) * thickness
    frac_achieved = vol_achieved / vol_conc_

    print(f"\n{'='*60}")
    print(f"  High-density bars (>0.3) : {n_high}/{len(final_bars)}")
    print(f"  Steel: target={target_steel_frac*100:.2f}%  achieved={frac_achieved*100:.2f}%  "
          f"error={abs(frac_achieved-target_steel_frac)*100:.1f}%")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    run_tag = f"mode1_{opt_method}_steel{int(max_steel_frac*100):03d}"
    try:
        optimizer.polyPlot()
        plt.suptitle(
            f"Mode 1 — Bars-only [{opt_method}]\n"
            f"Steel: target={target_steel_frac:.2%}  achieved={frac_achieved:.2%}",
            fontsize=10, y=0.98,
        )
        for ext in ('png', 'svg'):
            plt.savefig(f'{output_dir}/{run_tag}.{ext}',
                        dpi=300, bbox_inches='tight', format=ext if ext == 'svg' else None)
        plt.show()
    except Exception as exc:
        print(f"  [WARNING] Visualisation error: {exc}")

    try:
        result = optimizer.save_result()
        with open(f'{output_dir}/{run_tag}.pickle', 'wb') as fh:
            pickle.dump(result, fh)
        print(f"  [OK] Saved: {output_dir}/{run_tag}.pickle")
    except Exception as exc:
        print(f"  [WARNING] Save error: {exc}")

    try:
        import winsound; winsound.Beep(1000, 500)
    except Exception:
        pass

    print(f"\n{'='*60}")
    print(f"MODE 1 DONE — {opt_method}")
    print(f"  Steel: target={target_steel_frac*100:.2f}%  achieved={frac_achieved*100:.2f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    run({})

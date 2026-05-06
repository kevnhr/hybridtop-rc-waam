"""
Mode 2: Concurrent concrete + bars optimisation (no node movement)
==================================================================
Design variables:
  z1 — concrete element densities
  z2 — bar cross-section densities

Both phases are optimised simultaneously with separate volume budgets:
  - Concrete target: ConcreteVolFrac (default 1.0 = all concrete retained)
  - Steel target:    STEEL_FRAC * V_fs

Optimizer : ConcreteSteelTop (OC-based) with separated constraint variant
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
from hybridtoppy.concrete_steel_optimizer import ConcreteSteelTop
from hybridtoppy.polyFilter import PolyFilter
from hybridtoppy import matIntFncBar, matIntFnc

_DEFAULT_MESH = 'HybridMesh_Clean_lvl_2_300x100_300x80_e5'


def run(config: dict) -> None:
    """Run Mode 2 optimisation.

    Extra config keys:
        CONCRETE_VOL_FRAC  float  concrete volume fraction target (default 1.0)
        OPT_PENAL_END      float  final SIMP penalisation (default 3.0)
    """
    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------
    mesh_name         = config.get('MESH_FILE') or _DEFAULT_MESH
    thickness         = config.get('BEAM_THICKNESS', 100.0)
    max_steel_frac    = config.get('STEEL_FRAC', 0.016)
    load_p            = config.get('LOAD_P', 45_000.0)
    bar_diameter      = config.get('BAR_DIAMETER', 10.0)
    concrete_vol_frac = config.get('CONCRETE_VOL_FRAC', 1.0)
    penal_end         = config.get('OPT_PENAL_END', 3.0)
    output_dir        = os.path.join(config.get('OUTPUT_DIR', 'results'), 'mode2_concrete_bars')

    V_fs              = 1.0
    target_steel_frac = max_steel_frac * V_fs
    continuous_density = 1.0
    initial_bar_density = 1.0

    print("=" * 60)
    print("MODE 2 — CONCURRENT CONCRETE + BARS")
    print("=" * 60)
    print("  Concrete : OPTIMISED (density z1)")
    print("  Bars     : OPTIMISED (density z2)")
    print("  SSM      : disabled (use Mode 4 when implemented)")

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
    bar_area          = np.pi * (bar_diameter / 2) ** 2
    total_steel_area  = bar_area * 2
    steel_stiffness   = 210_000 * total_steel_area   # EA [N]
    concrete_modulus  = 35_000.0
    tension_modulus   = 0.01 * concrete_modulus
    poisson           = 0.2

    Load_scaled = Load.copy()
    for i in range(len(Load_scaled)):
        if Load_scaled[i, 1] != 0: Load_scaled[i, 1] *= load_p
        if Load_scaled[i, 2] != 0: Load_scaled[i, 2] *= load_p
    mesh.Load = Load_scaled

    print(f"  Ec = {concrete_modulus} MPa  |  EA = {steel_stiffness:.0f} N  |  Load = {load_p/1000:.1f} kN")

    # ------------------------------------------------------------------
    # FEM
    # ------------------------------------------------------------------
    print("\n[3/5] Initialising FEM")
    fem = FiniteElementStructure(
        mesh,
        Nu0=poisson,
        Ec=concrete_modulus,
        Et=tension_modulus,
        EA=steel_stiffness,         # Mode 2 uses EA directly
    )
    filt = PolyFilter(fem)
    print(f"  {fem.NElem} elements | {fem.NBars} bars | {len(fem.FreeDofs)} free DOFs")

    # ------------------------------------------------------------------
    # Optimizer with separated constraints
    # ------------------------------------------------------------------
    print("\n[4/5] Creating ConcreteSteelTop optimizer (separated constraints)")
    ACT_THR = 0.3

    class _ConcreteSteelTopSeparate(ConcreteSteelTop):
        def __init__(self, *args, steel_target, concrete_target, **kw):
            super().__init__(*args, **kw)
            self._steel_tgt    = steel_target
            self._concrete_tgt = concrete_target

        def ConstraintFnc(self, E1, E2, V1, V2):
            total_area = np.sum(fem.ElemArea) * self.he
            vol_conc   = np.sum(fem.ElemArea * V1) * self.he
            vol_steel  = np.sum(fem.LenBars  * V2) * total_steel_area

            g_conc  = vol_conc  / total_area - self._concrete_tgt
            g_steel = vol_steel / total_area - self._steel_tgt

            dgdE1 = np.zeros_like(E1)
            dgdE2 = np.zeros_like(E2)
            dgdV1 = (fem.ElemArea * self.he) / total_area
            dgdV2 = (fem.LenBars  * total_steel_area) / total_area
            return g_conc, g_steel, dgdE1, dgdV1, dgdV2, dgdE2

    optimizer = _ConcreteSteelTopSeparate(
        1.0, filt,
        lambda z, p: matIntFnc.simp(z, p),   # concrete: SIMP with penalization
        matIntFncBar.simp_linear,              # bars: linear density interpolation
        steel_target=target_steel_frac,
        concrete_target=concrete_vol_frac,
        zMin=0.001, zMax=1.0, Tol=0.01, MaxIter=100,
        OCMove=0.2, OCEta=0.5, penal=1.0,
        he=thickness, As=total_steel_area, Threshold=ACT_THR,
    )
    optimizer.set_fem(
        fem=fem,
        continuous_density=continuous_density,
        initial_bar_density=initial_bar_density,
    )

    # ------------------------------------------------------------------
    # Run continuation
    # ------------------------------------------------------------------
    print(f"\n[5/5] Running optimisation (p = 1.0 → {penal_end})")
    try:
        penal = 1.0
        while penal <= penal_end:
            print(f"  p = {penal:.1f}")
            optimizer.penal = penal
            optimizer.OptWithSeparatedConstraints()
            penal += 1.0
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise RuntimeError(f"Optimisation failed: {exc}") from exc

    final_conc = optimizer.V1
    final_bars = optimizer.V2

    n_active = int(np.sum(np.array(final_bars) > ACT_THR))
    vol_steel_ = np.sum(fem.LenBars * np.array(final_bars))
    vol_total_ = np.sum(fem.ElemArea)
    frac_steel = vol_steel_ / vol_total_
    frac_conc  = np.mean(final_conc)

    print(f"\n{'='*60}")
    print(f"  Active bars (>{ACT_THR}) : {n_active}/{len(final_bars)}")
    print(f"  Concrete avg density : {frac_conc:.3f}")
    print(f"  Steel fraction       : target={target_steel_frac*100:.2f}%  achieved={frac_steel*100:.2f}%")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    run_tag = f"mode2_concrete_bars_steel{int(max_steel_frac*100):03d}"
    try:
        optimizer.polyPlot_2(tol=0.1)
        plt.suptitle(
            f"Mode 2 — Concrete + Bars\n"
            f"Concrete: {frac_conc:.1%} | Steel: target={target_steel_frac:.2%} achieved={frac_steel:.2%}\n"
            f"Active bars: {n_active}/{len(final_bars)}",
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
    print("MODE 2 DONE — Concrete + Bars")
    print(f"  Steel: target={target_steel_frac*100:.2f}%  achieved={frac_steel*100:.2f}%")
    print(f"{'='*60}")


if __name__ == '__main__':
    run({})

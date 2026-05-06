"""
Mode 4: Concurrent Concrete + Bars optimisation with SSM (Moving Truss Nodes)
============================================================================
Design variables:
  z1  — concrete element densities    (V1)
  z2  — bar cross-section densities   (V2)
  x^p — truss node positions          (MTN)

This mode extends Mode 2 (concrete + bars) by adding the Stiffness Spreading
Method (SSM) so that truss nodes can move freely within the domain, discovering
the optimal reinforcement topology and geometry simultaneously.

TODO — ConcreteSteelTopMTN is not yet implemented.
-------------------------------------------------------
Required implementation steps:

1. Create   hybridtoppy/concrete_steel_mtn_optimizer.py
   - Define class ConcreteSteelTopMTN(ConcreteSteelTop)
   - Add set_fem() accepting domain_bbox and fixed_boundary_nodes
   - Add run_continuation() with SSM spreading weights
   - Integrate MTN_SSM_SensitivityEngine for position sensitivities
     (dC/dx^p through the transformation matrix chain, Eqs. 24-25 of methodology)
   - Dual volume constraint: separate g_concrete and g_steel budget

2. Reference implementations to combine:
   - hybridtoppy/concrete_steel_optimizer.py  → ConcreteSteelTop (dual DVs)
   - hybridtoppy/bars_mtn_optimizer.py        → BarsOnlyTopMTN   (MTN + SSM)
   - hybridtoppy/moving_nodes_ssm.py          → StiffnessSpreader, MTN_SSM_SensitivityEngine

3. Material interpolation:
   - Bars:     modified_vts_penalization (Jewett Eq. 51, m=0.16)
   - Concrete: simp or vts with m_c calibrated to min constructable thickness

4. Test the new class against Mode 3 on the same mesh to verify consistency.

Usage (once implemented):
    python optimize.py  # with MODE = "concrete_bars_ssm"
"""


def run(config: dict) -> None:  # noqa: ARG001
    raise NotImplementedError(
        "\n"
        "Mode 4 (concrete_bars_ssm) is not yet implemented.\n"
        "It requires the class ConcreteSteelTopMTN in hybridtoppy/.\n"
        "See the TODO section at the top of this file for implementation steps.\n"
        "\n"
        "For the primary WAAM optimisation method use:\n"
        "  MODE = 'bars_only_ssm'  (Mode 3)\n"
    )

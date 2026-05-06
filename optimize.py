"""
RC Beam Topology Optimisation — Main Entry Point
=================================================
Edit the two sections below (MODE and CONFIGURATION) then run:

    python optimize.py

Available optimisation modes
-----------------------------
  "bars_only"          Mode 1 — Size only (MBESO/SIMP/MMA, fixed concrete, no SSM)
  "concrete_bars"      Mode 2 — Concurrent concrete + bars (no SSM)
  "bars_only_ssm"      Mode 3 — Size + shape via SSM  ← PRIMARY METHOD
  "concrete_bars_ssm"  Mode 4 — Concrete + bars + SSM  [scaffold, see TODO]

Project structure
-----------------
  optimization/     Mode implementations (mode1–4)
  hybridtoppy/      Core TO library (FEM, optimisers, material interpolation)
  hybridmesherpy/   Hybrid mesh generation
  grandpy/          Visualisation
  mesh/             Mesh generation scripts
  postprocess/      Post-processing scripts (bar extraction, tables, analysis)
  tests/            Unit and validation tests
  archive/          Deprecated / legacy scripts
  docs/             Methodology and documentation
  results/          Output directory (created automatically)
  savedMeshersHybridMesher_new/  Pre-generated mesh files (.pickle)

Methodology reference
---------------------
  docs/Methodology for WAAM Optimised Rebar for RC Beams.md
"""

import os
import sys


# OPTIMIZATION MODE  ← CHANGE THIS LINE TO SWITCH MODE
# ============================================================

MODE = "bars_only"   # Options:
# "bars_only"            Mode 1: Size only (MBESO / SIMP / MMA, no SSM)
# "concrete_bars"        Mode 2: Concurrent concrete + bars (no SSM)
# "bars_only_ssm"        Mode 3: Size + shape via SSM  ← PRIMARY WAAM METHOD


# "concrete_bars_ssm"    Mode 4: Concrete + bars + SSM [TODO — see optimization/mode4_concrete_bars_ssm.py]

# ============================================================
# SHARED BEAM CONFIGURATION
# All modes use these parameters unless they define their own defaults.
# ============================================================

# Geometry
BEAM_LENGTH    = 500.0    # [mm]  in-plane span
BEAM_DEPTH     = 100.0    # [mm]  in-plane depth
BEAM_THICKNESS = 100.0    # [mm]  out-of-plane width b

# Loading
LOAD_P = 34_000.0         # [N]   point load magnitude (34 kN)

# Steel constraint
STEEL_FRAC = 0.008        # [-]   max steel volume fraction (0.8 % of total)

# Reference bar geometry (WAAM mapping: d_WAAM = d0 * sqrt(E_WAAM(rho)))
BAR_DIAMETER = 8.0        # [mm]  reference diameter d0

# FEM element size
ELEMENT_SIZE = 5.0        # [mm]

# Mesh file (base name, no path, no extension)
# Set to None to use the mode-specific default mesh.
# Mode 1 default: 'HybridMesh_Clean_lvl_1_300x100_300x80_e5_trss4x4'
# Mode 2 default: 'HybridMesh_Clean_lvl_2_300x100_300x80_e5'
# Mode 3 default: 'HybridMesh_Cantilever_C_lvl_1_500x100_480x80_e2_trss16x16'
MESH_FILE = None

# Output root directory
OUTPUT_DIR = 'results'

# ============================================================
# MODE-SPECIFIC PARAMETERS
# ============================================================

# Mode 1 only: sub-method selector
OPT_METHOD = 'MMA'      # 'MBESO' | 'SIMP' | 'MMA'

# Mode 2 only: concrete volume fraction target (1.0 = keep all concrete)
CONCRETE_VOL_FRAC = 1.0
# Mode 2 only: final SIMP penalisation
OPT_PENAL_END = 3.0

# Mode 3 and 4: Moving Truss Nodes (shape optimisation)
ENABLE_MOVING_NODES = True
N_SPREAD            = 4       # FEM nodes per bar endpoint for SSM radius
POS_MOVE_LIMIT      = 0.03    # Max position change per iter / domain diagonal

# ============================================================
# DISPATCH — do not edit below this line
# ============================================================

if __name__ == '__main__':
    config = {k: v for k, v in list(locals().items()) if k.isupper()}

    _MODES = {
        'bars_only':         'optimization.mode1_bars_only',
        'concrete_bars':     'optimization.mode2_concrete_bars',
        'bars_only_ssm':     'optimization.mode3_bars_ssm',
        'concrete_bars_ssm': 'optimization.mode4_concrete_bars_ssm',
    }

    if MODE not in _MODES:
        raise ValueError(
            f"Unknown MODE: {MODE!r}\n"
            f"Valid options: {list(_MODES)}"
        )

    import importlib
    try:
        mod = importlib.import_module(_MODES[MODE])
        mod.run(config)
    except Exception as e:
        print(f"\n[FATAL ERROR] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

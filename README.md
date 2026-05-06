# Hybrid Topology Optimisation for WAAM-Reinforced RC Beams

PhD research framework for the 2D topology optimisation of steel reinforcement in RC beams,
with direct mapping to Wire Arc Additive Manufacturing (WAAM) variable-section bars.

**Core innovation:** The TO design variable ρ maps directly to a WAAM bead diameter:
`d_WAAM = d₀ · √(E_WAAM(ρ))`, where `E_WAAM` is the WAAM-adapted Jewett Eq. 51 with
physically derived parameter `m = (d_min/d₀)² = 0.16`.

Methodology: `docs/Methodology for WAAM Optimised Rebar for RC Beams.md`

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Generate a mesh (first time)
python mesh/generate_cantilever.py        # 500×100 mm cantilever (Mode 3 default)
python mesh/generate_simply_supported.py  # 300×100 mm simply-supported (Modes 1 & 2)

# Run optimisation
python optimize.py                        # uses MODE variable at top of file
```

Edit the `MODE` variable at the top of `optimize.py` to switch between methods.

---

## Optimisation Modes

| # | MODE string         | Name                  | Design vars       | Method      | Status        |
|---|---------------------|-----------------------|-------------------|-------------|---------------|
| 1 | `bars_only`         | Bars only             | z₂ (density)      | MBESO/SIMP/MMA | ✅ Working  |
| 2 | `concrete_bars`     | Concrete and bars     | z₁ + z₂           | OC (SIMP)   | ✅ Working    |
| 3 | `bars_only_ssm`     | Bars only + SSM       | z₂ + x^p          | MMA + MTN   | ✅ **Primary** |
| 4 | `concrete_bars_ssm` | Concrete + bars + SSM | z₁ + z₂ + x^p     | MMA + MTN   | 🚧 Scaffold   |

**Mode 3 is the primary WAAM method** — it simultaneously optimises bar densities (size)
and truss node positions (shape) using analytical sensitivities (~100× faster than FD).

### Configuration

All beam parameters are set in `optimize.py`:

```python
MODE           = "bars_only_ssm"   # ← change this to switch mode
BEAM_LENGTH    = 500.0             # [mm]
BEAM_THICKNESS = 100.0             # [mm]
STEEL_FRAC     = 0.008             # 0.8 % volume fraction
LOAD_P         = 34_000.0          # [N]  34 kN
```

---

## Project Structure

```
.
├── optimize.py                  ← MAIN ENTRY POINT — run this
├── requirements.txt
├── README.md
│
├── optimization/                ← Optimisation mode implementations
│   ├── mode1_bars_only.py           Mode 1: size only
│   ├── mode2_concrete_bars.py       Mode 2: concrete + bars
│   ├── mode3_bars_ssm.py            Mode 3: size + shape (PRIMARY)
│   └── mode4_concrete_bars_ssm.py   Mode 4: scaffold (TODO)
│
├── hybridtoppy/                 ← Core TO library (do not modify unless extending)
│   ├── finiteElement.py             2D FEM: polygonal elements + truss bars
│   ├── bars_mtn_optimizer.py        BarsOnlyTopMTN (Mode 3 optimizer)
│   ├── bars_only_optimizer.py       BarsOnlyTop (Mode 1 base)
│   ├── bars_mbeso_optimizer.py      BarsOnlyTopMBESO (Mode 1 M-BESO)
│   ├── concrete_steel_optimizer.py  ConcreteSteelTop (Mode 2)
│   ├── moving_nodes_ssm.py          SSM + MTN + analytical sensitivities
│   ├── matIntFncBar.py              Material interpolation (incl. Jewett Eq. 51)
│   └── auxiliary_numba.py           Numba-compiled element operations
│
├── hybridmesherpy/              ← Hybrid mesh generation library
├── grandpy/                     ← Visualisation library
│
├── mesh/                        ← Mesh generation scripts
│   ├── generate_simply_supported.py
│   ├── generate_cantilever.py
│   └── generate_regular_hybrid.py
│
├── postprocess/                 ← Post-processing pipeline
│   ├── extract_active_bars.py       Extract active bars → CSV / CAD coordinates
│   ├── bar_analysis.py              Detailed bar statistics
│   └── generate_bars_table.py       Engineering documentation table
│
├── tests/                       ← Test and validation suite
│   ├── test_mtn_ssm.py              Unit tests for MTN+SSM (T1–T5)
│   ├── Test_Initial_Bar_Density_Comparison.py
│   ├── Test_Energy_Convergence_Criterion.py
│   └── Test_Volume_Verification_Quick.py
│
├── archive/                     ← Deprecated / legacy scripts
│   ├── hybridtoppy3D/               3D extension (not in 2D scope)
│   └── [deprecated wrappers, old verification scripts, original optimization scripts]
│
├── docs/
│   └── Methodology for WAAM Optimised Rebar for RC Beams.md
│
└── savedMeshersHybridMesher_new/   Pre-generated mesh files (.pickle)
```

---

## Algorithm Summary (Mode 3 — Primary)

The complete algorithm is described in Section 5.9 of the methodology. In brief:

1. **SSM weights** — map truss node positions to continuum DOFs (sinusoidal kernel)
2. **Inner bilinear loop** — alternates FEA solve and material state update until |ΔC/C| < 0.001
   - Concrete: orthotropic D(σ) based on principal stress sign (Eqs. 8–10)
   - Steel bars: bilinear E_s(F) — active in tension, near-zero in compression (Eq. 11)
3. **Sensitivities** — analytical dC/dρ (Eq. 22) and dC/dx^p (Eqs. 24–25)
4. **MMA update** — convex separable approximation + bisection on λ (~30 iterations)
5. **Continuation** — c (Jewett interpolation aggressiveness) and ratio (bilinear)
   increase every 20 iterations toward a crisp final solution

### WAAM Material Interpolation (Jewett Eq. 51, WAAM-adapted)

```
E_WAAM(ρ) = ρ / (1 + exp((-ρ + 0.16) · c))
```

`m = 0.16 = (d_min/d₀)² = (4 mm / 10 mm)²` is physically derived from the WAAM equipment
minimum printable diameter. Elements with ρ < 0.16 are automatically penalised to zero —
no post-hoc thresholding is needed.

---

## Mode 4 — TODO

`concrete_bars_ssm` requires implementing `ConcreteSteelTopMTN` in `hybridtoppy/`.
See the detailed TODO in [optimization/mode4_concrete_bars_ssm.py](optimization/mode4_concrete_bars_ssm.py).

---

## References

- Gaynor, Guest, Moen (2013). *J. Struct. Eng.* 139(4):607–618
- Jewett, Carstensen (2019). *Eng. Struct.* 197, 109322
- Jewett (2024). MIT Thesis, Chapter 9
- Wei, Ma, Wang (2014). *Struct. Multidiscip. Optim.* 49:667–682
- Svanberg (1987). *Int. J. Numer. Methods Eng.* 24:359–373

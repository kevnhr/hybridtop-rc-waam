# Proposed Methodology: Additive Manufacturing of Optimised Steel Reinforcement for Structural Concrete Beams 
**Document:** PhD Research Methodology (Revised — Incorporating WAAM Fabrication Constraints in TO)
---

## Table of Contents

1. [Research Premise and Central Argument]
2. [Research Phases Overview](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#2-research-phases-overview)
3. [Phase 1 — Fabrication and Material Characterisation](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#3-phase-1--fabrication-and-material-characterisation)
4. [Phase 2 — Small-Scale RC Beams](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#4-phase-2--small-scale-rc-beams)
5. [Phase 3 — Topology Optimisation Framework](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#5-phase-3--topology-optimisation-framework)
    - 5.1 [Problem Formulation](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#51-problem-formulation)
    - 5.2 [Bilinear Material Model](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#52-bilinear-material-model)
    - 5.3 [Steel Stiffness Interpolation with WAAM Constraint — Modified Jewett Equation 51](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#53-steel-stiffness-interpolation-with-waam-constraint--modified-jewett-equation-51)
    - 5.4 [Concrete Stiffness Interpolation — VTS Method](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#54-concrete-stiffness-interpolation--vts-method)
    - 5.5 [Stiffness Spreading Method (SSM)](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#55-stiffness-spreading-method-ssm)
    - 5.6 [Sensitivity Analysis](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#56-sensitivity-analysis)
    - 5.7 [Method of Moving Asymptotes (MMA)](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#57-method-of-moving-asymptotes-mma)
    - 5.8 [WAAM Sizing Module — Variable Diameter Mapping](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#58-waam-sizing-module--variable-diameter-mapping)
    - 5.9 [Complete Algorithm: Step-by-Step](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#59-complete-algorithm-step-by-step)
6. [2D vs 3D Topology Optimisation](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#6-2d-vs-3d-topology-optimisation)
7. [FEM Implementation Strategy](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#7-fem-implementation-strategy)
8. [Role of PyTorch and PyTorch Geometric](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#8-role-of-pytorch-and-pytorch-geometric)
9. [WAAM Post-Processing Pipeline](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#9-waam-post-processing-pipeline)
10. [Phase 3 Experimental Validation](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#10-phase-3-experimental-validation)
11. [Innovation Assessment](https://claude.ai/chat/feb88cf1-71ed-4ae4-87a0-4e9b7af783df#11-innovation-assessment)
12. [Key References]

---
## 1. Research Premise and Central Argument

The fundamental barrier preventing topology-optimised (TO) reinforcement from realising its computational promise in physical RC structures has been **fabrication**, not the algorithm. Waterjet-cut plates, the dominant experimental method in prior work (Jewett and Carstensen, 2019; Liu et al., 2020), impose two critical constraints:

1. **Constant section thickness** — the variable cross-sectional area produced by the TO algorithm is discarded at fabrication, forcing every element to a single uniform thickness.
2. **Bond unreliability** — flat plate surfaces produce inconsistent concrete–steel adhesion, as demonstrated by the premature bond failures in Liu et al. (2020).

Wire Arc Additive Manufacturing (WAAM) removes both constraints simultaneously:

- It deposits material bead-by-bead along any trajectory, producing **continuously variable cross-section** along each reinforcement path.
- Its inherent surface roughness provides mechanical bond with concrete without additional treatment (Tischner et al., 2023).

The central innovation is that the TO design variable — the normalised cross-sectional area of each truss element $\rho_f^s$ — maps **directly** to a WAAM bead diameter through:

$$d_f^{\text{WAAM}} = d_0 \cdot \sqrt{\rho_f^s} \tag{1}$$

where $d_0 = 10$ mm is the reference diameter. This connection is the technical core of the PhD.

---

## 2. Research Phases Overview

The methodology is structured in four phases with sequential dependency:

```
Phase 1 (Nov 2024 – Jun 2026)
  Fabrication & characterisation of WAAM bars
  → Provides material models and bond parameters for Phases 2–3

Phase 2 (Jun 2025 – Dec 2026)
  Small-scale RC beams with WAAM in conventional layout
  → Validates WAAM-concrete composite before introducing TO complexity

Phase 3 (Jul 2026 – Jun 2027)
  TO-optimised large-scale beams: design, fabrication, testing
  → Tests all three claims; the central experimental contribution

Phase 4 (Jul 2027 – Apr 2028)
  Synthesis: design guidelines, thesis writing, submission
```

**Three Claims to be Established:**

- **Claim 1:** WAAM carbon steel bars match or exceed the bond performance of B500B in C40/50 concrete and satisfy EC2 mechanical property requirements.
- **Claim 2:** Small-scale RC beams with WAAM reinforcement in conventional layouts exhibit equivalent or superior stiffness and ductility compared to B500B beams of identical volume.
- **Claim 3:** Large-scale RC beams with TO-optimised variable-section WAAM reinforcement outperform both EC2-designed conventional beams and beams with TO-optimised constant-section reinforcement.

---
## 3. Phase 1 — Fabrication and Material Characterisation

### 3.1 WAAM Fabrication

WAAM bars are produced using Gas Metal Arc Welding (GMAW) in the RoboAMLab (operational from July/August 2025) with low-carbon steel wire feedstock (ER70S-6 or equivalent). Two nominal diameters are targeted: **d = 8 mm** and **d = 10 mm**. Three surface conditions are investigated to isolate the contribution of surface texture to bond behaviour:

|Condition|Description|
|---|---|
|AS|As-printed (natural WAAM surface roughness)|
|SM|Lightly smoothed (single wire brush pass)|
|RB|Ribbed (post-process corrugation pattern)|

Geometric characterisation uses **laser 3D scanning** to obtain the actual cross-section profile of each bar, providing the real diameter variation (typically ±0.5–1.5 mm) for use as actual geometry in tensile test calculations.

### 3.2 Uniaxial Tensile Testing

**Protocol:** ISO 6892-1:2019  
**Specimens:** 6 per diameter × 3 surface conditions × 2 materials (WAAM + B500B) = 36 tests  
**Gauge length:** L₀ = 50 mm; grip sections at d_g = d + 0.5 mm  
**Rates:** v = 0.27 mm/min pre-yield; v = 7.8 mm/min post-yield  
**Instrumentation:** DIC system for full-field strain; laser extensometer

**Properties extracted:** elastic modulus E, lower yield strength R_eL or 0.2% proof stress R_p0.2, ultimate tensile strength R_m, uniform elongation A_gt, fracture elongation A_50.

The key design criterion is whether WAAM steel satisfies EN 10080 ductility requirements (R_m/R_e ≥ 1.08, A_gt ≥ 5.0%) needed for seismic and EC2 compliance.

### 3.3 Pull-Out Bond Testing

**Protocol:** ASTM C234-91A / IS 2770-1  
**Specimen:** 100×100×100 mm C40/50 concrete block; bond length l_b = 5d; PVC sleeve (⌀14 mm) for non-bonded zone  
**Specimens:** 5 per configuration × 2 diameters × 3 surface conditions × 2 materials = 60 tests  
**Rate:** 1.0 mm/min displacement control  
**Instrumentation:** 2 LVDTs (loaded-end slip + free-end slip)

**Outputs:** Bond-slip curve τ(s), maximum bond stress τ_max, fib Model Code 2010 parameters {τ_1, τ_2, τ_3, s_1, s_2, s_3, α} for use in Phase 2 and 3 FE models.

The comparison between AS, SM, and RB conditions directly addresses the question left open by Tischner et al. (2023): whether as-printed WAAM roughness alone provides adequate structural bond.

---

## 4. Phase 2 — Small-Scale RC Beams

**Geometry:** 100×100 mm cross-section; 500 mm total length; 300 mm effective span; C40/50 concrete.

**Test matrix (18 beams):**

|Layout|Reinforcement|Specimens|A_s (mm²)|
|---|---|---|---|
|A — 2×⌀8|WAAM-AS|3|101|
|A — 2×⌀8|WAAM-RB|3|101|
|A — 2×⌀8|B500B (control)|3|101|
|B — 2×⌀10|WAAM-AS|3|157|
|B — 2×⌀10|WAAM-RB|3|157|
|B — 2×⌀10|B500B (control)|3|157|

The surface condition for Phase 2 is selected based on Phase 1 bond test results.

**Loading:** Four-point bending; 100 mm constant-moment zone at mid-span; displacement control at 0.5 mm/min.

**Instrumentation:** LVDT (mid-span deflection), strain gauges on reinforcement at 3 locations, stereo DIC system for full-field crack analysis.

**FE modelling:** ABAQUS with Concrete Damaged Plasticity (CDP) model; bilinear elastoplastic steel; fib bond-slip law with Phase 1 parameters. The validated model serves as the baseline for Phase 3 verification.

---

## 5. Phase 3 — Topology Optimisation Framework

### 5.1 Problem Formulation

The design domain is a prismatic RC beam (span L, height H, width b) simply supported and loaded by a point load P at mid-span. The **concrete domain is fixed** (prismatic, not a design variable). Only the steel reinforcement is optimised through two classes of design variables:

- $\rho_f^s \in [\rho_{\min}^{\text{WAAM}}, 1]$: normalised cross-sectional area of truss element $f$ (steel)
- $\mathbf{x}^p \in [\mathbf{P}_{\min}, \mathbf{P}_{\max}]$: nodal positions of the truss ground structure

The optimisation problem is:

$$\min_{\boldsymbol{x}^s, \mathbf{x}^p} \quad C = \mathbf{F}^T \mathbf{d} \tag{2}$$

$$\text{subject to:} \quad \mathbf{K}(\mathbf{x}^s, \mathbf{x}^p, \boldsymbol{\sigma}), \mathbf{d} = \mathbf{F} \tag{3}$$

$$g(\mathbf{x}^s, \mathbf{x}^p) = \sum_{f} E_{\text{WAAM}}(\rho_f^s) \cdot A_0 \cdot L_f(\mathbf{x}^p) - V_s^* \leq 0 \tag{4}$$

$$x_{\min}^{\text{WAAM}} \leq x_f^s \leq 1 \quad \forall f; \qquad \mathbf{P}_{\min} \leq \mathbf{x}^p \leq \mathbf{P}_{\max} \tag{5}$$

where $V_s^* = \mathbf{x}_s \cdot L \cdot H \cdot b$ is the target steel volume (reinforcement ratio $\rho_s \approx 1.2\%$).

**Reference parameters for the large-scale beam:**

|Parameter|Value|
|---|---|
|Span L|1.20 m|
|Height H|0.25 m|
|Width b|0.12 m|
|Concrete strength|C40/50|
|Reference diameter d₀|10 mm|
|A₀ = π d₀²/4|78.5 mm²|
|d_min (WAAM)|4 mm|
|d_max (WAAM)|16 mm|

---

### 5.2 Bilinear Material Model

The bilinear model enforces physically correct behaviour: **concrete resists only compression; steel resists only tension**. This is resolved through an inner iterative loop that updates element stiffnesses based on the current stress state.

#### 5.2.1 Principal Stress Calculation (per Gauss point)

For each continuum element $e$ and each Gauss point $i$, the principal stresses and orientation are:

$$\sigma_1, \; \sigma_2 = \frac{\sigma_x + \sigma_y}{2} \pm \sqrt{\left(\frac{\sigma_x - \sigma_y}{2}\right)^2 + \tau_{xy}^2} \tag{6}$$

$$\theta_p = \frac{1}{2} \arctan\left(\frac{2\tau_{xy}}{\sigma_x - \sigma_y}\right) \tag{7}$$

#### 5.2.2 Orthotropic Constitutive Matrix for Concrete

The constitutive matrix is built in principal directions and transformed to global coordinates:

$$D^p = \frac{1}{1 - \nu_1\nu_2}\begin{bmatrix} E_1 & \nu_1 E_2 & 0 \ \nu_1 E_2 & E_2 & 0 \ 0 & 0 & G(1-\nu_1\nu_2) \end{bmatrix} \tag{8}$$

where the principal moduli and Poisson's ratios are:

$$E_i = \begin{cases} E_{cc} = 180, \quad \nu = 0.30 & \text{if } \sigma_i < 0 \text{ (compression)} \ E_{ct} = 4.5, \quad \nu = 0.0075 & \text{if } \sigma_i \geq 0 \text{ (tension)} \end{cases} \tag{9}$$

The global constitutive matrix is obtained by rotation:

$$\mathbf{D}_{e,i} = \mathbf{Q}^T \mathbf{D}^p \mathbf{Q} \tag{10}$$

where $\mathbf{Q}$ is the Voigt rotation matrix for angle $\theta_p$ (Gaynor et al., 2013, Eq. 12).

#### 5.2.3 Steel Truss Stiffness — Bilinear (Tension/Compression)

The Young's modulus of truss element $f$ depends on its current axial force $F_f$:

$$E_s^{(f)} = \begin{cases} E_{\text{hi}} = 5{,}800 & \text{if } F_f \geq 0 \quad \text{(tension — active)} \ E_{\text{lo}} = 0.01 & \text{if } F_f < 0 \quad \text{(compression — deactivated)} \end{cases} \tag{11}$$

The ratio $E_{\text{lo}}/E_{\text{hi}}$ begins at 0.30 and is reduced to 0.025 in steps of 0.025 through the **continuation method** to ensure convergence of the inner stiffness loop.

---

### 5.3 Steel Stiffness Interpolation with WAAM Constraint — Modified Jewett Equation 51

#### 5.3.1 Motivation

The standard truss topology optimisation uses a **linear (unpenalised) interpolation** between the design variable and element stiffness (Gaynor et al., 2013):

$$K_f^{\text{truss,linear}} = \rho_f^s \cdot \frac{E_s^{(f)} A_0}{L_f} \cdot \mathbf{k}_{\text{unit}} \quad (h = 1, \text{ no SIMP penalty}) \tag{12}$$

This is correct because intermediate densities are physically meaningful — they represent bars of intermediate diameter, which WAAM can fabricate. Applying SIMP p=3 to the trusses would destroy this information.

However, a critical fabrication constraint applies: the WAAM equipment has a **minimum printable bead diameter** $d_{\min} = 4$ mm. Elements with $\rho_f^s < \rho_{\min}^{\text{WAAM}} = (d_{\min}/d_0)^2 = 0.16$ would require depositing material at diameters below the equipment's capability. These elements must be **driven to zero** during optimisation — not retained as physical material.

#### 5.3.2 The WAAM-Adapted Interpolation Function

Jewett (2024, MIT Thesis, Sec. 9.3.3) introduced a modified stiffness penalisation function to eliminate low-density elements that would be structurally ineffective without using a post-hoc threshold. His Equation 51 is:

$$E(\rho) = \frac{\rho}{1 + e^{(-\rho + m),c}} \tag{13}$$

Jewett confirmed: _"The technique is used on **both concrete and steel elements** in this work."_ (Jewett, 2024, p. 107)

The function's behaviour:

- For $\rho \gg m$: $E(\rho) \approx \rho$ (nearly linear — preserves d_WAAM proportionality)
- For $\rho \ll m$: $E(\rho) \approx 0$ (severe penalisation — element driven out)
- At $\rho = m$: smooth inflection point (C¹ continuous — compatible with gradient-based MMA)

#### 5.3.3 WAAM-Specific Calibration of Parameter m

In Jewett's original work, $m$ is chosen empirically (~0.2–0.3) to avoid thin unconstructable concrete sheets. In this project, **m has an exact physical interpretation**:

$$\boxed{\rho_{\min}^{\text{WAAM}} = \left(\frac{d_{\min}}{d_0}\right)^2 = \left(\frac{4}{10}\right)^2 = 0.16} \tag{14}$$

This is the normalised area that produces exactly the minimum printable diameter. Setting $m = \rho_{\min}^{\text{WAAM}}$ encodes the fabrication constraint **directly within the optimisation algorithm**, eliminating the need for any post-hoc threshold removal.

The truss stiffness interpolation for WAAM is therefore:

$$E_{\text{WAAM}}(\rho_f^s) = \frac{\rho_f^s}{1 + \exp\left((-\rho_f^s + 0.16)\cdot c\right)} \tag{15}$$

$$K_f^{\text{truss}} = E_{\text{WAAM}}(\rho_f^s) \cdot \frac{E_s^{(f)} \cdot A_0}{L_f} \cdot \mathbf{k}_{\text{unit}} \tag{16}$$

#### 5.3.4 The Aggressiveness Parameter c

The parameter $c$ controls the sharpness of the transition at $\rho = \rho_{\min}$:

|$c$ value|Behaviour|Recommended use|
|---|---|---|
|10–15|Gradual transition|Early iterations (allow exploration)|
|20–25|Standard|Mid-optimisation|
|30–40|Near-binary transition|Final continuation steps|

**Continuation schedule for c:** $c$ is increased in steps alongside the reduction of the bilinear continuation ratio, coordinating both mechanisms toward a crisp final solution.

#### 5.3.5 Contribution over Prior Work

|Aspect|Jewett (2024)|This work|
|---|---|---|
|Parameter m|Empirically chosen|$m = (d_{\min}/d_0)^2$ — physical derivation|
|Fabrication constraint|Minimum concrete thickness|Minimum WAAM bead diameter|
|Applied to steel|Yes (confirmed)|Yes — with WAAM-specific calibration|
|m update on equipment change|Manual re-calibration|Automatic: update $d_{\min}$ only|

---

### 5.4 Concrete Stiffness Interpolation — VTS Method

Since the concrete domain is **fixed and prismatic** in this project, concrete continuum elements are not design variables. They carry their full orthotropic stiffness computed from the bilinear material model (Section 5.2) at each iteration. The standard element stiffness matrix is:

$$\mathbf{K}_e^c = \int_{\Omega_e} \mathbf{B}^T \mathbf{D}_{e,i}(\boldsymbol{\sigma}) \mathbf{B} , dV \tag{17}$$

integrated numerically using 2×2 Gauss quadrature over each Q4 element.

> **Note:** If the concrete volume is later included as a design variable (extension to Phase 3 parametric study), the concrete elements would use Equation 13 with parameter $m_c$ calibrated to the minimum constructable concrete thickness for the WAAM-RC workflow.

---

### 5.5 Stiffness Spreading Method (SSM)

When truss node positions $\mathbf{x}^p$ are updated during optimisation, truss nodes generally do not coincide with continuum mesh nodes. The SSM (Wei, Ma, and Wang, 2014) distributes truss element stiffness to nearby continuum DOFs through a normalised weighting function.

#### 5.5.1 SSM Weighting Function

For truss node $j$ and continuum node $k$ at distance $d_{jk}$, with spreading radius $r$:

$$\hat{\vartheta}_{j,k} = \begin{cases} 1 - \sin!\left(\dfrac{\pi , d_{jk}}{2r}\right) & \text{if } d_{jk} \leq r \ 0 & \text{otherwise} \end{cases} \tag{18}$$

$$\hat{N}_{j,k} = \frac{\hat{\vartheta}_{j,k}}{\displaystyle\sum_{k'} \hat{\vartheta}_{j,k'}} \tag{19}$$

#### 5.5.2 Spread Stiffness Assembly

The stiffness contribution of truss element $e$ spread to the continuum DOF space:

$$\tilde{\mathbf{K}}_e^* = \hat{\mathbf{N}}_e^T , \mathbf{K}_e , \hat{\mathbf{N}}_e \tag{20}$$

where $\hat{\mathbf{N}}_e \in \mathbb{R}^{4 \times N_{\text{dofs}}}$ maps the four DOFs of the truss element to the full continuum DOF vector.

The global stiffness matrix assembles contributions from both phases:

$$\mathbf{K} = \underbrace{\sum_{e \in \Omega_c} \mathbf{K}_e^c}_{\text{concrete}} + \underbrace{\sum_{f \in \Omega_s} \tilde{\mathbf{K}}_f^*(\boldsymbol{\rho}^s, \mathbf{x}^p)}_{\text{steel (SSM-spread)}} \tag{21}$$

---

### 5.6 Sensitivity Analysis

#### 5.6.1 Sensitivity with Respect to Steel Area $\rho_f^s$

Using the adjoint method with the WAAM interpolation function:

$$\frac{\partial C}{\partial \rho_f^s} = -\frac{\partial E_{\text{WAAM}}}{\partial \rho_f^s} \cdot \frac{E_s^{(f)} A_0}{L_f} \cdot \left(\mathbf{T}_f \mathbf{d}_f\right)^T \mathbf{k}_{\text{unit}} \left(\mathbf{T}_f \mathbf{d}_f\right) \tag{22}$$

where the derivative of the interpolation function is:

$$\frac{\partial E_{\text{WAAM}}}{\partial \rho_f^s} = \frac{1 + e^{(-\rho_f^s + m)c} + \rho_f^s \cdot c \cdot e^{(-\rho_f^s + m)c}}{\left(1 + e^{(-\rho_f^s + m)c}\right)^2} \tag{23}$$

This is the **strain energy of element $f$** scaled by the interpolation derivative — physically, it quantifies how much compliance reduction per unit of additional cross-section. Note that Equation 23 reduces to $\partial E / \partial \rho = 1$ when $c \to 0$ (pure linear case), recovering the standard unpenalised truss sensitivity.

#### 5.6.2 Sensitivity with Respect to Nodal Position $x_i^p$

The sensitivity of compliance with respect to the position of truss node $v_i$ accumulates over all truss elements sharing that node:

$$\frac{\partial C}{\partial x_i^p} = -\sum_{f \in \mathcal{E}(v_i)} \mathbf{u}_f^T \frac{\partial \mathbf{K}_f}{\partial x_i^p} \mathbf{u}_f \tag{24}$$

The derivative of the element stiffness through the transformation matrix chain:

$$\frac{\partial \mathbf{K}_f}{\partial x_i^p} = \frac{\partial \mathbf{T}_f^T}{\partial x_i^p} \hat{\mathbf{K}}_f \mathbf{T}_f + \mathbf{T}_f^T \frac{\partial \hat{\mathbf{K}}_f}{\partial x_i^p} \mathbf{T}_f + \mathbf{T}_f^T \hat{\mathbf{K}}_f \frac{\partial \mathbf{T}_f}{\partial x_i^p} \tag{25}$$

with directional cosines $C = \Delta x / L$, $S = \Delta y / L$, and their derivatives with respect to node coordinates (Jewett, 2024, Eqs. 40–42).

> **Implementation note:** Equations 24–25 are the most error-prone sensitivities in the entire algorithm. The PyTorch autograd implementation (Section 8) computes them automatically during development to verify the analytic expressions before production deployment.

---

### 5.7 Method of Moving Asymptotes (MMA)

MMA (Svanberg, 1987) is the outer gradient-based optimiser. At each iteration $k$, it constructs a convex separable approximation of the compliance function:

$$\tilde{C}^{(k)}(\mathbf{x}) = \sum_j \left[\frac{p_j^{(k)}}{U_j^{(k)} - x_j} + \frac{q_j^{(k)}}{x_j - L_j^{(k)}}\right] \tag{26}$$

where $L_j^{(k)}$ and $U_j^{(k)}$ are the **moving asymptotes** that bracket $x_j^{(k)}$.

#### 5.7.1 Asymptote Initialisation and Adaptive Update

Initial asymptotes (iteration 0):

$$L_j^{(0)} = x_j^{(0)} - 0.5(\beta_j - \alpha_j), \quad U_j^{(0)} = x_j^{(0)} + 0.5(\beta_j - \alpha_j) \tag{27}$$

For $k \geq 2$, asymptotes adapt based on oscillation detection:

$$\text{If } (x_j^{(k)} - x_j^{(k-1)})(x_j^{(k-1)} - x_j^{(k-2)}) < 0 \quad \text{(oscillating):}$$ $$L_j^{(k)} = x_j^{(k)} - 0.7,(x_j^{(k-1)} - L_j^{(k-1)}), \quad U_j^{(k)} = x_j^{(k)} + 0.7,(U_j^{(k-1)} - x_j^{(k-1)}) \tag{28}$$

$$\text{If monotonic:}$$ $$L_j^{(k)} = x_j^{(k)} - 1.2,(x_j^{(k-1)} - L_j^{(k-1)}), \quad U_j^{(k)} = x_j^{(k)} + 1.2,(U_j^{(k-1)} - x_j^{(k-1)}) \tag{29}$$

#### 5.7.2 Subproblem Coefficients

$$p_j^{(k)} = \left(U_j^{(k)} - x_j^{(k)}\right)^2 \cdot \max\left(\frac{\partial C}{\partial x_j}, 0\right), \quad q_j^{(k)} = \left(x_j^{(k)} - L_j^{(k)}\right)^2 \cdot \max\left(-\frac{\partial C}{\partial x_j}, 0\right) \tag{30}$$

#### 5.7.3 Subproblem Solution via Bisection

The MMA subproblem is separable — it decomposes into $N$ independent 1D problems solved analytically through KKT conditions. The single volume constraint multiplier $\lambda \geq 0$ is found by bisection:

```
λ_lo = 0,  λ_hi = λ_max
repeat:
    λ = (λ_lo + λ_hi) / 2
    for each j: solve KKT → x_j*(λ) analytically
    evaluate g(x*(λ)) = Σ E_WAAM(ρ_j) A₀ L_j - V_s*
    if g > 0: λ_lo = λ
    if g < 0: λ_hi = λ
until |λ_hi - λ_lo| < tol_λ  (≈ 30 iterations)
```

This bisection is computationally trivial (~30 evaluations) compared to the FEA solve time.

---

### 5.8 WAAM Sizing Module — Variable Diameter Mapping

The direct connection between the TO output and the WAAM head instruction is the key fabrication innovation. Once the optimisation converges, the area of each active truss element maps to a bead diameter:

$$A_f^{\text{WAAM}} = E_{\text{WAAM}}(\rho_f^s) \cdot A_0 \tag{31}$$

$$d_f^{\text{WAAM}} = \sqrt{\frac{4 A_f^{\text{WAAM}}}{\pi}} = d_0 \cdot \sqrt{E_{\text{WAAM}}(\rho_f^s)} \tag{32}$$

The diameter profile $d_f(s)$ along each trajectory translates to a **wire feed speed (WFS)** command for the GMAW-WAAM controller:

$$\text{WFS}(s) = k_{\text{proc}} \cdot \frac{d_f(s)^2}{d_{\text{wire}}^2} \quad [\text{m/min}] \tag{33}$$

where $k_{\text{proc}}$ is an empirical process constant calibrated from Phase 1 deposition tests, and $d_{\text{wire}} = 1.2$ mm is the feedstock wire diameter.

**Active element criterion:** Truss element $f$ is included in the fabricated design if:

$$d_f^{\text{WAAM}} \geq d_{\min} = 4 \text{ mm} \quad \Longleftrightarrow \quad \rho_f^s \geq \rho_{\min}^{\text{WAAM}} = 0.16 \tag{34}$$

This criterion is satisfied automatically by the WAAM interpolation function (Eq. 15) — no post-hoc filtering is required.

---

### 5.9 Complete Algorithm: Step-by-Step

```
INPUT:
  Beam geometry (L, H, b), load P, volume constraint V_s*
  Ground structure: (n+1)×(m+1) node grid, full connectivity
  WAAM parameters: d_min = 4 mm, d_max = 16 mm, d_0 = 10 mm
  Interpolation: m = 0.16, c_init = 15 (increased progressively)
  Continuation: ratio_init = 0.30, ratio_min = 0.025, step = 0.025
  Convergence: tol = 0.001 (inner), tol_C = 0.005 × 10 (outer)

INITIALISATION:
  ρ_f^s = 1.0 for all f (full material)
  x^p = grid positions (uniform)
  D_{e,i} = isotropic concrete (E_cc, ν_cc) for all Gauss points
  ratio = ratio_init;  c = c_init

MAIN LOOP (outer, k = 0, 1, 2, ...):

  ┌─────────────────────────────────────────────────────────┐
  │  STEP 1: Compute SSM weights                            │
  │  N̂_{j,k} from Eqs. 18–19 for current x^p              │
  └─────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────┐
  │  INNER BILINEAR STIFFNESS LOOP (no gradients)           │
  │                                                         │
  │  STEP 2: Assemble K = K_c + Σ K̃_f*(ρ^s, x^p)  Eq.21  │
  │  STEP 3: Solve K d = F                                  │
  │  STEP 4: Compute C = F^T d                             │
  │  STEP 5: For each continuum Gauss point:               │
  │          - Compute σ_1, σ_2, θ_p  (Eqs. 6–7)         │
  │          - Update D_{e,i}          (Eqs. 8–10)         │
  │  STEP 6: For each truss element:                        │
  │          - Check sign of F_f → update E_s^(f) Eq.11   │
  │  STEP 7: Repeat 2–6 until |ΔC/C| < 0.001              │
  └─────────────────────────────────────────────────────────┘

  ┌─────────────────────────────────────────────────────────┐
  │  SENSITIVITY + MMA STEP (with gradients if PyTorch)     │
  │                                                         │
  │  STEP 8: Re-solve FEA with D_{e,i} fixed               │
  │          → C = F^T d (compliance for optimisation)     │
  │  STEP 9: Compute ∂C/∂ρ_f^s  (Eqs. 22–23)             │
  │  STEP 10: Compute ∂C/∂x_i^p  (Eqs. 24–25)            │
  │  STEP 11: MMA update                                    │
  │          - Update asymptotes L_j, U_j  (Eqs. 27–29)   │
  │          - Compute p_j, q_j  (Eq. 30)                  │
  │          - Bisect on λ → x^(k+1)                       │
  │  STEP 12: Project to WAAM bounds (Eqs. 5, 34)          │
  └─────────────────────────────────────────────────────────┘

  STEP 13: Continuation schedule
    if k mod 20 == 0:
        ratio ← max(ratio - 0.025, 0.025)
        c ← min(c + 5, 35)

  STEP 14: Convergence check
    if |C^(k) - C^(k-1)|/C^(k) < 0.005 for 10 iterations
    AND g(ρ^s, x^p) ≤ 0:
        STOP

OUTPUT:
  Optimised ρ_f^s, x^p for all active elements
  → d_f^WAAM = d_0 · sqrt(E_WAAM(ρ_f^s))   [Eq. 32]
  → WFS(s) profile for each trajectory       [Eq. 33]
```

---

## 6. 2D vs 3D Topology Optimisation

### Decision: 2D is Correct and Sufficient for This Project

The beam problem — prismatic cross-section, simply supported, point load at mid-span — has a stress field that is **planar by symmetry**. The stress distribution in the longitudinal-vertical plane (x-y) is what determines the optimal reinforcement layout. Through-thickness stresses in the z-direction (width b) are uniform and small relative to bending stresses.

This is exactly the configuration validated experimentally by Gaynor et al. (2013), Jewett and Carstensen (2019), and Liu et al. (2020), all of whom used 2D formulations and obtained physically correct results. A 3D optimisation on this geometry would produce the same 2D topology extruded in z — at a computational cost scaling as N_z × the 2D cost.

### When 3D Would Add Value

|Structural member|2D sufficient?|3D benefit|
|---|---|---|
|Prismatic beam (this project)|✅ Yes|None|
|Beam under torsion + bending|❌ No|Essential|
|Biaxially loaded column|❌ No|Essential|
|Corbel / hammerhead pier|❌ No|Out-of-plane load paths|
|Shear wall with openings|Partial|z-distribution matters|

### 3D Extension Opportunity (Journal Paper 2 — Numerical Study)

A 3D extension for **stirrup optimisation** is feasible as a numerical study within the Phase 3 paper. The 3D ground structure adds truss elements in the z-direction, allowing the optimiser to discover stirrup positions, spacings, and diameter profiles simultaneously with the longitudinal reinforcement. This has not been done in any prior experimental TO-RC study and would constitute a strong contribution to Journal Paper 2 without requiring additional physical specimens.

---

## 7. FEM Implementation Strategy

### Recommended Architecture: Custom NumPy/SciPy Kernel

The bilinear inner loop requires direct, iteration-by-iteration access to:

- Element stiffness matrices $\mathbf{K}_e$ (to update $\mathbf{D}_{e,i}$ between FEA solves)
- Axial forces $F_f$ per truss element (to switch between $E_{\text{hi}}$ and $E_{\text{lo}}$)
- Gauss-point stresses $\boldsymbol{\sigma}_{e,i}$ (to recompute principal orientations)

No general-purpose FEM library exposes all three simultaneously without significant internal modification. The recommended approach is a **custom Python kernel of ~200 lines** using NumPy for element operations and SciPy sparse for assembly and solve.

### Core Implementation Modules

```python
# fem_core.py  (~200 lines total)
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, factorized

# Q4 shape functions and B-matrix
def B_matrix_Q4(xi, eta, coords):
    dN_dxi = 0.25 * np.array([
        [-(1-eta), (1-eta),  (1+eta), -(1+eta)],
        [-(1-xi),  -(1+xi),  (1+xi),   (1-xi)]
    ])
    J = dN_dxi @ coords              # Jacobian [2×2]
    detJ = np.linalg.det(J)
    dN_dxy = np.linalg.inv(J) @ dN_dxi  # physical derivatives [2×4]
    B = np.zeros((3, 8))
    for k in range(4):
        B[0, 2*k]   = dN_dxy[0, k]
        B[1, 2*k+1] = dN_dxy[1, k]
        B[2, 2*k]   = dN_dxy[1, k]
        B[2, 2*k+1] = dN_dxy[0, k]
    return B, detJ

# WAAM interpolation function (Jewett Eq. 51, WAAM-adapted)
def E_waam(rho, m=0.16, c=20.0):
    return rho / (1.0 + np.exp((-rho + m) * c))

def dE_waam_drho(rho, m=0.16, c=20.0):
    exp_t = np.exp((-rho + m) * c)
    denom = 1.0 + exp_t
    return (denom + rho * c * exp_t) / denom**2

# Truss stiffness [4×4 global]
def Ke_truss(n1, n2, rho_f, A0, E_s, m=0.16, c=20.0):
    dx, dy = n2 - n1
    L = np.sqrt(dx**2 + dy**2 + 1e-12)
    cc, ss = dx/L, dy/L
    k = E_waam(rho_f, m, c) * E_s * A0 / L   # WAAM interpolation applied here
    T = np.array([[cc, ss, 0, 0], [-ss, cc, 0, 0],
                  [0, 0, cc, ss], [0, 0, -ss, cc]])
    k_loc = k * np.array([[1,0,-1,0],[0,0,0,0],[-1,0,1,0],[0,0,0,0]])
    return T.T @ k_loc @ T

# Linear solve (factorised once per outer iteration)
def solve_system(K_free, F_free):
    solver = factorized(K_free.tocsc())   # LU factorisation
    return solver(F_free)                  # reuse for multiple RHS
```

### Library Comparison

|Criterion|Custom NumPy/SciPy|scikit-fem|FEniCS|
|---|---|---|---|
|Access to K_e per element|✅ Direct|⚠️ Requires hack|❌ Not exposed|
|Gauss-point stress update|✅ Native|⚠️ Partial|❌ UFL abstraction|
|SSM sensitivity chain|✅ Full control|⚠️ Requires extension|❌ Not applicable|
|Implementation time|~3 weeks|~1 week|~5 weeks|
|Debugging transparency|✅ Full|✅ Good|⚠️ Black box|
|Scale > 10k DOFs|⚠️ scipy sparse|✅ Native|✅ PETSc|

**Verdict:** Custom implementation is the correct choice. The apparent disadvantage of not using a library is actually an advantage: no library exposes element-level data (D_{e,i} matrices per Gauss point, axial forces per truss, element strain energies) with the granularity required by the bilinear loop.

---

## 8. Role of PyTorch and PyTorch Geometric

PyTorch is used as a **verification and prototyping tool**, not as the production solver. This is an architecturally deliberate choice.

### Justified Uses

**1. Autograd for sensitivity verification (Section 5.6)**

The sensitivity chain for node positions (Equations 24–25) passes through the transformation matrix T, the local stiffness, and the SSM weights — a derivation of ~200 lines in analytic form that is error-prone. PyTorch autograd computes the correct gradients automatically:

```python
# Two-phase separation (architecturally correct)
# Phase 1: inner bilinear loop — NO gradients
with torch.no_grad():
    D_conv = fem.bilinear_stiffness_loop(x_p.detach(), x_s.detach(), ratio)

# Phase 2: compliance computation — autograd ACTIVE, D_conv fixed
K = assemble_K(x_p, x_s, D_conv)      # differentiable in x_p, x_s
C = (F * torch.linalg.solve(K, F)).sum()
C.backward()                            # computes Eqs. 24-25 automatically
# x_p.grad and x_s.grad now contain the verified sensitivities
```

These autograd-computed gradients are compared against the analytic expressions (Eqs. 22–25) at each development milestone. Agreement to machine precision confirms correctness.

**2. PyG scatter_add for SSM (Equations 18–20)**

The SSM weight computation is a message-passing operation: each truss node distributes its stiffness to nearby continuum nodes. `torch_geometric.utils.scatter_add` implements this differentiably:

```python
from torch_geometric.utils import scatter

# N_hat: [N_truss_nodes, N_cont_nodes] — differentiable in truss_positions
N_hat = compute_ssm_weights(truss_positions, cont_positions, r)
# scatter to global DOFs:
K_spread = N_hat.T @ K_truss_local @ N_hat   # differentiable in x^p
```

**3. NetworkX for WAAM trajectory extraction**

The post-processing graph search (Section 9) is implemented with NetworkX, independently of the optimisation solver. This is the highest-value use of the graph framework in the project.

### What PyTorch Is NOT Used For

|Use|Verdict|Reason|
|---|---|---|
|Production solver|❌ Not recommended|Dense `torch.linalg.solve` too slow for large meshes|
|Replacing MMA|❌ Not appropriate|Adam does not respect volume constraints natively|
|Training a GNN surrogate|Deferred|Requires ≥50 completed TO runs as training data|

---

## 9. WAAM Post-Processing Pipeline

After convergence of the TO algorithm, the optimised truss network is converted into printable WAAM trajectories through four sequential steps.

### Step 1: Graph Construction

Active truss elements (those satisfying Equation 34) form a weighted graph $G = (V, E)$ where:

- Nodes: truss node positions $\mathbf{x}^p$
- Edges: active truss elements with attributes ${d_f^{\text{WAAM}}, L_f, A_f}$

### Step 2: Eulerian Path Extraction

To minimise arc restarts (each restart introduces a thermal discontinuity in the bead):

```python
import networkx as nx

# Check Eulerian conditions:
odd_degree_nodes = [n for n, d in G.degree() if d % 2 != 0]

if len(odd_degree_nodes) == 0:
    paths = [list(nx.eulerian_circuit(G))]      # 0 restarts
elif len(odd_degree_nodes) == 2:
    paths = [list(nx.eulerian_path(G,           # 1 restart
                  source=odd_degree_nodes[0]))]
else:
    paths = decompose_to_paths(G)               # minimal restart set
```

### Step 3: Curvature Verification and Spline Smoothing

Each path is smoothed with a cubic spline and verified against the minimum curvature radius constraint of the RoboAMLab:

$$\kappa(s) = \frac{|x'y'' - y'x''|}{(x'^2 + y'^2)^{3/2}} \leq \kappa_{\max} = \frac{1}{R_{\min}} = \frac{1}{60 \text{ mm}} \tag{35}$$

If $\kappa > \kappa_{\max}$ at any point, the spline tension is reduced and the node bound $\mathbf{P}_{\max}$ is tightened at that location for the next TO iteration.

### Step 4: G-Code Generation

The variable diameter profile $d_f(s)$ is converted to wire feed speed commands:

```gcode
; WAAM-RC Reinforcement — TO-V beam
; Diameter range: 4.2–9.8 mm  | Total length: 1847 mm

G90 ; Absolute mode
G21 ; Units: mm
; === TRAJECTORY 1 (main tension path) ===
G0 X0.000 Y12.500 F500  ; Travel to start (no deposition)
; ARC_ON
G1 X48.200 Y15.300 F200 ; D=4.2mm  WFS=1.3m/min
G1 X96.400 Y28.100 F200 ; D=6.8mm  WFS=3.4m/min
G1 X192.0 Y38.500 F200  ; D=9.8mm  WFS=7.1m/min
...
; ARC_OFF
```

---

## 10. Phase 3 Experimental Validation

### Beam Types

Three beam types are tested (3 specimens each = 9 beams total):

|Type|Description|Fabrication|Reinforcement|
|---|---|---|---|
|**C**|Conventional EC2 design|B500B|Straight bars per EC2 Clause 9.2|
|**TO-C**|TO-optimised topology, constant section|WAAM|Optimised path, uniform d = 10 mm|
|**TO-V**|TO-optimised topology, variable section|WAAM|Optimised path, d_f(s) from Eq. 32|

Type TO-C allows direct comparison with Jewett and Carstensen (2019) and Liu et al. (2020). Type TO-V is the novel contribution.

### Test Protocol

**Configuration:** Four-point bending; span = 1.1 m; load points at L/3 and 2L/3; constant-moment zone = L/3.

**Primary comparison metrics:**

- Initial stiffness $k_i$ [kN/mm] in elastic range
- Cracking load $P_{cr}$
- Ultimate load $P_u$
- Mid-span deflection $\delta_{SLS}$ at 60% of $P_u^{\text{Type C}}$
- Failure mode: ductile steel yielding vs. brittle strut crushing
- Material efficiency: $P_u / m_{\text{steel}}$ [kN/kg]
- Energy absorption: area under P-δ curve to δ = 20 mm

### Non-Linear FE Verification

ABAQUS models with:

- CDP for concrete
- Elastoplastic steel (from Phase 1 constitutive models)
- fib bond-slip law (from Phase 1 pull-out parameters)
- As-built geometry from 3D scan

Agreement targets: $\leq 10\%$ on $P_u$; $\leq 15\%$ on initial stiffness.

---

## 11. Innovation Assessment

|Contribution|Status|Evidence of Gap|
|---|---|---|
|First unified TO + WAAM + experimental validation framework|**Original**|Stoiber & Kromoser (2021): explicitly identified as missing|
|Variable-section WAAM mapping: $d_f = d_0\sqrt{E_{\text{WAAM}}(\rho_f)}$|**Original**|All prior experimental studies use constant section (waterjet or rebar)|
|Physical derivation of m: $m = (d_{\min}/d_0)^2$|**Original extension of Jewett (2024)**|Jewett uses empirical m; this project derives it from equipment specs|
|WAAM interpolation function encoding fabrication constraint in the optimizer|**Original**|Eliminates post-hoc threshold filtering; fabrication-aware TO|
|Bond characterisation: as-printed WAAM vs B500B in C40/50|**Original**|Tischner et al. (2023): notes gap for variable-diameter bars|
|Eulerian path extraction for multi-arc WAAM trajectories|**Original**|Jewett uses Rhino/Grasshopper manual post-processing|
|Coupling m to equipment d_min: automatic recalibration|**Original**|No prior TO study embeds process limits in the interpolation parameter|

---

## 12. Key References

- **Gaynor, Guest, Moen (2013).** Reinforced concrete force visualization and design using bilinear truss-continuum topology optimization. _J. Struct. Eng._ 139(4):607–618. _(Foundation algorithm — bilinear hybrid framework, MMA, sensitivity analysis)_
    
- **Jewett, Carstensen (2019).** Experimental investigation of strut-and-tie layouts in deep RC beams designed with hybrid bi-linear topology optimization. _Eng. Struct._ 197, 109322. _(Primary experimental benchmark)_
    
- **Jewett, J.L. (2024).** Experimental Evaluation of RC Beams Designed Using Topology Optimization. _MIT Thesis, Chapter 9._ _(Moving nodes + SSM + VTS + modified stiffness interpolation — Eq. 51)_
    
- **Liu, Jewett, Carstensen (2020).** Experimental investigation of topology-optimized deep RC beams with reduced concrete volume. _RILEM Bookseries_ 28:601–611. _(Bond failure study — motivates Phase 1 surface condition investigation)_
    
- **Shao et al. (2025).** Improving the ductility of concrete beams reinforced with topologically optimized steel. _ASCE J. Struct. Eng._ 151(4):04025018. _(Most recent experimental comparator — bilinear TO on UHPC)_
    
- **Wei, Ma, Wang (2014).** The stiffness spreading method for layout optimization of truss structures. _Struct. Multidiscip. Optim._ 49:667–682. _(SSM mathematical foundation — Eqs. 18–20)_
    
- **Svanberg, K. (1987).** The method of moving asymptotes — a new method for structural optimization. _Int. J. Numer. Methods Eng._ 24:359–373. _(MMA algorithm)_
    
- **Tischner et al. (2023).** Bond behavior of WAAM reinforcements in comparison to conventional steel reinforcements. _Construction Materials_ 3(2):217–232. _(Phase 1 precursor — pull-out of WAAM bars)_
    
- **Stoiber, Kromoser (2021).** Topology optimization in concrete construction: a systematic review. _Struct. Multidiscip. Optim._ 64:1725–1749. _(Identifies experimental gap this thesis closes)_
    
- **Evans et al. (2022).** A review of WAAM for steel construction. _Structures_ 44:1506–1522. _(WAAM process capabilities and geometric tolerances)_
    
- **Meng, Gardner (2025).** Blended structural optimization for wire-and-arc additively manufactured beams. _Eng. Struct._ 326, 119337. _(Contextualises project in current 2025 research agenda)_
    
- **Eurocode 2 (2004).** Design of concrete structures — Part 1-1: General rules. BSI. _(Basis for Phase 2 and conventional beam design)_
    

---

_Document version: April 2026 | Incorporates all updates from methodology development sessions including: WAAM-adapted Jewett Eq. 51 with physical derivation of m, linear truss interpolation (h=1) distinction from SIMP, MMA complete derivation, PyTorch role clarification, FEM implementation strategy, 2D vs 3D justification, and Eulerian path extraction for WAAM G-code._
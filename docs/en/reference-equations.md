<p align="right"><a href="../en/reference-equations.md">English</a> · <a href="../zh/reference-equations.md">中文</a></p>

# Governing equations reference

- **Type:** Reference
- **Audience:** Researchers verifying the exact PDEs, sign conventions, constitutive laws, and diagnostic definitions implemented in QuaST 0.2.0.
- **Prerequisites:** Familiarity with continuum mechanics and mantle convection nondimensionalization.
- **Outcome:** Authoritative mathematical specification of every equation solved or diagnosed by `QuaST`.

---

## Nondimensionalization and notation

QuaST solves in nondimensional units anchored to layer depth $d$, imposed temperature drop $\Delta T$, thermal diffusivity $\kappa$, and reference viscosity $\eta\_{\mathrm{ref}}$. Convert to and from SI units with `MantleScales` and `params_from_si`.

| Quantity | Scale | Julia symbol / field |
|---|---|---|
| Length | $d$ (box height or annulus gap $R\_1 - R\_0$) | `x`, `y`, `h = height(g, x, y)` |
| Temperature | $\Delta T$ | `T = Tbar + theta`, `theta` |
| Time | $d^2 / \kappa$ | `t`, `dt` |
| Velocity | $\kappa / d$ | `ux`, `uz` |
| Strain rate | $\kappa / d^2$ | $\boldsymbol\varepsilon(\mathbf u) = (\nabla\mathbf u + \nabla\mathbf u^{\mathsf T})/2$, $\dot\varepsilon\_{\mathrm{II}} = \sqrt{\frac{1}{2}\boldsymbol\varepsilon:\boldsymbol\varepsilon}$ |
| Viscosity | $\eta\_{\mathrm{ref}}$ | `eta / eta_ref` |
| Dynamic pressure / stress | $\eta\_{\mathrm{ref}} \kappa / d^2$ | `pv`, `txx`, `tyy`, `txy` |
| Rayleigh number | $\mathrm{Ra} = \rho\_0 g \alpha\_0 \Delta T d^3 / (\kappa \eta\_{\mathrm{ref}})$ | `Params.Ra` |
| Dissipation number | $\mathrm{Di} = \alpha\_0 g d / c\_p$ | `Params.Di` |

---

## Momentum and continuity (Stokes)

The flow is quasi-static (infinite Prandtl number). On `CartesianBox` and mapped 2-D geometries (`PolarAnnulus`, `FreeSurfaceBox`, `FreeSurfaceAnnulus`), the momentum and mass equations are:

$$
-\nabla\cdot\left(2\eta_{\mathrm{eff}}\,\boldsymbol\varepsilon'(\mathbf u)\right) + \nabla p = \mathbf f + \nabla\cdot(a\,\boldsymbol\tau^{n})
$$

$$
\nabla\cdot(\bar\rho\,\mathbf u) = 0
$$

- **Deviatoric projection (`Params.deviatoric`):** `false` (default, Boussinesq) uses $\boldsymbol\varepsilon' = \boldsymbol\varepsilon$; `true` (compressible anelastic) uses the 3-D deviatoric projection $\boldsymbol\varepsilon' = \boldsymbol\varepsilon - \frac{1}{3}(\nabla\cdot\mathbf u)\mathbf I$.
- **Mass conservation (`mass_form`):** `:boussinesq` (default when `refstate === nothing`, or TALA) sets $\bar\rho = 1$; `:anelastic` (ALA with `refstate`) assembles the full Galerkin form $\int q\,(\bar\rho\,\nabla\cdot\mathbf u + \mathbf u\cdot\nabla\bar\rho)\,\mathrm dV = 0$ (multiplied by `rho_multiplier` when present).
- **Anelastic pressure compressibility (`Params.compress_p = true`):** adds $-\bar\rho\,\mathrm{Di}\,\gamma\,p\,\nabla h$ to the upward body force with $\gamma = \texttt{compress\_gamma}$.
- **Horizontally periodic Cartesian domains (`seam = :periodic_x`):** available on `CartesianBox` and `FreeSurfaceBox`. Left and right faces wrap periodically; when both horizontal walls are `:free` (or `:open`), the uniform horizontal translation nullspace $(1, 0)$ is removed by the `:x_translation` velocity gauge and any nonzero net horizontal body force is refused.
- **Axisymmetric spherical shell (`AxisymmetricShell`):** uses exact cylindrical coordinates $(r\_c, z\_c)$ with volume weight $2\pi r\_c\,\mathrm dA$, hoop strain $\varepsilon\_{\phi\phi} = u\_r / r\_c$, and divergence $\nabla\cdot\mathbf u = \partial u\_r/\partial r\_c + u\_r/r\_c + \partial u\_z/\partial z\_c$.

### Body force

The upward direction is $\nabla h$ ($\hat{\mathbf e}\_y$ on the box, $\hat{\mathbf e}\_r$ on the annulus and axisymmetric shell):

$$
\mathbf f = \mathrm{Ra}\,\Bigl[\bar\rho\bar\alpha\,\theta - \sum_i B_i\bigl(\Gamma_i(h, T) - \Gamma_i(h, \bar T)\bigr) - \sum_k B_k\,C_k\Bigr]\,\nabla h
$$

- When `MaterialModel` carries 2-D `ThermoTable` data, the buoyancy scalar is replaced at every quadrature point by the tabulated density contrast $-\mathrm{Ra}\,(\rho(T, P, \mathbf w) - \bar\rho(h)) / (\rho\_0\alpha\_0\Delta T)$.
- `Params.rho_multiplier` scales thermal buoyancy and anelastic mass density; it does not rescale phase-transition anomalies.

---

## Conductive base state and energy equation

The energy equation advances the perturbation $\theta = T - \bar T$ with variable-step BDF2 (backward Euler on step 0). With step ratio $w = \Delta t / \Delta t\_{\mathrm{prev}}$:

$$
a = \frac{2w + 1}{1 + w}, \qquad b = 1 + w, \qquad c = \frac{w^2}{1 + w}
$$

$$
\bar\rho c_p^{\mathrm{eff}}\left(\frac{a\theta^{n+1} - b\theta^n + c\theta^{n-1}}{\Delta t} + (\mathbf u - \mathbf u_{\mathrm{mesh}})\cdot\nabla\theta^{n+1}\right) - \nabla\cdot\bigl((k + \nu_{\mathrm{ev}})\nabla\theta^{n+1}\bigr) = -\bar\rho c_p^{\mathrm{eff}}\,(\mathbf u - \mathbf u_{\mathrm{mesh}})\cdot\nabla\bar T + \mathcal S
$$

- **ALE mesh velocity ($\mathbf u\_{\mathrm{mesh}}$):** zero on static geometries; set by `ale_mesh_velocity` on `FreeSurfaceBox` and `FreeSurfaceAnnulus`.
- **Optional energy terms ($\mathcal S$):**
  - Radiogenic decay (`H_half_life`): scales volumetric heating by $2^{-(t+\Delta t)/t\_{1/2}}$ while keeping $\bar T$ fixed at initial $H$.
  - Density-weighted heating (`rho_heating`): adds $-T\,H$.
  - Adiabatic heating (`Di > 0`, `heating_adiabatic`): adds $-\mathrm{Di}\,\bar\rho\bar\alpha\,T\,u\_h$.
  - Viscous / VEP dissipation (`Di > 0`, `heating_dissipation`): adds $(\mathrm{Di}/\mathrm{Ra})\,\Phi\_{\mathrm{irr}}$, equal to $2\eta\,\boldsymbol\varepsilon':\boldsymbol\varepsilon'$ for viscous/viscoplastic flow and $\Phi\_{\mathrm{visc}} + \Phi\_{\mathrm{pl}}$ (excluding reversible elastic power $\dot W\_{\mathrm{el}}$) under active Maxwell/VEP flow.
  - Melt heat advection (`two_phase` with `melt_heat_advection = true`): replaces solid velocity $\mathbf u$ in the energy advection term by the volume-averaged velocity $\mathbf u\_{\mathrm{heat}} = (1 - \phi)\mathbf u\_s + \phi\mathbf u\_f$.
  - Latent heat (`phases`, `latent_mode`): multiplies advection/time-derivative by apparent capacity $1 + \sum\_i \lambda\_i\,\partial\Gamma\_i/\partial T$ and adds $-\sum\_i \lambda\_i\,(\partial\Gamma\_i/\partial h)\,u\_h$.
  - Entropy viscosity ($\nu\_{\mathrm{ev}}$): elementwise $\nu\_e = \min(c\_{\mathrm{ev}} h\_e^2 R\_e / \sigma,\ c\_{\max}|\mathbf u| h\_e)$ with $h\_e = \sqrt{2}\,h$ (zero on Dirichlet wall rows).

### Conductive base profiles

| Geometry | Base temperature $\bar T$ | Critical $H$ for wall Nusselt |
|---|---|---|
| `CartesianBox` | $\bar T(y) = (1 - y) + \frac{H}{2}\,y(1 - y)$ | none (linear/quadratic profile) |
| `PolarAnnulus`, `FreeSurfaceAnnulus` ($R\_1 - R\_0 = 1$) | $\bar T(r) = \left(1 - \frac{H(R\_1^2 - R\_0^2)}{4}\right)\frac{\ln(R\_1/r)}{\ln(R\_1/R\_0)} + \frac{H}{4}(R\_1^2 - r^2)$ | $H\_{\mathrm{crit}} = \frac{4}{(R\_1^2 - R\_0^2) - 2 R\_0^2 \ln(R\_1/R\_0)} \approx 2.4127$ (for $1.22 / 2.22$) |
| `AxisymmetricShell` ($R\_1 - R\_0 = 1$) | Spherical conduction solution of $r^{-2}\frac{\mathrm d}{\mathrm dr}(r^2\bar T') = -H$ with $\bar T(R\_0)=1$, $\bar T(R\_1)=0$ | Inner-wall gradient reverses at high $H$ |

---

## Rheology, plasticity, viscoelasticity, and damage

### Viscous creep laws (`Params.eta_law`)

All laws are clipped to `[eta_min, eta_max]` (or smooth floor `eta_soft > 0`), multiplied by optional `eta_multiplier`, compositional factor $\prod\_k \Delta\eta\_{C,k}^{C\_k}$, and melt factor $\exp(-\alpha\_{\mathrm{melt}}\phi)$, then divided by `eta_ref`.

| `eta_law` | Formula ($z = \text{height}$, $d = 1 - z$) |
|---|---|
| `:expT` | $\eta = \exp(-\ln(\Delta\eta\_T)\,T)$ (`deta_T = 1` is isoviscous) |
| `:expTz` | $\eta = \exp(-b\,T + c\,d)$ (`eta_b = b`, `eta_c = c`) |
| `:arrhenius` | $\eta = \exp\bigl(E\,[1/(T + T\_0) - 1/(1 + T\_0)]\bigr)$ |
| `:tosi` | Tosi et al. (2015) viscoplastic law in absolute units via `TosiLaw` |
| `:composite` | Diffusion + dislocation (+ optional Peierls creep & grain-size factor $(d\_g / d\_0)^m$) |

For `:composite` with $T\_{\mathrm{nd}} = \max(T + T\_0,\ T\_{\mathrm{cut}})$:

$$
\eta_{\mathrm{diff}}^{-1} = A_d \left(\frac{d_g}{d_0}\right)^{-m} \exp\left(-\frac{E_d + V_d\,d}{T_{\mathrm{nd}}}\right),
\qquad
\eta_{\mathrm{disl}}^{-1} = A_s \exp\left(-\frac{E_s + V_s\,d}{n\,T_{\mathrm{nd}}}\right)\dot\varepsilon_{\mathrm{II}}^{(n-1)/n}
$$

When `peierls_A > 0`, Peierls creep adds a third parallel strain-rate branch (Mei et al. 2010 / Kameyama et al. 1999):

$$
\dot\varepsilon_P(\tau) = A_P \left(\frac{\tau}{\sigma_P}\right)^{n_P} \exp\left(-\frac{E_P + V_P\,d}{T_{\mathrm{nd}}}\left(1 - \min\bigl(\tau/\sigma_P, 1\bigr)^{p_P}\right)^{q_P}\right)
$$

Under `comp_rule = :isostress` (default), all active branches share stress $\tau$ and sum strain rates $\dot\varepsilon\_{\mathrm{diff}} + \dot\varepsilon\_{\mathrm{disl}} + \dot\varepsilon\_P = \dot\varepsilon\_{\mathrm{II}}$, solved to `COMP_ISO_TOL = 1e-15`; `:isostrain` takes the harmonic mean at total $\dot\varepsilon\_{\mathrm{II}}$.

### Drucker–Prager yielding, tensile cutoff, and strain weakening

$$
\tau_{\mathrm{DP}} = f(\chi)\bigl[(c_0 + c_{\mathrm{grad}}\,d)\cos\phi + (\sin\phi + \mu_{\mathrm{grad}}\,d)\,p\bigr],
\qquad
f(\chi) = 1 - (1 - f_{\mathrm{weak}})\,\chi
$$

When `yield_tensile` ($\sigma\_T < \infty$) is set on `Params` or `MaterialSpec`, a Rankine/Griffith tensile cutoff caps the maximum tensile principal stress $\sigma\_1 = -p + \tau\_{\mathrm{II}} \le f(\chi)\sigma\_T$:

$$
\tau_y = \min\Bigl(\tau_{\mathrm{DP}},\ \max\bigl(p + f(\chi)\,\sigma_T,\ 0\bigr),\ \tau_{\max}\Bigr)
$$

The unregularized plastic viscosity is $\eta\_{\mathrm{pl}} = \tau\_y / (2\max(\dot\varepsilon\_{\mathrm{II}}, \dot\varepsilon\_{\min}))$. When `yield_damper` ($\eta\_d > 0$) is active, QuaST applies ASPECT's harmonic Perzyna blend $\eta\_{\mathrm{pl,damped}} = (\eta\_d + \eta\_{\mathrm{pl}}) / (1 + \eta\_d / \eta\_v)$ and takes $\eta\_{\mathrm{eff}} = \min(\eta\_v, \eta\_{\mathrm{pl,damped}})$ (reducing to $\min(\eta\_v, \eta\_{\mathrm{pl}})$ at $\eta\_d = 0$). On standalone `Params`, $\tau\_{\mathrm{DP}}$ keeps signed pressure $p$ (so negative pressure reduces yield strength and pairs directly with `yield_tensile`, with final $\tau\_y$ clamped to $\ge 0$); on `MaterialSpec`, pressure is clamped to $\max(p, 0)$ unless finite `yield_tensile` is set. Strain weakening $\chi \in [0, 1]$ evolves via BDF2 advection-source-healing (`weak_mode = :rate | :linear`, `weak_heal_time`) with optional entropy viscosity stabilization (`weak_ev`, `weak_ev_cmax`).

### Maxwell viscoelasticity, stress advection, and VEP return mapping

With shear modulus $G$ (`shear_modulus` or `G_fun`) and Maxwell time $\tau\_M = \eta / G$:

$$
\eta_{\mathrm{ve}} = \frac{1}{1/\eta + 1/(G\,\Delta t)},
\qquad
a = \frac{\eta}{\eta + G\,\Delta t},
\qquad
\boldsymbol\tau^{n+1} = \frac{\mathcal R(\tilde{\boldsymbol\tau}^n) + 2 G\,\Delta t\,\hat{\boldsymbol\varepsilon}^{\,n+1}}{1 + \Delta t / \tau_M}
$$

- **Eulerian stress advection (`maxwell_advection = :cn | :be | :bdf2`):** before the pointwise rotation/update, `solve_semquad_maxwell_advect` advances $(\tau\_{xx}, \tau\_{yy}, \tau\_{xy})$ by $\partial\boldsymbol\tau/\partial t + (\mathbf u - \mathbf u\_{\mathrm{mesh}})\cdot\nabla\boldsymbol\tau = \nabla\cdot((\kappa\_\tau + \nu\_{\mathrm{ev}})\nabla\boldsymbol\tau)$ to produce $\tilde{\boldsymbol\tau}^n$ while preserving deviatoric symmetry. On `AxisymmetricShell`, the diffusion operator includes exact cylindrical tensor-Laplacian curvature coupling and polar symmetry boundary condition $\tau\_{Rz}(0, z) = 0$. With `:none` (default), $\tilde{\boldsymbol\tau}^n = \boldsymbol\tau^n$.
- **Objective rotation $\mathcal R(\tilde{\boldsymbol\tau}^n)$:** `maxwell_corotation = :linear` uses linearized Jaumann $1 + \Delta t\,\mathrm{ad}\_{\mathbf W}$ (valid for $2|\mathbf W|\min(\Delta t, \tau\_M) \le 0.1$); `:exact` integrates the exact 2×2 matrix exponential `maxwell_stress_corotate_exact` with zero norm/trace drift.
- **True VEP return mapping (`maxwell_vep = :return_mapping`):** forms the viscoelastic trial stress $\boldsymbol\tau\_{\mathrm{tr}} = 2\eta\_{\mathrm{ve}}\hat{\boldsymbol\varepsilon} + a\,\mathcal R(\tilde{\boldsymbol\tau}^n)$ and radially projects $|\boldsymbol\tau\_{\mathrm{tr}}|\_{\mathrm{II}} > \tau\_y$ onto $\tau\_y$ (plus optional viscous damper $\eta\_d$), supplying both the consistent tangent viscosity and elastic load.
- **Exact VEP energy partition (`vep_dissipation`, `semquad_vep_energy_partition`):** splits mechanical power $P\_{\mathrm{mech}} = \boldsymbol\tau^{n+1} : \hat{\boldsymbol\varepsilon}$ into irreversible dissipation $\Phi\_{\mathrm{irr}} = \Phi\_{\mathrm{visc}} + \Phi\_{\mathrm{pl}} = (\tau\_{\mathrm{II}}^{n+1})^2 / \eta\_v + 2\tau\_{\mathrm{II}}^{n+1}\dot\varepsilon\_{\mathrm{pl}}$ and reversible elastic storage rate $\dot W\_{\mathrm{el}} = \boldsymbol\tau^{n+1} : (\boldsymbol\tau^{n+1} - \mathcal R(\tilde{\boldsymbol\tau}^n)) / (2 G\,\Delta t)$, satisfying $P\_{\mathrm{mech}} = \Phi\_{\mathrm{irr}} + \dot W\_{\mathrm{el}}$ identically.

### Paleowattmeter grain-size evolution

Active when `grain_m > 0`, `grain_k > 0`, or `grain_recryst > 0` (Austin & Evans 2007; Bercovici & Ricard 2012; Rozel et al. 2011):

$$
\frac{\mathrm D d_g}{\mathrm Dt} = \frac{k_g}{p_g\,d_g^{p_g - 1}}\exp\left(-\frac{E_g + V_g\,d}{T_{\mathrm{nd}}}\right) - \gamma_{\mathrm{recryst}}\,\Psi_{\mathrm{disl}}\,d_g^2
$$

Integrated in $\ln d\_g$ via positivity-preserving Strang-split reaction + transport (`grain_adv_scheme = :cn | :be | :bdf2`, where `:bdf2` uses self-starting second-order L-stable TR-BDF2 inside each Strang step) clamped to `[grain_min, grain_max]`.

---

## Phase transitions, melting, two-phase flow, and core cooling

### Phase transitions and latent heat

$$
\Gamma_i(h, T) = \frac{1}{2}\left[1 + \tanh\left(\frac{(z_{0,i} - h) - s_i\,(T - T_{\mathrm{ref},i})}{w_i}\right)\right]
$$

$$
\gamma_i = \frac{s_i\,\rho_0\,g\,d}{\Delta T},
\qquad
\Delta S_{A,i} = \frac{\gamma_i\,\Delta\rho_i}{\rho_0^2},
\qquad
\lambda_i = -\frac{T_{\mathrm{abs},i}\,\Delta S_{A,i}}{c_p}
$$

With `latent_mode = :per_phase`, each transition carries its signed $\lambda\_i$ (positive Clapeyron slope heats downwellings; negative cools them).

### Katz (2003) peridotite partial melting

Equilibrium melt fraction $F\_{\mathrm{eq}}(T, P, X\_{\mathrm{H\_2O}})$ follows the parameterized anhydrous/hydrous solidus, lherzolite liquidus, and cpx-out curve of Katz et al. (2003). On tracers, incremental melt generation $\Delta F = \max(F\_{\mathrm{eq}} - F\_{\mathrm{dep}}, 0)$ updates depletion $F\_{\mathrm{dep}}$, caps retained porosity at `phi_max` (extracting excess melt), applies latent cooling $-(L\_{\mathrm{melt}} / (c\_p\Delta T))\,\Delta F / \Delta t$, and weakens viscosity by $\exp(-\alpha\_{\mathrm{melt}}\phi)$.

### Two-phase Darcy–Stokes compaction

Lock-free symmetric 3-field McKenzie (1984) / Dannberg & Heister (2016) system for solid velocity $\mathbf u\_s$, fluid pressure $p\_f$, and compaction pressure $p\_c = -\xi(\phi)\nabla\cdot\mathbf u\_s$ (total pressure $p\_t = p\_f + p\_c$ and compaction viscosity $\xi(\phi) = \eta\_s / \phi$ by default; discretized on $Q\_p / Q\_{p-1}(p\_f) / Q\_{p-1}(p\_c)$ or locally conservative $Q\_p / Q\_{p-1}(p\_f) / P\_{-(p-1)}(p\_c)$):

$$
-\nabla\cdot\left(2\eta\,\boldsymbol\varepsilon'(\mathbf u_s)\right) + \nabla p_f + \nabla p_c = \mathbf f,
\qquad
-\nabla\cdot\mathbf u_s - \nabla\cdot\!\left(\frac{k_0\,\phi^{n_{\mathrm{perm}}}}{\eta_f}(\nabla p_f - \rho_f\mathbf g)\right) = \Gamma_{\mathrm{src}},
\qquad
-\nabla\cdot\mathbf u_s - \frac{p_c}{\xi(\phi)} = 0
$$

Reduces identically to incompressible Taylor–Hood Stokes ($p\_c = 0$) wherever $\phi = 0$. Under compressible anelastic ALA (`refstate` with `mass_form = :anelastic`), the Darcy stiffness, compaction mass, continuity equation, and solid-frame porosity transport carry the reference density weight $\bar\rho(h)$, conserving $\int \bar\rho\,\phi\,\mathrm dV$ in closed domains.

Inside `run_semquad_simulation` (`two_phase = TwoPhaseModel(...)`), porosity $\phi$ and optional equilibrium bulk volatiles $X$ advance in solid-frame conservative form (avoiding $1/\phi$ fluid-velocity blowup as $\phi \to 0$):

$$
\frac{\partial\phi}{\partial t} + \nabla\cdot\bigl(\phi(\mathbf u_s - \mathbf u_{\mathrm{mesh}})\bigr) = -\frac{p_c}{\xi(\phi)} + \Gamma_{\mathrm{src}} + \nabla\cdot\bigl((\kappa_\phi + \nu_{\mathrm{ev}})\nabla\phi\bigr)
$$

$$
\mathbf u_{\mathrm{eff},X} = \frac{\phi\,\mathbf u_f + (1 - \phi)\,D\,\mathbf u_s}{\phi + (1 - \phi)\,D},
\qquad
\frac{\partial X}{\partial t} + \nabla\cdot\bigl(X(\mathbf u_{\mathrm{eff},X} - \mathbf u_{\mathrm{mesh}})\bigr) = \nabla\cdot\bigl((\kappa_X + \nu_{\mathrm{ev}})\nabla X\bigr)
$$

where $D = X\_s / X\_f > 0$ (`volatile_D`) is the solid/melt partition coefficient. When `melting_model = KatzMeltingModel(...)` is also supplied without tracers, the Eulerian equilibrium melt increment feeds $\Gamma\_{\mathrm{src}}$ and latent cooling directly. The exact 1-D Barcilon & Richter (1986) solitary porosity wave ($n = 3$, $m = 0$, amplitude $A = \phi\_{\max}/\phi\_0$, wave speed $c / w\_0 = 2A + 1$) is provided by `solitary_wave_profile`.

### 1-D parameterized core cooling

`CoreCoolingModel` updates the nondimensional core–mantle boundary temperature $T\_{\mathrm{cmb}}$ from the mean CMB heat flux $q\_{\mathrm{cmb}}$:

$$
C_{\mathrm{eff}}(T_{\mathrm{cmb}})\,\frac{\mathrm dT_{\mathrm{cmb}}}{\mathrm dt} = -\,\texttt{geom\_factor}\cdot q_{\mathrm{cmb}} + Q_{\mathrm{rad0}}\,2^{-t/t_{1/2}}
$$

where $C\_{\mathrm{eff}}(T\_{\mathrm{cmb}})$ combines sensible core heat capacity (`C_core`) with inner-core crystallization latent and gravitational heat (`C_ic_scale`, `T_ic_start`, `ic_power`), and `Q_rad0` decays with `half_life`.

---

## ALE free surface, FSSA, and surface processes

On `FreeSurfaceBox` and `FreeSurfaceAnnulus`, top/bottom surface elevations $h\_s$ evolve kinematically with optional surface processes $\mathcal P(h\_s)$:

$$
\frac{\partial h_s}{\partial t} + u_t\,\frac{\partial h_s}{\partial s} = u_n + \mathcal P(h_s)
$$

- **Implicit FSSA stabilization (Kaus et al. 2010; Rose et al. 2017):** adds the symmetric PSD boundary bilinear form $\theta\_{\mathrm{fs}}\,\Delta t\,\gamma\_{\mathrm{fs}} \int\_{\Gamma\_s} (\mathbf u\cdot\mathbf n)(\mathbf v\cdot\mathbf n)\,\mathrm dS$ (plus finite-slope correction) to the Stokes velocity block `K_extra`.
- **Surface processes (`AbstractSurfaceProcess` and linear diffusion):** built-in linear surface diffusion (`fs_kappa_surf`, $\kappa\_s\nabla\_s^2 h\_s$), `NonlinearHillslopeProcess` (Roering et al. 1999 critical-slope diffusion with slope limit $S\_c$), and `FluvialPelagicProcess` (Braun & Willett 2013 implicit stream-power incision $-K\_{\mathrm{sp}} A^{m\_{\mathrm{sp}}} |\nabla h\_s|^{n\_{\mathrm{sp}}}$ plus marine pelagic sedimentation).
- **Water / GIA loads (`WaterLoadModel`):** applies normal traction $-\gamma\_w \max(y\_{\mathrm{sea}} - h\_s, 0)\,\mathbf n$ (or a custom `(x, t)` closure) on the open free surface.
- **Conservative ALE transport (Donea et al. 2004; Formaggia & Nobile 2004):** CG transport solvers (`energy`, `composition_ev`, `two_phase_transient`, `maxwell_advect`, `grain_size_transport`) use the two-mesh conservative mass operator $M(t^{n+1})y^{n+1} - M(t^n)y^n$ (3-mesh BDF2 with `fs_prev_*` checkpoint persistence) to satisfy exact discrete GCL and global conservation; Eulerian DG-SEM (`dg_ale.jl`) splits Piola fluid fluxes on $\Omega^n$ from 2-point $\tau$-GL mesh fluxes and enforces bounds with a local face-neighborhood BFS conservative limiter; Lagrangian PIC tracers carry physical volume weights $w\_p$ with mass-conserving AMR split/merge control.

---

## Diagnostic and adjoint definitions

### Nusselt numbers and energy closure

| Family | Definition | Where reported |
|---|---|---|
| **A (wall gradient, default)** | Box: $\mathrm{Nu}\_{\mathrm{top}} = 1 + \frac{H}{2} - \langle\partial\theta/\partial y\rangle\_{\mathrm{top}}$, $\mathrm{Nu}\_{\mathrm{bot}} = 1 - \frac{H}{2} - \langle\partial\theta/\partial y\rangle\_{\mathrm{bot}}$. Mapped: $\langle -\partial T/\partial n \rangle\_{\mathrm{wall}} / (-\mathrm d\bar T/\mathrm dh)\_{\mathrm{wall}}$. | `history.csv` columns 3–4 |
| **B (steady CBF)** | Summed residual of the steady energy operator on wall DOFs (`semquad_nu_cbf`). | Optional `Nu_cbf_top`, `Nu_cbf_bot` (`nu_cbf = true`) |
| **C (transient CBF)** | Summed residual of the full BDF2 energy operator (matches ASPECT `heat flux statistics`). | Exact discrete budget audit (`examples/nusselt_audit.jl`) |

Steady-state energy balance on the unit-depth box satisfies $\mathrm{Nu}\_{\mathrm{top}} - \mathrm{Nu}\_{\mathrm{bot}} = H$. Mechanical balance satisfies $\mathrm{Ra}\,W = U$, where $W = \frac{1}{A}\int f\_h u\_h\,\mathrm dV$ and $U = \frac{1}{A}\int 2\eta\,\boldsymbol\varepsilon':\boldsymbol\varepsilon'\,\mathrm dV$.

### Geodynamic observables

- **CBF dynamic topography (`semquad_dynamic_topography`):** solves the consistent boundary flux equation for wall normal stress $\sigma\_{nn}$ (Zhong, Gurnis & Hulbert 1993) and scales $h\_{\mathrm{dyn}} = \mp \sigma\_{nn} / (\Delta\rho\,g)$.
- **Gravity & geoid (`semquad_gravity_geoid`):** 2-D Cartesian cosine/Fourier or cylindrical harmonic potential $U\_k$ combining internal density anomalies and top/bottom boundary deflections, yielding geoid height $N = U / g$, free-air gravity anomaly $\delta g$, and admittance $Z\_k = \delta g\_k / h\_k$.
- **Plate kinematics (`semquad_plate_diagnostics`):** Tackley (2000) plateness $P\_{80} = 1 - f\_{80}/0.8$, $L^2$ localization (`plateness_l2`), mobility $M = u\_{\mathrm{rms,surf}} / V\_{\mathrm{rms}}$, and trench/ridge detection from surface tangential divergence ($\partial u\_t/\partial s$ on boxes/annuli, or spherical surface divergence $\frac{1}{r\cos\phi}\frac{\partial}{\partial\phi}(u\_\phi\cos\phi)$ on `AxisymmetricShell`).

### Discrete Stokes–energy adjoint and PDE-constrained inversion

For a scalar objective $\Phi(\mathbf x, m)$ and coupled residual $\mathbf R(\mathbf x, m) = \mathbf 0$ with state $\mathbf x = (\mathbf u, p, \theta)$:

$$
\left(\frac{\partial\mathbf R}{\partial\mathbf x}\right)^{\mathsf T}\boldsymbol\lambda = \left(\frac{\partial\Phi}{\partial\mathbf x}\right)^{\mathsf T},
\qquad
\frac{\mathrm d\Phi}{\mathrm dm} = \frac{\partial\Phi}{\partial m} - \sum_n \boldsymbol\lambda_n^{\mathsf T}\frac{\partial\mathbf R_n}{\partial m}
$$

Implemented for steady (`solve_semquad_adjoint_steady`), full-storage BDF2 transient (`solve_semquad_adjoint_transient`), and memory-bounded Griewank & Walther (2000) Revolve binomial checkpointing (`revolve_beta`, `revolve_actions`, `solve_semquad_adjoint_revolve`, advancing up to $\beta(s, r) = \binom{s + r}{s}$ steps with $s$ checkpoints and repetition count $r$) via `semquad_adjoint_jtvp` and `semquad_sensitivity_gradient`. All adjoint and inversion entry points support both sparse direct (`linear = :direct`) and zero-sparse-`K` matrix-free geometric multigrid (`linear = :mg` / `:auto`, using exact matrix-free `Ktan'` and row-2 `Kp'` transpose operators), across `:galerkin`/`:skew`/`:conservative` advection, `H_half_life`, time-dependent `(x, y, t)` closures, smooth viscosity floor (`eta_soft > 0`), `latent_scheme = :implicit`, entropy viscosity (`ev > 0`), 4-block strain weakening (`weak_active(pr)`), Maxwell `:split` and VEP `:return_mapping` (with exact `:eta_field` and `:H` sensitivities and `SemDGP`), frozen-field composition/grain size, and `make_buoy_for_pr`.

For initial-condition recovery (`invert_semquad_initial_condition`), the regularized objective combines $L^2$ terminal misfit with Tikhonov $L^2$ and Sobolev $H^1$ penalties and is minimized by two-loop L-BFGS (`lbfgs_minimize`) with Riesz preconditioner $(M\_{\mathrm{red}} + \alpha\_1 K\_{H^1})^{-1}$:

$$
\mathcal J(\theta_0) = \frac{1}{2}\bigl(\theta(T) - \theta_{\mathrm{obs}}\bigr)^{\mathsf T} M \bigl(\theta(T) - \theta_{\mathrm{obs}}\bigr) + \frac{\alpha_0}{2}\,\theta_0^{\mathsf T} M \theta_0 + \frac{\alpha_1}{2}\,\theta_0^{\mathsf T} K_{H^1}\theta_0
$$

Parameter inversion (`invert_semquad_parameters`) minimizes $\frac{1}{2}(\theta(T) - \theta\_{\mathrm{obs}})^{\mathsf T} M (\theta(T) - \theta\_{\mathrm{obs}})$ over any subset of scalar controls (`:Ra`, `:H`, `:Twall_bot`).

---

## See also

- [Configuration, schemas, and outputs reference](reference-config.md) — every `Params` field, driver keyword, TOML/HDF5 schema, and validation refusal.
- [Numerical design and solver trade-offs](explanation-architecture-solvers.md) — why these discretizations and preconditioners are built this way.
- [Validation evidence and scope](validation.md) — measured benchmark accuracy and explicit limits.

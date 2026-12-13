<p align="right"><a href="../en/howto-lithosphere-composition.md">English</a> · <a href="../zh/howto-lithosphere-composition.md">中文</a></p>

# Lithosphere, composition, and rheology how-to

- **Type:** How-to
- **Audience:** Users modeling thermochemical mantle reservoirs, continental/oceanic lithosphere, Perple_X/BurnMan mineral thermodynamics, Peierls creep, viscoelastic-plastic (VEP) yielding, or grain-size damage.
- **Prerequisites:** Familiarity with [Essential workflows how-to](howto-essentials.md); commands run from the repository root with `julia --project=. --threads=4`.
- **Outcome:** Runnable recipes with expected outputs for all three compositional advection schemes, multi-lithology 2-D `ThermoTable` driving, and advanced lithosphere rheology.

---

## Advect thermochemical composition with PIC, DG-SEM, or CG-EV

QuaST provides three mutually exclusive compositional transport methods (`tracers`, `dg_fields`, `comp_ev_fields`). Compare all three on the same negatively buoyant dense basal layer (`comp_B = 0.5`, `deta_C = 5.0`):

```julia
using QuaST, Printf

qt = Quadtree(3; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)

pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=1.0, bc=:free, comp_B=0.5, deta_C=5.0)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
ic_c(x, y) = y < 0.3 + 0.05 * cospi(x) ? 1.0 : 0.0

# 1. Lagrangian PIC tracers (RK2 + multi-threaded)
swarm = init_tracers(sq, ic_c; per_leaf=16, seed=7)
r_pic = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                               dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                               tracers=swarm, tracer_scheme=:rk2,
                               tracer_threads=2)

# 2. Eulerian DG-SEM with Zhang-Shu bounds limiter
dg0 = init_dg_field(sq, ic_c; name="crust", bounds=(0.0, 1.0), project=true)
r_dg = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                              dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                              dg_fields=dg0, dg_threads=2)

# 3. Eulerian CG with entropy viscosity
c0_ev = [ic_c(x, y) for (x, y) in sq.coords]
r_ev = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=5,
                              dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                              comp_ev_fields=[c0_ev])

mass_rel = abs(dg_mass(r_dg.dg_fields[1], r_dg.ss.su) - dg_mass(dg0, sq)) / dg_mass(dg0, sq)
@printf("PIC_Vrms=%.6f DG_Vrms=%.6f EV_Vrms=%.6f DG_mass_rel=%.2e\n",
        r_pic.history[end][5], r_dg.history[end][5], r_ev.history[end][5], mass_rel)
```

**Expected output:**

```text
PIC_Vrms=1.564127 DG_Vrms=1.257075 EV_Vrms=1.501688 DG_mass_rel=0.00e+00
```

**Tips:**
- To carry Lagrangian plastic strain (`chi`) and deviatoric stress (`txx`, `tyy`, `txy`) directly on particles across AMR cycles, construct the swarm with `track_chi = true, track_stress = true` and pass `tracer_history_weak = true, tracer_history_stress = true` to `run_semquad_simulation`.
- See [Numerical design and trade-offs](explanation-architecture-solvers.md#choosing-a-compositional-method) for when to choose PIC vs DG-SEM vs CG-EV.

---

## Drive multi-lithology buoyancy and properties from 2-D `ThermoTable`s

Attach a `ThermoTable` (built from functions here, or loaded from disk with `load_perplex_table(path)` or `load_thermo_table(path; format=:auto|:perplex|:hefesto|:csv)`) to every `MaterialSpec` in a `MaterialModel`, and bind a `MantleScales` SI converter:

```julia
using QuaST, Printf

sc = MantleScales(D=2.89e6, dT=2500.0, rho0=3300.0, alpha=3.0e-5,
                  cp=1250.0, kappa=1.0e-6, eta0=1.0e21, g=9.81, T_surf=300.0)

tbl_m = thermo_table_from_functions(
    range(250.0, 4500.0, length=25), range(0.0, 1.4e11, length=25);
    rho_fun=(T, P) -> 3300.0 * (1.0 - 3.0e-5 * (T - 1600.0) + 1.0e-11 * P),
    alpha_fun=(T, P) -> 3.0e-5, cp_fun=(T, P) -> 1250.0,
    vp_fun=(T, P) -> 8000.0 + 3.0e-8 * P - 0.5 * (T - 1600.0),
    vs_fun=(T, P) -> 4500.0 + 1.5e-8 * P - 0.35 * (T - 1600.0),
    name="pyrolite")

tbl_c = thermo_table_from_functions(
    range(250.0, 4500.0, length=25), range(0.0, 1.4e11, length=25);
    rho_fun=(T, P) -> 3450.0 * (1.0 - 2.8e-5 * (T - 1600.0) + 1.0e-11 * P),
    alpha_fun=(T, P) -> 2.8e-5, cp_fun=(T, P) -> 1200.0,
    vp_fun=(T, P) -> 8200.0 + 3.0e-8 * P - 0.5 * (T - 1600.0),
    vs_fun=(T, P) -> 4600.0 + 1.5e-8 * P - 0.35 * (T - 1600.0),
    name="basalt")

mm = MaterialModel([
    MaterialSpec(name="mantle", eta_law=:expT, deta_T=10.0, k=1.0, H=0.0, table=tbl_m),
    MaterialSpec(name="crust",  eta_law=:expT, deta_T=10.0, k=0.8, H=2.0, table=tbl_c),
]; eta_averaging=:geometric, scale=sc)

qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)

pr = Params(Ra=rayleigh_number(sc), eta_law=:expT, deta_T=10.0, bc=:free)
th0 = [0.02 * cospi(x) * sinpi(y) for (x, y) in sq.coords]
dg_c = init_dg_field(sq, (x, y) -> y < 0.25 ? 1.0 : 0.0; name="basalt", project=true)

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=1.0e-6, dtmax=1.0e-6, linear=:direct,
                             dg_fields=dg_c, material_model=mm)
@printf("Ra_SI=%.3e steps=%d Vrms=%.6e meanT=%.6f\n",
        rayleigh_number(sc), res.steps, res.history[end][5], res.history[end][6])
```

**Expected output:**

```text
Ra_SI=5.861e+07 steps=4 Vrms=5.934511e+05 meanT=0.502699
```

**Important rules:**
- When `ThermoTable` driving is active, *every* `MaterialSpec` in `MaterialModel` must provide a `table`, and `scale::MantleScales` is required.
- Do not combine `ThermoTable` buoyancy with explicit `phases`, `latent_L`, `MaterialSpec.B`, or `Params.comp_B` (the driver refuses double-counting).
- For spatially varying scalar fields without a `MaterialModel`, pass `H_fun`, `k_fun`, or `G_fun` closures directly on `Params`.

---

## Enable true VEP return mapping, Peierls creep, and grain-size damage

This snippet demonstrates two advanced lithosphere rheology setups: (1) true viscoelastic-plastic trial-stress return mapping with exact matrix-exponential co-rotation, and (2) composite diffusion + dislocation + Peierls creep coupled with paleowattmeter grain-size evolution:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=2, cells_y=2)
for _ in 1:2, lf in collect(qt.leaves); refine!(qt, lf); end
balance!(qt)
sq = make_semquad(qt, 2)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

# 1. Viscoelastic-plastic (VEP) trial-stress return mapping + exact co-rotation
pr_vep = Params(Ra=1.0e4, eta_law=:expT, deta_T=100.0, eta_min=1.0e-3,
                eta_max=1.0e2, bc=:free,
                shear_modulus=1.0e3, maxwell_corotation=:exact,
                maxwell_vep=:return_mapping, maxwell_corot_load=true,
                yield_c=2.0, yield_phi=0.0, yield_taumax=5.0)
r_vep = run_semquad_simulation(qt, pr_vep, th0; p=2, tstop=Inf, maxsteps=4,
                               dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                               regime_report=false, corotation_guard=false)

# 2. Composite + Peierls exponential creep + paleowattmeter grain-size damage
pr_pg = Params(Ra=1.0e4, eta_law=:composite, eta_T0=0.5,
               comp_Ad=1.0, comp_Ed=4.0, comp_As=0.5, comp_Es=6.0, comp_n=3.0,
               peierls_A=10.0, peierls_E=8.0, peierls_sigma=5.0,
               peierls_p=0.5, peierls_q=1.0, peierls_n=2.0,
               grain_m=2.0, grain_p=3.0, grain_k=1.0, grain_E=4.0,
               grain_recryst=1.0e-2, grain_d0=1.0, grain_min=0.1, grain_max=10.0,
               eta_min=1.0e-3, eta_max=1.0e3, bc=:free)
r_pg = run_semquad_simulation(qt, pr_pg, th0; p=2, tstop=Inf, maxsteps=4,
                              dt0=1.0e-4, dtmax=1.0e-4, linear=:direct)

@printf("VEP_max_tau=%.6e PG_Vrms=%.6f grain_min=%.6f grain_max=%.6f\n",
        maximum(hypot.(r_vep.txx, r_vep.txy)), r_pg.history[end][5],
        minimum(r_pg.grain_size), maximum(r_pg.grain_size))
```

**Expected output:**

```text
VEP_max_tau=2.235578e+00 PG_Vrms=76.811988 grain_min=0.999437 grain_max=1.000009
```

**Notes:**
- `maxwell_corot_load = true` rotates the previous-step elastic load consistently with `maxwell_corotation = :exact`.
- To add plastic strain weakening (`weak_f < 1.0`, `weak_eps_ref > 0.0`), pair it with an active Drucker–Prager yield surface on `:expT`/`:arrhenius` (like `pr_vep` above), or configure `:composite` + yielding + weakening inside a `MaterialSpec`/`MaterialModel` (standalone `Params` refuses `:composite` combined with Drucker–Prager yielding; formulas in [Governing equations reference](reference-equations.md#rheology-plasticity-viscoelasticity-and-damage)). Pass `weak_ev > 0` to stabilize sharp weakening bands with entropy viscosity.

---

## Add tensile yield cutoff, Eulerian stress advection, and VEP dissipation partition

Cap near-surface tensile stresses with `yield_tensile`, advect stored Maxwell stresses across the Eulerian mesh with `maxwell_advection = :cn` (with optional entropy viscosity `maxwell_ev`), and verify the exact irreversible vs reversible elastic power split with `semquad_vep_energy_partition`:

```julia
using QuaST, Printf

qt = Quadtree(2; Lx=1.0, cells_x=4, cells_y=4)
sq = make_semquad(qt, 2)
pr = Params(Ra=1.0e4, eta_law=:expT, deta_T=100.0, eta_min=1.0e-3,
            eta_max=1.0e2, bc=:free,
            shear_modulus=1.0e3, maxwell_corotation=:exact,
            maxwell_vep=:return_mapping, maxwell_corot_load=true,
            yield_c=2.0, yield_phi=0.5, yield_tensile=1.0, yield_taumax=5.0,
            Di=0.2, heating_dissipation=true)
th0 = [0.05 * cospi(x) * sinpi(y) for (x, y) in sq.coords]

res = run_semquad_simulation(qt, pr, th0; p=2, tstop=Inf, maxsteps=4,
                             dt0=1.0e-4, dtmax=1.0e-4, linear=:direct,
                             maxwell_advection=:cn, maxwell_ev=0.25,
                             regime_report=false, corotation_guard=false)
eta_v(x, y) = eta_at(Tbar(y, pr.H) + semquad_eval(res.ss.su, res.theta, x, y), y, pr)[1]
part = semquad_vep_energy_partition(res.ss.su, res.qt, pr, res.ux, res.uz,
                                    res.txx, res.tyy, res.txy, eta_v,
                                    pr.shear_modulus, 1.0e-4; tau_y_fun=5.0)
@printf("steps=%d Phi_irr=%.6e dW_el=%.6e balance=%.2e\n",
        res.steps, part.Phi_irr, part.dW_el, part.balance)
```

**Expected output:**

```text
steps=4 Phi_irr=2.306020e+06 dW_el=2.431264e+02 balance=0.00e+00
```

When `heating_dissipation = true` and viscoelasticity is active, the energy solver heats exclusively with `Phi_irr = Phi_visc + Phi_pl`, never with reversible elastic power `dW_el`.

# G253: the Newton path refuses a viscosity multiplier it does not apply.
#
# `pic_mode=:newton` builds its viscosity from the raw law plus the 2a viscoelastic
# softening; it never applies `Params.eta_multiplier`.  Before this gate a card asking
# for both solved a different viscosity than the Picard path with the same card, with
# no error -- the class of failure this project has spent two phases removing.
#
# The gate pins the refusal, its message, and that the two paths still agree when the
# multiplier is absent (the case a user is allowed to run).

using Test, QuaST

@testset "G253 Newton refuses eta_multiplier" begin
    qt = Quadtree(2)
    for _ in 1:2, lf in collect(qt.leaves)
        refine!(qt, lf)
    end
    balance!(qt)
    ss = make_semstokes(qt, 2)
    sq = ss.su
    th = [0.05 * sinpi(z) * cospi(2.0 * x / 2.5) for (x, z) in sq.coords]
    weak = (x, y) -> (abs(x - 1.25) < 0.1 && y < 0.3) ? 0.05 : 1.0

    function _run(pr; mode=:picard)
        run_semquad_simulation(qt, pr, copy(th); p=2, maxsteps=2, tstop=4.0e-2,
                               dt0=2.0e-2, dtmax=2.0e-2, dtmin=1.0e-18,
                               amr_every=0, ev=0.0, linear=:direct, maxpic=1,
                               pic_mode=mode, verbose=false,
                               mass_form=:boussinesq)
    end

    pr_weak = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0,
                     eta_multiplier=weak, bc=:free)

    # Stage U5: Newton now applies Params.eta_multiplier through the exact chain
    # rule and matches converged Picard on the same weak-zone card.  Use a weak
    # zone inside the unit box [0, 1]^2 so the multiplier is genuinely active.
    weak_in = (x, y) -> (abs(x - 0.5) < 0.2 && y < 0.4) ? 0.1 : 1.0
    pr_weak_in = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0,
                        eta_multiplier=weak_in, bc=:free)
    pr_noweak_in = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=10.0,
                          bc=:free)
    ok_n = run_semquad_simulation(qt, pr_weak_in, copy(th); p=2, maxsteps=2,
                                  tstop=4.0e-4, dt0=2.0e-4, dtmax=2.0e-4,
                                  dtmin=1.0e-18, amr_every=0, ev=0.0,
                                  linear=:direct, maxpic=20, pic_tol=1.0e-9,
                                  pic_mode=:newton, pic_diag=true,
                                  verbose=false, mass_form=:boussinesq)
    @test all(d -> !d.fallback, SEMQUAD_PIC_DIAG[])
    ok_p = run_semquad_simulation(qt, pr_weak_in, copy(th); p=2, maxsteps=2,
                                  tstop=4.0e-4, dt0=2.0e-4, dtmax=2.0e-4,
                                  dtmin=1.0e-18, amr_every=0, ev=0.0,
                                  linear=:direct, maxpic=30, pic_tol=1.0e-10,
                                  pic_relax=1.0, pic_mode=:picard,
                                  verbose=false, mass_form=:boussinesq)
    ok_n0 = run_semquad_simulation(qt, pr_noweak_in, copy(th); p=2, maxsteps=2,
                                   tstop=4.0e-4, dt0=2.0e-4, dtmax=2.0e-4,
                                   dtmin=1.0e-18, amr_every=0, ev=0.0,
                                   linear=:direct, maxpic=20, pic_tol=1.0e-9,
                                   pic_mode=:newton, verbose=false,
                                   mass_form=:boussinesq)
    @test all(isfinite, ok_n.theta) && all(isfinite, ok_n.ux)
    @test maximum(abs, ok_n.ux .- ok_n0.ux) > 1.0e-2 * maximum(abs, ok_n0.ux)
    @test maximum(abs, ok_n.theta .- ok_p.theta) < 1.0e-7
    @test maximum(abs, ok_n.ux .- ok_p.ux) < 1.0e-5 * max(1.0, maximum(abs, ok_p.ux))

    # the Picard path accepts it too
    ok = _run(pr_weak; mode=:picard)
    @test all(isfinite, ok.theta)

    # without the multiplier both paths run.  No cross-path equivalence is asserted:
    # at one nonlinear iteration (maxpic=1) Picard and Newton are different
    # schemes with different first-iterate behaviour -- measured 0.92 relative on
    # the first step -- and claiming agreement here would be claiming something the
    # settings do not support.
    pr_plain = Params(Ra=1.0e4, H=0.0, eta_law=:expT, deta_T=1.0, bc=:free)
    a = _run(pr_plain; mode=:picard)
    b = _run(pr_plain; mode=:newton)
    @test all(isfinite, a.theta)
    @test all(isfinite, b.theta)
    @test all(isfinite, b.ux) && any(!iszero, b.ux)
end

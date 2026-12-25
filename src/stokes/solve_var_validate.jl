# Time-binding helpers and input validation for `solve_semquad_stokes_var`.
# Strictly positional typed arguments avoid keyword-splatting allocations on
# the `CartesianBox` hot path.

@inline _bind_time_fn(::Nothing, ::Float64) = nothing
@inline function _bind_time_fn(f::Function, t::Float64)
    return applicable(f, 0.0, 0.0, t) ? ((x, y) -> f(x, y, t)) : f
end
@inline function _bind_time_tuple(wt::NTuple{4,Union{Nothing,Function}},
                                  t::Float64)
    return ntuple(i -> _bind_time_fn(wt[i], t), 4)
end

@inline _mg_sw_ok(v::Integer) = v >= 0
@inline _mg_sw_ok(v::AbstractVector{<:Integer}) = all(x -> x >= 0, v)

function _validate_stokes_var_args(
        ss::SemStokes, bc::Symbol, wall_bc::NTuple{4,Symbol},
        wall_u::NTuple{4,Union{Nothing,Function}},
        wall_un::NTuple{4,Union{Nothing,Function}},
        wall_t::NTuple{4,Union{Nothing,Function}},
        wall_tn::NTuple{4,Union{Nothing,Function}},
        stokes_scaling::Symbol,
        geo_u::Union{Nothing,Vector{Float64}},
        geo_coef::Union{Nothing,Function},
        dp_u::Union{Nothing,Vector{Float64}},
        dp_pfield::Union{Nothing,Vector{Float64}},
        dp_coef::Union{Nothing,Function},
        elastic_stress::Union{Nothing,NTuple{3,Vector{Float64}}},
        linear::Symbol, assemble_only::Union{Bool,Symbol},
        mg_cycles::Int, mg_tol::Float64,
        mg_pressure_scale::Float64, mg_pressure_weight::Symbol,
        mg_pressure_mode::Symbol, mg_pressure_precond::Symbol,
        mg_pressure_eta_tol::Float64,
        mg_pressure_bfbt_d::Symbol, mg_pressure_bfbt_s2::Symbol,
        mg_pressure_bfbt_s1::Symbol, mg_pressure_bfbt_s1_solve::Symbol,
        mg_pressure_bfbt_s1_tol::Float64, mg_pressure_bfbt_s1_maxit::Int,
        mg_smoother::Symbol, mg_coarse::Symbol,
        mg_coarsen_layers::Int, mg_coarsen_factor::Union{Nothing,Float64},
        mg_coarse_direct_max::Int, mg_smoothing::Symbol,
        mg_pre::Union{Integer,AbstractVector{<:Integer}},
        mg_post::Union{Integer,AbstractVector{<:Integer}},
        mg_omega::Union{Nothing,Float64},
        mg_operator::Symbol, mg_vel_solver::Symbol,
        mg_vel_tol::Float64, mg_vel_maxit::Int,
        mg_restart::Int, mg_maxit::Int, mg_threads::Int, mg_diag::Symbol,
        mass_form::Symbol, schur_precond::Symbol,
        assemble_threads::Int;
        allow_all_open::Bool=false)::Tuple{NTuple{4,Symbol},Float64}
    bc in (:free, :rigid) || throw(ArgumentError("bc must be :free or :rigid"))
    all(w -> w in (:same, :free, :rigid, :open), wall_bc) ||
        throw(ArgumentError("wall_bc entries must be :same, :free, :rigid or " *
                            ":open"))
    bs = boundaries(ss.su.geom)
    resolved_wall_bc = _resolve_wall_bc(ss.su.geom, bc, wall_bc)
    for i in 1:4
        if bs[i].kind === :periodic
            (wall_u[i] === nothing && wall_un[i] === nothing &&
             wall_t[i] === nothing && wall_tn[i] === nothing) ||
                throw(ArgumentError("wall boundary closure at slot $i " *
                                    "(logical side :$(bs[i].side)) is not " *
                                    "allowed on a periodic seam of " *
                                    "$(geometry_name(ss.su.geom)): periodic " *
                                    "sides are interior identifications, not " *
                                    "boundary walls.  Leave wall_u[$i], " *
                                    "wall_un[$i], wall_t[$i], and wall_tn[$i] " *
                                    "as `nothing`."))
            continue
        end
        if bs[i].kind === :symmetry
            (wall_bc[i] === :same || wall_bc[i] === :free) ||
                throw(ArgumentError("wall_bc[$i] = :$(wall_bc[i]) is not " *
                                    "allowed on symmetry axis :$(bs[i].side) of " *
                                    "$(geometry_name(ss.su.geom)): a symmetry " *
                                    "axis always enforces u_n = 0, tau_nt = 0.  " *
                                    "Leave wall_bc[$i] as :same or :free."))
            (wall_u[i] === nothing && wall_un[i] === nothing &&
             wall_t[i] === nothing && wall_tn[i] === nothing) ||
                throw(ArgumentError("wall boundary closure at slot $i " *
                                    "(symmetry axis :$(bs[i].side)) is not " *
                                    "allowed on $(geometry_name(ss.su.geom)): " *
                                    "leave wall_u[$i], wall_un[$i], wall_t[$i], " *
                                    "and wall_tn[$i] as `nothing`."))
            continue
        end
        wbc = resolved_wall_bc[i]
        wall_u[i] === nothing || wbc === :rigid ||
            throw(ArgumentError("wall_u[$i] sets the tangential velocity of a " *
                                "wall that resolves to :$wbc; " *
                                (wbc === :open ?
                                 "an :open wall has no Dirichlet component (the " *
                                 "natural traction condition applies to both " *
                                 "components)" :
                                 "only a :rigid wall has a Dirichlet " *
                                 "tangential component") *
                                ", so the value would be silently ignored.  Set " *
                                "wall_bc[$i] = :rigid (or `bc = :rigid`), or " *
                                "drop wall_u[$i]."))
        wall_un[i] === nothing || wbc !== :open ||
            throw(ArgumentError("wall_un[$i] sets the normal velocity of a " *
                                "wall that resolves to :open, which has no " *
                                "Dirichlet component: its normal velocity is an " *
                                "unknown and the natural (zero unless wall_tn) " *
                                "traction applies, so the value would be " *
                                "silently ignored.  Set wall_bc[$i] = :free (or " *
                                ":rigid) to prescribe a normal velocity, or use " *
                                "wall_tn[$i] for a normal traction on the open " *
                                "wall, or drop wall_un[$i]."))
    end
    _semquad_validate_wall_traction(wall_t, resolved_wall_bc)
    _semquad_validate_wall_tnormal(wall_tn, resolved_wall_bc)
    if !allow_all_open &&
       all(i -> bs[i].kind !== :wall || resolved_wall_bc[i] === :open, 1:4)
        _wall_label = count(i -> bs[i].kind === :wall, 1:4) == 4 ?
            "all four walls" : "all physical walls"
        throw(ArgumentError("$_wall_label are :open.  That is the pure " *
                            "traction problem: with the natural condition " *
                            "sigma.n = 0 on the whole boundary the velocity is " *
                            "determined only up to a rigid motion (and the data " *
                            "must satisfy zero net force and torque " *
                            "compatibility), the discrete saddle is singular and " *
                            "the pressure is not fixed by the boundary.  Leave " *
                            "at least one physical wall with a Dirichlet normal " *
                            "component (wall_bc = :free or :rigid)."))
    end
    stokes_scaling in SEMSTOKES_SCALINGS ||
        throw(ArgumentError("stokes_scaling must be :none or :equilibrated"))
    (geo_u === nothing) == (geo_coef === nothing) ||
        throw(ArgumentError("geo_u and geo_coef must be given together"))
    if elastic_stress !== nothing
        for i in 1:3
            length(elastic_stress[i]) == ss.su.N ||
                throw(ArgumentError("elastic_stress component $i has " *
                                    "$(length(elastic_stress[i])) entries, " *
                                    "the velocity space has $(ss.su.N)"))
        end
    end
    if geo_u !== nothing
        length(geo_u) == 2 * ss.su.N ||
            throw(ArgumentError("geo_u has $(length(geo_u)) entries, expected $(2 * ss.su.N)"))
    end
    if dp_u !== nothing || dp_pfield !== nothing || dp_coef !== nothing
        (dp_u !== nothing && dp_pfield !== nothing && dp_coef !== nothing) ||
            throw(ArgumentError("dp_u, dp_pfield and dp_coef must be given " *
                                "together"))
        length(dp_u) == 2 * ss.su.N ||
            throw(ArgumentError("dp_u has $(length(dp_u)) entries, expected $(2 * ss.su.N)"))
        length(dp_pfield) == ss.sp.N ||
            throw(ArgumentError("dp_pfield has $(length(dp_pfield)) entries, " *
                                "expected $(ss.sp.N)"))
    end
    linear in (:direct, :schur_cg, :mg, :lagged, :auto) ||
        throw(ArgumentError("linear must be :direct, :schur_cg, :mg, :lagged " *
                            "or :auto"))
    if _has_open_wall(ss.su.geom, resolved_wall_bc) &&
       (linear === :schur_cg || linear === :lagged)
        throw(ArgumentError("linear=:$linear is not supported with an :open " *
                            "wall: the derived pressure gauge removes the nodal " *
                            "pin, so the reduced saddle is a different " *
                            "(unpinned) problem and the :schur_cg/:lagged paths " *
                            "assume the closed-boundary gauge.  Use " *
                            "linear=:direct (with its shift ladder), linear=:mg " *
                            "or linear=:auto -- all three are verified for open " *
                            "walls (G263)."))
    end
    (assemble_only === false || assemble_only === true || assemble_only === :mg) ||
        throw(ArgumentError("assemble_only must be false (solve), true (assemble " *
                            "everything) or :mg (the reduced matrix-free MG " *
                            "geometry: no velocity stiffness K, no Kred)"))
    mg_cycles >= 1 || throw(ArgumentError("mg_cycles must be >= 1"))
    mg_tol > 0.0 || throw(ArgumentError("mg_tol must be > 0"))
    mg_pressure_scale >= 0.0 ||
        throw(ArgumentError("mg_pressure_scale must be >= 0 (0 = auto)"))
    mg_pressure_weight in (:inv_eta, :eta, :none) ||
        throw(ArgumentError("mg_pressure_weight must be :inv_eta, :eta or :none"))
    mg_pressure_mode in (:auto, :mass, :stiffness, :lsc, :bfbt) ||
        throw(ArgumentError("mg_pressure_mode must be :auto, :mass, :stiffness, :lsc or :bfbt"))
    mg_pressure_precond in (:auto, :bfbt, :mass, :scaled_mass, :pcd, :lsc) ||
        throw(ArgumentError("mg_pressure_precond must be :auto, :bfbt, :mass, " *
                            ":scaled_mass, :pcd or :lsc"))
    if ss.sp isa SemDGP && (mg_pressure_mode === :stiffness || mg_pressure_precond === :pcd)
        throw(ArgumentError("SemDGP discontinuous pressure (P_{-(p-1)}) does not support " *
                            "mg_pressure_mode=:stiffness or mg_pressure_precond=:pcd " *
                            "(no conforming H^1 pressure stiffness matrix); use " *
                            ":auto, :mass, :scaled_mass, :bfbt, or :lsc."))
    end
    mg_pressure_eta_tol > 0.0 ||
        throw(ArgumentError("mg_pressure_eta_tol must be > 0 (Inf = never " *
                            "rebuild on eta drift; a tree change still rebuilds)"))
    mg_pressure_bfbt_d in (:auto, :leaf, :exact, :matrix) ||
        throw(ArgumentError("mg_pressure_bfbt_d must be :auto, :leaf, :exact " *
                            "or :matrix"))
    mg_pressure_bfbt_s2 in (:free, :matrix) ||
        throw(ArgumentError("mg_pressure_bfbt_s2 must be :free or :matrix"))
    mg_pressure_bfbt_s1 in (:chol, :mass) ||
        throw(ArgumentError("mg_pressure_bfbt_s1 must be :chol or :mass"))
    mg_pressure_bfbt_s1_solve in (:chol, :level, :cg_diag, :cg_ichol) ||
        throw(ArgumentError("mg_pressure_bfbt_s1_solve must be :chol, :level, " *
                            ":cg_diag or :cg_ichol"))
    mg_pressure_bfbt_s1_tol > 0.0 ||
        throw(ArgumentError("mg_pressure_bfbt_s1_tol must be > 0"))
    mg_pressure_bfbt_s1_maxit >= 1 ||
        throw(ArgumentError("mg_pressure_bfbt_s1_maxit must be >= 1"))
    mg_smoother in (:auto, :jacobi, :sgs, :vanka) ||
        throw(ArgumentError("mg_smoother must be :auto, :jacobi, :sgs or :vanka"))
    mg_coarse in (:auto, :rediscretize, :galerkin) ||
        throw(ArgumentError("mg_coarse must be :auto, :rediscretize or :galerkin"))
    mg_coarsen_layers >= 1 ||
        throw(ArgumentError("mg_coarsen_layers must be >= 1"))
    (mg_coarsen_factor === nothing ||
     (mg_coarsen_factor >= 1.0 && isfinite(mg_coarsen_factor))) ||
        throw(ArgumentError("mg_coarsen_factor must be >= 1 (or `nothing` = " *
                            "the matrix-free production default 1.5)"))
    mg_coarse_direct_max >= 0 ||
        throw(ArgumentError("mg_coarse_direct_max must be >= 0"))
    mg_smoothing in (:auto, :uniform, :taper) ||
        throw(ArgumentError("mg_smoothing must be :auto, :uniform or :taper"))
    _mg_sw_ok(mg_pre) || throw(ArgumentError("mg_pre must be >= 0"))
    _mg_sw_ok(mg_post) || throw(ArgumentError("mg_post must be >= 0"))
    (mg_omega === nothing || 0.0 < mg_omega < 1.0) ||
        throw(ArgumentError("mg_omega must be in (0,1) or `nothing`"))
    mg_operator in (:sparse, :matrixfree) ||
        throw(ArgumentError("mg_operator must be :sparse or :matrixfree"))
    coarsen_factor = mg_coarsen_factor === nothing ?
                     (mg_operator === :matrixfree ? 1.5 : 1.0) :
                     mg_coarsen_factor
    mg_vel_solver in (:cg, :vcycle, :gmres) ||
        throw(ArgumentError("mg_vel_solver must be :cg, :vcycle, or :gmres"))
    mg_vel_tol > 0.0 || throw(ArgumentError("mg_vel_tol must be > 0"))
    mg_vel_maxit >= 1 || throw(ArgumentError("mg_vel_maxit must be >= 1"))
    mg_restart >= 5 || throw(ArgumentError("mg_restart must be >= 5"))
    mg_maxit >= 1 || throw(ArgumentError("mg_maxit must be >= 1"))
    mg_threads >= 1 || throw(ArgumentError("mg_threads must be >= 1"))
    mg_diag in (:constrained, :lumped) ||
        throw(ArgumentError("mg_diag must be :constrained or :lumped"))
    mass_form in (:anelastic, :boussinesq) ||
        throw(ArgumentError("mass_form must be :anelastic or :boussinesq"))
    schur_precond in (:none, :mass) ||
        throw(ArgumentError("schur_precond must be :none or :mass"))
    assemble_threads >= 1 ||
        throw(ArgumentError("assemble_threads must be >= 1"))
    return resolved_wall_bc, coarsen_factor
end

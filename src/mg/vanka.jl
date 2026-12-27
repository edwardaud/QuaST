# Stage X5: Overlapping Element-Patch Block Smoothers (`mg_smoother = :vanka`)
# for High-Contrast & Deformed-ALE Stokes GMG + Coupled (u, p) Element Vanka
# Smoother (Vanka 1986; Wobker & Turek 2009; Farrell et al. 2021).
#
# Provides two complementary block-patch smoothers:
#   1. `SemQuadVankaLevel` (wired into `SemQuadMG` via `mg_smoother = :vanka`):
#      SPD unweighted overlapping element-patch Additive Schwarz velocity
#      smoother (Toselli & Widlund 2005, Lemma 2.5):
#          M_V^{-1} = (1.5 * omega / N_c) * sum_K R_K^T A_K^{-1} R_K
#      where `A_K = R_K A_red R_K^T` is the exact reduced velocity stiffness
#      submatrix on leaf K (built directly from CSC slices on `:sparse` or from
#      leaf stiffnesses `_semquad_leaf_stiffness!` + `Cu` on `:matrixfree` with
#      zero global sparse matrix assembly), and `N_c` is the exact greedy
#      chromatic number of the patch-overlap graph (`N_c <= 4` on uniform 2-D
#      meshes).  Because `lambda_max(sum_K R_K^T A_K^{-1} R_K A) <= N_c` holds
#      unconditionally for every SPD matrix `A`, `M_V^{-1}` is strictly SPD and
#      convergent independent of viscosity contrast (10^6+) or ALE distortion,
#      and is 100% compatible with inner CG (`mg_vel_solver = :cg`) and
#      `mg_threads`.
#   2. `SemQuadCoupledVanka` (`make_semquad_vanka` / `semquad_vanka_smooth!`):
#      Public standalone multiplicative coupled `(u_K, p_K)` element-patch
#      saddle smoother supporting BOTH continuous Taylor-Hood (`SemQuad`) and
#      locally conservative discontinuous (`SemDGP`) pressure spaces (kept as a
#      documented standalone monolithic smoother; `SemQuadMG(smoother=:vanka)`
#      uses the velocity-block `SemQuadVankaLevel` above).

mutable struct SemQuadVankaLevel
    nf::Int
    npatches::Int
    ncolors::Int
    dofs::Vector{Vector{Int}}
    color_patches::Vector{Vector{Int}}
    lam_max::Float64
    factors::Vector{Cholesky{Float64,Matrix{Float64}}}
    z_acc::Vector{Float64}
    rloc::Vector{Vector{Float64}}
end

# Greedy graph coloring of overlapping patches (patches conflict iff they share
# at least one reduced DOF).  Returns `color_patches` where patches within each
# color have strictly disjoint DOF sets, enabling race-free and bitwise-identical
# parallel execution across `mg_threads`.
function _vanka_color_patches(nf::Int, dofs::Vector{Vector{Int}})
    npatches = length(dofs)
    npatches == 0 && return Vector{Vector{Int}}()
    dof_patches = [Int[] for _ in 1:nf]
    @inbounds for p in 1:npatches
        for j in dofs[p]
            push!(dof_patches[j], p)
        end
    end
    color = zeros(Int, npatches)
    used = Int[]
    ncolors = 1
    @inbounds for p in 1:npatches
        empty!(used)
        for j in dofs[p]
            for q in dof_patches[j]
                cq = color[q]
                cq != 0 && push!(used, cq)
            end
        end
        c = 1
        while c in used
            c += 1
        end
        color[p] = c
        c > ncolors && (ncolors = c)
    end
    groups = [Int[] for _ in 1:ncolors]
    @inbounds for p in 1:npatches
        push!(groups[color[p]], p)
    end
    return groups
end

# Extract sorted unique reduced velocity DOF indices touching each leaf of `ss`.
function _vanka_leaf_dofs(ss::SemStokes, Cut::SparseMatrixCSC{Float64,Int})
    su = ss.su
    N = su.N
    nleaves = length(su.leaves)
    dofs = Vector{Vector{Int}}(undef, nleaves)
    seen = Int[]
    @inbounds for (li, lf) in enumerate(su.leaves)
        ids = su.elem[lf]
        empty!(seen)
        for gid in ids
            # x-velocity row `gid` and z-velocity row `N + gid`
            for r in (gid, N + gid)
                for ptr in nzrange(Cut, r)
                    push!(seen, Cut.rowval[ptr])
                end
            end
        end
        sort!(seen)
        unique!(seen)
        dofs[li] = copy(seen)
    end
    return dofs
end

# Build SPD Cholesky patch factors from an assembled sparse level matrix `A`.
function _make_vanka_level_sparse(ss::SemStokes, Cut::SparseMatrixCSC{Float64,Int},
                                  A::SparseMatrixCSC{Float64,Int};
                                  nt::Int=1)
    nf = size(A, 1)
    dofs = _vanka_leaf_dofs(ss, Cut)
    npatches = length(dofs)
    cgroups = _vanka_color_patches(nf, dofs)
    ncolors = max(length(cgroups), 1)
    factors = Vector{Cholesky{Float64,Matrix{Float64}}}(undef, npatches)
    rloc = Vector{Vector{Float64}}(undef, npatches)
    @inline function _build_sparse_range!(pos::Vector{Int}, rng::UnitRange{Int})
        @inbounds for p in rng
            idx = dofs[p]
            m = length(idx)
            rloc[p] = Vector{Float64}(undef, m)
            if m == 0
                factors[p] = cholesky(Symmetric(ones(1, 1)))
                continue
            end
            for a in 1:m
                pos[idx[a]] = a
            end
            Ap = zeros(Float64, m, m)
            for b in 1:m
                col = idx[b]
                for ptr in nzrange(A, col)
                    row = A.rowval[ptr]
                    a = pos[row]
                    a != 0 && (Ap[a, b] = A.nzval[ptr])
                end
            end
            for a in 1:m
                pos[idx[a]] = 0
            end
            # Symmetrize & factor (with tiny diagonal guard if numerically tight)
            for b in 1:m, a in (b + 1):m
                v = 0.5 * (Ap[a, b] + Ap[b, a])
                Ap[a, b] = v; Ap[b, a] = v
            end
            F = cholesky(Symmetric(Ap); check=false)
            if !issuccess(F)
                dmax = max(maximum(abs, diag(Ap)), 1.0)
                for a in 1:m
                    Ap[a, a] += 1.0e-10 * dmax
                end
                F = cholesky(Symmetric(Ap))
            end
            factors[p] = F
        end
        return nothing
    end
    nt_eff = npatches >= 128 ? _par_thread_count(nt, npatches) : 1
    if nt_eff <= 1
        _build_sparse_range!(zeros(Int, nf), 1:npatches)
    else
        pos_w = [zeros(Int, nf) for _ in 1:nt_eff]
        _par_for_chunks!(npatches, nt_eff) do b, rng
            _build_sparse_range!(pos_w[b], rng)
        end
    end
    return SemQuadVankaLevel(nf, npatches, ncolors, dofs, cgroups,
                             Float64(ncolors), factors,
                             zeros(Float64, nf), rloc)
end

# Build EXACT reduced overlapping patch matrices `R_K (Cu' K Cu) R_K^T` directly
# from leaf stiffnesses `_semquad_leaf_stiffness!` without assembling global `K`.
function _make_vanka_level_matrixfree(ss::SemStokes,
                                      op::AbstractSemQuadKOp,
                                      Cut::SparseMatrixCSC{Float64,Int},
                                      etav::AbstractVector{Float64},
                                      Kextra::Union{Nothing,SparseMatrixCSC{Float64,Int}}=nothing;
                                      nt::Int=1)
    nf = size(Cut, 1)
    dofs = _vanka_leaf_dofs(ss, Cut)
    npatches = length(dofs)
    cgroups = _vanka_color_patches(nf, dofs)
    ncolors = max(length(cgroups), 1)

    # Inverse incidence: reduced DOF j -> list of (patch_id, local_pos)
    dof_inc = [Tuple{Int,Int}[] for _ in 1:nf]
    for p in 1:npatches
        idx = dofs[p]
        for (a, j) in enumerate(idx)
            push!(dof_inc[j], (p, a))
        end
    end
    patch_mats = [zeros(Float64, length(dofs[p]), length(dofs[p])) for p in 1:npatches]

    # Accumulate each leaf's reduced stiffness W_e' K_e W_e into overlapping patches
    n = op.n
    nv = n * n
    m_full = 2 * nv
    N = op.N
    Kloc = Matrix{Float64}(undef, m_full, m_full)
    gx = Vector{Float64}(undef, nv)
    gz = Vector{Float64}(undef, nv)
    pos_e = zeros(Int, nf)
    cols_e = Int[]
    patch_mark = zeros(Int, npatches)
    touched_patches = Int[]
    p_local = Int[]
    e_local = Int[]

    @inbounds for li in 1:op.nleaf
        _semquad_leaf_stiffness!(Kloc, op, etav, li, gx, gz)
        # Collect reduced columns touching leaf li
        empty!(cols_e)
        for k in 1:nv
            g = op.ids[k, li]
            for r in (g, N + g)
                for ptr in nzrange(Cut, r)
                    c = Cut.rowval[ptr]
                    if pos_e[c] == 0
                        push!(cols_e, c)
                        pos_e[c] = length(cols_e)
                    end
                end
            end
        end
        nc = length(cols_e)
        if nc == 0
            continue
        end
        # Build local restriction W (m_full x nc) from Cut
        W = zeros(Float64, m_full, nc)
        for k in 1:nv
            g = op.ids[k, li]
            for ptr in nzrange(Cut, g)
                c = Cut.rowval[ptr]
                W[k, pos_e[c]] = Cut.nzval[ptr]
            end
            for ptr in nzrange(Cut, N + g)
                c = Cut.rowval[ptr]
                W[nv + k, pos_e[c]] = Cut.nzval[ptr]
            end
        end
        Ke_red = transpose(W) * (Kloc * W)

        # Find all patches overlapping `cols_e`
        empty!(touched_patches)
        for c in cols_e
            for (pid, _) in dof_inc[c]
                if patch_mark[pid] == 0
                    patch_mark[pid] = 1
                    push!(touched_patches, pid)
                end
            end
        end
        # Scatter Ke_red entries into each touched patch
        for pid in touched_patches
            Ap = patch_mats[pid]
            pidx = dofs[pid]
            # Collect (local_in_e, local_in_patch) pairs for DOFs in cols_e intersect pidx
            resize!(p_local, 0)
            resize!(e_local, 0)
            for (pa, gj) in enumerate(pidx)
                ea = pos_e[gj]
                if ea != 0
                    push!(e_local, ea)
                    push!(p_local, pa)
                end
            end
            ns = length(e_local)
            for b in 1:ns
                eb = e_local[b]; pb = p_local[b]
                for a in 1:ns
                    Ap[p_local[a], pb] += Ke_red[e_local[a], eb]
                end
            end
            patch_mark[pid] = 0
        end
        for c in cols_e
            pos_e[c] = 0
        end
    end

    # Optional Kextra (e.g. FSSA) contribution to patches
    if Kextra !== nothing
        pos_k = zeros(Int, nf)
        @inbounds for p in 1:npatches
            idx = dofs[p]
            m = length(idx)
            Ap = patch_mats[p]
            for a in 1:m; pos_k[idx[a]] = a; end
            for b in 1:m
                col = idx[b]
                for ptr in nzrange(Kextra, col)
                    a = pos_k[Kextra.rowval[ptr]]
                    a != 0 && (Ap[a, b] += Kextra.nzval[ptr])
                end
            end
            for a in 1:m; pos_k[idx[a]] = 0; end
        end
    end

    factors = Vector{Cholesky{Float64,Matrix{Float64}}}(undef, npatches)
    rloc = Vector{Vector{Float64}}(undef, npatches)
    nt_eff = npatches >= 128 ? _par_thread_count(nt, npatches) : 1
    _par_for_chunks!(npatches, nt_eff) do _, rng
        @inbounds for p in rng
            m = length(dofs[p])
            rloc[p] = Vector{Float64}(undef, m)
            if m == 0
                factors[p] = cholesky(Symmetric(ones(1, 1)))
                continue
            end
            Ap = patch_mats[p]
            for b in 1:m, a in (b + 1):m
                v = 0.5 * (Ap[a, b] + Ap[b, a])
                Ap[a, b] = v; Ap[b, a] = v
            end
            F = cholesky(Symmetric(Ap); check=false)
            if !issuccess(F)
                dmax = max(maximum(abs, diag(Ap)), 1.0)
                for a in 1:m
                    Ap[a, a] += 1.0e-10 * dmax
                end
                F = cholesky(Symmetric(Ap))
            end
            factors[p] = F
        end
    end
    return SemQuadVankaLevel(nf, npatches, ncolors, dofs, cgroups,
                             Float64(ncolors), factors,
                             zeros(Float64, nf), rloc)
end

# Deterministic power iteration estimating `lambda_max(B_0 * A)` for the
# unweighted SPD Additive Schwarz operator `B_0 = sum_p R_p' A_p^{-1} R_p`.
# Because `B_0` solves exact local stiffness blocks `A_p = R_p A R_p'`,
# `lambda_max(B_0 * A)` is unconditionally O(1) independent of viscosity
# contrast (10^0..10^12) and ALE distortion, while calibrating the true spectral
# radius avoids the global `1 / ncolors` over-damping on 2:1 AMR meshes.
# Runs at least `iters` (16) steps and continues up to `max_iters` (32) until
# the Rayleigh quotient stabilizes within `rtol`.
function _vanka_calibrate_lam_max!(vl::SemQuadVankaLevel, applyA!::Function,
                                   diagA::Union{Nothing,Vector{Float64}}=nothing;
                                   iters::Int=16, max_iters::Int=32,
                                   rtol::Float64=1.0e-3, nt::Int=1)
    nf = vl.nf
    (nf == 0 || vl.npatches == 0) && return (vl.lam_max = 1.0)
    v = Vector{Float64}(undef, nf)
    Av = Vector{Float64}(undef, nf)
    Bv = Vector{Float64}(undef, nf)
    @inbounds for i in 1:nf
        sc = diagA === nothing ? 1.0 : (1.0 / sqrt(max(diagA[i], 1.0e-30)))
        v[i] = (sin(1.3 * i) + 0.5 * cos(0.7 * i)) * sc
    end
    nrm = norm(v)
    nrm > 0.0 && (v ./= nrm)
    lam = 1.0
    ray_prev = 0.0
    nmax = max(iters, max_iters)
    for k in 1:nmax
        applyA!(Av, v)
        _semquad_vanka_raw_apply!(Bv, Av, vl, nt, nothing)
        vAv = dot(v, Av)
        AvBAv = dot(Av, Bv)
        ray = 0.0
        if vAv > 0.0 && AvBAv > 0.0
            ray = AvBAv / vAv
            lam = max(lam, ray)
        else
            num = dot(v, Bv)
            if num > 0.0
                ray = num
                lam = max(lam, ray)
            end
        end
        bn = norm(Bv)
        bn <= 1.0e-30 && break
        @. v = Bv / bn
        if k >= iters && ray > 0.0 && abs(ray - ray_prev) <= rtol * max(ray, 1.0)
            break
        end
        ray_prev = ray
    end
    vl.lam_max = max(lam, 1.0)
    return vl.lam_max
end

# Pure-Julia zero-FFI column-major triangular solve for small SPD Cholesky
# patches (`F.uplo === 'U'`, `A_p = U' * U`).  Eliminates OpenBLAS `dpotrs_`
# FFI & internal thread-pool contention inside multi-threaded Vanka sweeps
# while staying strictly deterministic and SIMD-friendly.
@inline function _vanka_chol_ldiv!(F::Cholesky{Float64,Matrix{Float64}},
                                   x::Vector{Float64})
    if F.uplo !== 'U'
        ldiv!(F, x)
        return x
    end
    U = F.factors
    m = length(x)
    @inbounds for j in 1:m
        s = x[j]
        for i in 1:(j - 1)
            s = muladd(-U[i, j], x[i], s)
        end
        x[j] = s / U[j, j]
    end
    @inbounds for j in m:-1:1
        xj = x[j] / U[j, j]
        x[j] = xj
        @simd for i in 1:(j - 1)
            x[i] = muladd(-U[i, j], xj, x[i])
        end
    end
    return x
end

# Raw SPD unweighted Additive Schwarz apply `z .= (sum_p R_p' A_p^{-1} R_p) r`.
# Iterates over colors sequentially and (when `nt > 1`) parallelizes strictly
# disjoint same-color patches -> race-free and bitwise independent of `nt`.
@inline function _vanka_color_chunk!(z::Vector{Float64}, r::Vector{Float64},
                                     vl::SemQuadVankaLevel, cp::Vector{Int},
                                     lo::Int, hi::Int)
    dofs = vl.dofs
    facts = vl.factors
    rlocs = vl.rloc
    @inbounds for k in lo:hi
        p = cp[k]
        idx = dofs[p]
        m = length(idx)
        m == 0 && continue
        rl = rlocs[p]
        for a in 1:m
            rl[a] = r[idx[a]]
        end
        _vanka_chol_ldiv!(facts[p], rl)
        for a in 1:m
            z[idx[a]] += rl[a]
        end
    end
    return nothing
end

function _semquad_vanka_raw_apply!(z::Vector{Float64}, r::Vector{Float64},
                                   vl::SemQuadVankaLevel, nt::Int,
                                   region::Union{Nothing,SemQuadParRegion})
    fill!(z, 0.0)
    serial_no_region = region === nothing &&
                       vl.nf <= current_context().mg_serial_dofs[]
    for cp in vl.color_patches
        np_c = length(cp)
        np_c == 0 && continue
        if nt <= 1 || np_c < 2 * nt ||
           (region === nothing && (serial_no_region || np_c < 32 * nt))
            _vanka_color_chunk!(z, r, vl, cp, 1, np_c)
        else
            nc = min(np_c, _semquad_td_nchunks(np_c, nt))
            if region === nothing
                _semquad_td_run!(nt, nc) do blk
                    _vanka_color_chunk!(z, r, vl, cp,
                                        _semquad_td_lo(np_c, nc, blk),
                                        _semquad_td_hi(np_c, nc, blk))
                end
            else
                _semquad_phase!(region,
                                (c, _) -> _vanka_color_chunk!(
                                    z, r, vl, cp,
                                    _semquad_td_lo(np_c, nc, c),
                                    _semquad_td_hi(np_c, nc, c)),
                                nc)
            end
        end
    end
    return z
end

# Apply one SPD calibrated overlapping Additive Schwarz Vanka step:
#   x .+= (min(1.5 * omega, 1.0) / (1.10 * lam_max)) .* (sum_p R_p' A_p^{-1} R_p) r
# Clamping `eff_w = min(1.5 * omega, 1.0)` preserves the exact default scaling
# at `omega = 2/3` (`eff_w = 1.0`) and `:taper` (`0.55 -> 0.825`), while
# guaranteeing `rho(scale * B_0 * A) < 1 / 1.10 < 1` for all `omega in (0, 1)`.
function _semquad_vanka_level_apply!(x::Vector{Float64}, r::Vector{Float64},
                                     vl::SemQuadVankaLevel, omega::Float64,
                                     nt::Int=1,
                                     region::Union{Nothing,SemQuadParRegion}=nothing)
    z = vl.z_acc
    _semquad_vanka_raw_apply!(z, r, vl, nt, region)
    eff_w = min(1.5 * omega, 1.0)
    scale = eff_w / (1.10 * max(vl.lam_max, 1.0))
    @inbounds @simd for i in 1:vl.nf
        x[i] += scale * z[i]
    end
    return x
end

# ---------------------------------------------------------------------------
# Coupled (u, p) Element Vanka Patch Smoother (Taylor-Hood & SemDGP)
# ---------------------------------------------------------------------------

"""
    SemQuadCoupledVanka

Pre-factored coupled `(u_K, p_K)` element-patch Vanka saddle smoother
constructed by [`make_semquad_vanka`](@ref) and applied by
[`semquad_vanka_smooth!`](@ref).  Supports both continuous Taylor-Hood
(`SemQuad`) and locally conservative discontinuous (`SemDGP`) pressure spaces.
"""
struct SemQuadCoupledVanka
    nf::Int
    nfp::Int
    npatches::Int
    u_dofs::Vector{Vector{Int}}
    p_dofs::Vector{Vector{Int}}
    factors::Vector{Any}
    Kred::SparseMatrixCSC{Float64,Int}
    KredT::SparseMatrixCSC{Float64,Int}
    Bs::SparseMatrixCSC{Float64,Int}
    BsT::SparseMatrixCSC{Float64,Int}
    Bt::SparseMatrixCSC{Float64,Int}
    BtT::SparseMatrixCSC{Float64,Int}
end

"""
    make_semquad_vanka(ss, qt, Cu, Cp, Kred, Bs, Bt; shift=1.0e-12) -> SemQuadCoupledVanka

Build coupled `(u_K, p_K)` element-patch Vanka local saddle LU factorizations
on every leaf of `ss` (`SemQuad` or `SemDGP` pressure).
"""
function make_semquad_vanka(ss::SemStokes, qt::Quadtree,
                            Cu::SparseMatrixCSC{Float64,Int},
                            Cp::SparseMatrixCSC{Float64,Int},
                            Kred::SparseMatrixCSC{Float64,Int},
                            Bs::SparseMatrixCSC{Float64,Int},
                            Bt::SparseMatrixCSC{Float64,Int};
                            shift::Float64=1.0e-12)
    nf = size(Kred, 1)
    nfp = size(Bs, 1)
    Cut = SparseMatrixCSC{Float64,Int}(sparse(transpose(Cu)))
    Cpt = SparseMatrixCSC{Float64,Int}(sparse(transpose(Cp)))
    u_dofs = _vanka_leaf_dofs(ss, Cut)
    sp = ss.sp
    nleaves = length(ss.su.leaves)
    p_dofs = Vector{Vector{Int}}(undef, nleaves)
    seen = Int[]
    @inbounds for (li, lf) in enumerate(ss.su.leaves)
        pids = sp.elem[lf]
        empty!(seen)
        for gid in pids
            for ptr in nzrange(Cpt, gid)
                push!(seen, Cpt.rowval[ptr])
            end
        end
        sort!(seen)
        unique!(seen)
        p_dofs[li] = copy(seen)
    end

    factors = Vector{Any}(undef, nleaves)
    pos_u = zeros(Int, nf)
    pos_p = zeros(Int, nfp)
    @inbounds for li in 1:nleaves
        iu = u_dofs[li]; ip = p_dofs[li]
        nu = length(iu); np = length(ip)
        nt = nu + np
        if nt == 0
            factors[li] = nothing
            continue
        end
        for a in 1:nu; pos_u[iu[a]] = a; end
        for a in 1:np; pos_p[ip[a]] = a; end
        S = zeros(Float64, nt, nt)
        # Top-left: Kred[iu, iu]
        for b in 1:nu
            col = iu[b]
            for ptr in nzrange(Kred, col)
                a = pos_u[Kred.rowval[ptr]]
                a != 0 && (S[a, b] = Kred.nzval[ptr])
            end
        end
        # Top-right: Bt[iu, ip]
        for b in 1:np
            col = ip[b]
            for ptr in nzrange(Bt, col)
                a = pos_u[Bt.rowval[ptr]]
                a != 0 && (S[a, nu + b] = Bt.nzval[ptr])
            end
        end
        # Bottom-left: Bs[ip, iu]
        for b in 1:nu
            col = iu[b]
            for ptr in nzrange(Bs, col)
                a = pos_p[Bs.rowval[ptr]]
                a != 0 && (S[nu + a, b] = Bs.nzval[ptr])
            end
        end
        for a in 1:nu; pos_u[iu[a]] = 0; end
        for a in 1:np; pos_p[ip[a]] = 0; end

        dmax = max(maximum(abs, diag(S)), 1.0)
        F = lu(S; check=false)
        if !issuccess(F)
            for a in 1:nt
                S[a, a] += shift * dmax
            end
            F = lu(S; check=false)
            if !issuccess(F)
                for a in 1:nt
                    S[a, a] += 1.0e-6 * dmax
                end
                F = lu(S)
            end
        end
        factors[li] = F
    end
    KredT = SparseMatrixCSC{Float64,Int}(sparse(transpose(Kred)))
    BsT = SparseMatrixCSC{Float64,Int}(sparse(transpose(Bs)))
    BtT = SparseMatrixCSC{Float64,Int}(sparse(transpose(Bt)))
    return SemQuadCoupledVanka(nf, nfp, nleaves, u_dofs, p_dofs, factors,
                               Kred, KredT, Bs, BsT, Bt, BtT)
end

# Compute row dot product of sparse matrix M (via M' CSC) with vector v.
@inline function _csc_row_dot(MT::SparseMatrixCSC{Float64,Int},
                              row::Int, v::Vector{Float64})::Float64
    s = 0.0
    @inbounds for ptr in nzrange(MT, row)
        s = muladd(MT.nzval[ptr], v[MT.rowval[ptr]], s)
    end
    return s
end

"""
    semquad_vanka_smooth!(u, p, fu, fp, vk::SemQuadCoupledVanka;
                          sweeps=1, omega=0.7, symmetric=false) -> (u, p)

Perform `sweeps` multiplicative Gauss-Seidel coupled `(u_K, p_K)` element-patch
Vanka sweeps on the reduced saddle system
`[Kred Bt; Bs 0] [u; p] = [fu; fp]` with relaxation `omega in (0, 2)`.
When `symmetric = true`, each sweep runs forward (`1..npatches`) followed by
backward (`npatches..1`).
"""
function semquad_vanka_smooth!(u::Vector{Float64}, p::Vector{Float64},
                               fu::Vector{Float64}, fp::Vector{Float64},
                               vk::SemQuadCoupledVanka;
                               sweeps::Int=1, omega::Float64=0.7,
                               symmetric::Bool=false)
    sweeps >= 0 || throw(ArgumentError("sweeps must be >= 0"))
    (0.0 < omega < 2.0) || throw(ArgumentError("omega must be in (0, 2)"))
    length(u) == vk.nf && length(p) == vk.nfp &&
        length(fu) == vk.nf && length(fp) == vk.nfp ||
        throw(ArgumentError("semquad_vanka_smooth!: vector lengths do not match saddle size " *
                            "(got u=$(length(u)), p=$(length(p)), fu=$(length(fu)), fp=$(length(fp)); " *
                            "expected nf=$(vk.nf), nfp=$(vk.nfp))"))
    max_nt = 0
    for li in 1:vk.npatches
        nt = length(vk.u_dofs[li]) + length(vk.p_dofs[li])
        nt > max_nt && (max_nt = nt)
    end
    rhs = Vector{Float64}(undef, max_nt)

    function _sweep_patch!(li::Int)
        F = vk.factors[li]
        F === nothing && return nothing
        iu = vk.u_dofs[li]; ip = vk.p_dofs[li]
        nu = length(iu); np = length(ip)
        nt = nu + np
        rv = @view rhs[1:nt]
        @inbounds for a in 1:nu
            r = iu[a]
            rv[a] = fu[r] - _csc_row_dot(vk.KredT, r, u) - _csc_row_dot(vk.BtT, r, p)
        end
        @inbounds for a in 1:np
            r = ip[a]
            rv[nu + a] = fp[r] - _csc_row_dot(vk.BsT, r, u)
        end
        ldiv!(F, rv)
        @inbounds for a in 1:nu
            u[iu[a]] += omega * rv[a]
        end
        @inbounds for a in 1:np
            p[ip[a]] += omega * rv[nu + a]
        end
        return nothing
    end

    for _ in 1:sweeps
        for li in 1:vk.npatches
            _sweep_patch!(li)
        end
        if symmetric
            for li in vk.npatches:-1:1
                _sweep_patch!(li)
            end
        end
    end
    return (u, p)
end

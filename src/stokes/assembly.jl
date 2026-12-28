# Reference Stokes element matrices, make_semstokes and the sparse pressure mass/stiffness.
"""
    make_semstokes(qt, p; geom=CartesianBox(qt), pressure=:continuous)

Velocity `Q_p` and pressure spaces on the same tree and geometry:

* `pressure = :continuous` (default): Taylor–Hood `Q_p / Q_{p-1}` (`sp::SemQuad`),
  bit-identical to all historical call sites;
* `pressure = :discontinuous`: locally conservative `Q_p / P_{-(p-1)}`
  (`sp::SemDGP`, physical centered/scaled Legendre basis, Arnold–Boffi–Falk 2002),
  enforcing `int_K div(u_h) dV = 0` to machine precision on every leaf `K`.

`p` is the **velocity** degree and must be `>= 2`.
"""
function make_semstokes(qt::Quadtree, p::Int;
                        geom::AbstractGeometry=CartesianBox(qt),
                        pressure::Symbol=:continuous)
    p >= 2 ||
        throw(ArgumentError("make_semstokes requires p >= 2 (got p=$p): the " *
            "velocity space is Q_p and the pressure space is Q_{p-1} or P_{-(p-1)}, " *
            "so p = 1 would build an unstable Q_1/Q_0 (or Q_1/P_0) pair.  Use p = 2 or higher."))
    pressure in (:continuous, :discontinuous) ||
        throw(ArgumentError("make_semstokes: pressure must be :continuous or " *
                            ":discontinuous (got :$pressure)"))
    su = make_semquad(qt, p; geom=geom)
    sp = pressure === :continuous ?
         _make_semquad_space(qt, p - 1; geom=geom) :
         make_semdgp(qt, p - 1; geom=geom)
    return SemStokes(p, p - 1, su, sp)
end

"""Reference element matrices for Q_p velocity / Q_q pressure (constant eta)."""
function _sem_stokes_elem(p::Int, q::Int)
    ru = gll_rule(p)
    n = p + 1
    D = zeros(Float64, n, n)
    for i in 1:n
        _, dL = lagrange_eval(ru, ru.nodes[i]); D[i, :] .= dL
    end
    W = Diagonal(ru.weights)
    W2 = kron(W, W)
    Dx = kron(Matrix{Float64}(I, n, n), D)
    Dz = kron(D, Matrix{Float64}(I, n, n))
    Axx = 2.0 .* (Dx' * W2 * Dx) .+ Dz' * W2 * Dz
    Azz = 2.0 .* (Dz' * W2 * Dz) .+ Dx' * W2 * Dx
    Axz = Dz' * W2 * Dx
    # pressure basis evaluated at the velocity GLL nodes
    rq = gll_rule(q)
    nq = q + 1
    E = zeros(Float64, n, nq)
    for i in 1:n
        val, _ = lagrange_eval(rq, ru.nodes[i])
        E[i, :] .= val
    end
    Bx = kron(E' * W, E' * W * D)
    Bz = kron(E' * W * D, E' * W)
    return Axx, Azz, Axz, Bx, Bz
end

"""
    assemble_semquad_pressure_mass(sp; weight=nothing, nq=0)

Sparse pressure mass matrix `M_ij = int weight(x,y) q_i q_j` on the quadtree
pressure space.  This is the standard spectrally-equivalent preconditioner for
the Taylor–Hood Schur complement (Elman, Silvester & Wathen 2014, §4.2): use
`Cp' * M * Cp` as the preconditioner for `S = Bs K^{-1} Bt`.  The full matrix
integrates to the domain area with `weight=nothing`.

`nq = 0` keeps the historical `p+2` Gauss points; the strain-weakening assembly
passes the energy quadrature explicitly so that its
weighted mass matrix uses the same rule as the energy mass matrix.
"""
function assemble_semquad_pressure_mass(sp::SemQuad;
                                        weight::Union{Nothing,Function}=nothing,
                                        nq::Int=0)
    return _assemble_semquad_pressure_mass(sp.geom, sp; weight=weight, nq=nq)
end

# Historical box body, verbatim; the geometry argument is not read here.
function _assemble_semquad_pressure_mass(::CartesianBox, sp::SemQuad;
                                         weight::Union{Nothing,Function}=nothing,
                                         nq::Int=0)
    p = sp.p
    n = p + 1
    nv = n * n
    fd = make_fedata(max(2, p), p; nq=nq)   # Gauss points; fd.phi_p is the Q_p basis
    nl = length(sp.leaves)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, nl * nv * nv); sizehint!(J, nl * nv * nv); sizehint!(V, nl * nv * nv)
    phi_q = Vector{Float64}(undef, nv)
    if weight === nothing
        Mref = zeros(Float64, nv, nv)
        @inbounds for qy in 1:fd.nq, qx in 1:fd.nq
            wq = fd.gl_w[qx] * fd.gl_w[qy]
            for b in 1:n, a in 1:n
                phi_q[(b - 1) * n + a] = fd.phi_p[a, qx] * fd.phi_p[b, qy]
            end
            for ib in 1:nv
                wpb = wq * phi_q[ib]
                for ia in 1:nv
                    Mref[ia, ib] += phi_q[ia] * wpb
                end
            end
        end
        @inbounds for lf in sp.leaves
            s = 0.25 * leaf_hx(sp, lf[1]) * leaf_hy(sp, lf[1])
            pids = sp.elem[lf]
            for ib in 1:nv
                gb = pids[ib]
                for ia in 1:nv
                    v = s * Mref[ia, ib]
                    if v != 0.0
                        push!(I, pids[ia]); push!(J, gb); push!(V, v)
                    end
                end
            end
        end
        return sparse(I, J, V, sp.N, sp.N)
    end
    Me = Matrix{Float64}(undef, nv, nv)
    @inbounds for lf in sp.leaves
        hx = leaf_hx(sp, lf[1]); hy = leaf_hy(sp, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        pids = sp.elem[lf]
        fill!(Me, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy] *
                weight(x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx,
                       y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy)
            for b in 1:n, a in 1:n
                phi_q[(b - 1) * n + a] = fd.phi_p[a, qx] * fd.phi_p[b, qy]
            end
            for ib in 1:nv
                wpb = w * phi_q[ib]
                for ia in 1:nv
                    Me[ia, ib] += phi_q[ia] * wpb
                end
            end
        end
        for ib in 1:nv
            gb = pids[ib]
            for ia in 1:nv
                v = Me[ia, ib]
                if v != 0.0
                    push!(I, pids[ia]); push!(J, gb); push!(V, v)
                end
            end
        end
    end
    return sparse(I, J, V, sp.N, sp.N)
end

# Mapped body: `M_ij = int weight(x,y) q_i q_j detJ dS`, with the mapped volume
# measure `quad_measure = detJ * gl_w * gl_w` and the physical quadrature point
# for the weight function.  Cut-2 scope note: GEOM_DESIGN §3 cut 2 says the
# pressure mass/stiffness are "left box-only with a guard" (their only mapped
# consumer would be the cut-5 MG pressure preconditioner).  The block is
# implemented here anyway, additively, because the cut-2 gate list requires
# comparing it against the box kernel through the box map (G268) and it is the
# cheapest possible scalar proof that the mapped measure is right; no mapped
# production path reaches it before cut 5 (a mapped solve accepts
# `linear=:direct` only, and `:schur_cg` is refused).  It is imported capital in
# cut 5, not a behaviour change now.
function _assemble_semquad_pressure_mass(g::AbstractGeometry, sp::SemQuad;
                                         weight::Union{Nothing,Function}=nothing,
                                         nq::Int=0)
    p = sp.p
    n = p + 1
    nv = n * n
    fd = make_fedata(max(2, p), p; nq=nq)
    nl = length(sp.leaves)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, nl * nv * nv); sizehint!(J, nl * nv * nv); sizehint!(V, nl * nv * nv)
    phi_q = Vector{Float64}(undef, nv)
    Me = Matrix{Float64}(undef, nv, nv)
    @inbounds for lf in sp.leaves
        lm = leaf_metric(g, sp, lf, fd)
        pids = sp.elem[lf]
        fill!(Me, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            if weight !== nothing
                x, y = quad_point(lm, sp, lf, fd, qx, qy)
                w *= weight(x, y)
            end
            for b in 1:n, a in 1:n
                phi_q[(b - 1) * n + a] = fd.phi_p[a, qx] * fd.phi_p[b, qy]
            end
            for ib in 1:nv
                wpb = w * phi_q[ib]
                for ia in 1:nv
                    Me[ia, ib] += phi_q[ia] * wpb
                end
            end
        end
        for ib in 1:nv
            gb = pids[ib]
            for ia in 1:nv
                v = Me[ia, ib]
                if v != 0.0
                    push!(I, pids[ia]); push!(J, gb); push!(V, v)
                end
            end
        end
    end
    return sparse(I, J, V, sp.N, sp.N)
end

"""
    assemble_semquad_pressure_stiffness(sp; weight=nothing)

Sparse pressure stiffness `int weight(x,y) grad q_i . grad q_j` on the quadtree
pressure space.  With one pressure dof pinned (the caller's `Cp`) it is SPD and
can serve as a Schur-complement preconditioner for strongly variable viscosity,
where a (weighted) pressure mass matrix is a poorer approximation.
"""
function assemble_semquad_pressure_stiffness(sp::SemQuad;
                                              weight::Union{Nothing,Function}=nothing)
    return _assemble_semquad_pressure_stiffness(sp.geom, sp; weight=weight)
end

# Historical box body, verbatim; the geometry argument is not read here.
function _assemble_semquad_pressure_stiffness(::CartesianBox, sp::SemQuad;
                                              weight::Union{Nothing,Function}=nothing)
    p = sp.p
    n = p + 1
    nv = n * n
    fd = make_fedata(max(2, p), p)
    nl = length(sp.leaves)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, nl * nv * nv); sizehint!(J, nl * nv * nv); sizehint!(V, nl * nv * nv)
    gx_q = Vector{Float64}(undef, nv)
    gz_q = Vector{Float64}(undef, nv)
    Ke = Matrix{Float64}(undef, nv, nv)
    @inbounds for lf in sp.leaves
        hx = leaf_hx(sp, lf[1]); hy = leaf_hy(sp, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        ihx = 2.0 / hx; ihy = 2.0 / hy
        pids = sp.elem[lf]
        fill!(Ke, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            weight === nothing || (w *= weight(x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx,
                                               y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy))
            for b in 1:n, a in 1:n
                k = (b - 1) * n + a
                gx_q[k] = fd.dphi_p[a, qx] * fd.phi_p[b, qy] * ihx
                gz_q[k] = fd.phi_p[a, qx] * fd.dphi_p[b, qy] * ihy
            end
            for ib in 1:nv
                wgxb = w * gx_q[ib]
                wgzb = w * gz_q[ib]
                for ia in 1:nv
                    Ke[ia, ib] += gx_q[ia] * wgxb + gz_q[ia] * wgzb
                end
            end
        end
        for ib in 1:nv
            gb = pids[ib]
            for ia in 1:nv
                v = Ke[ia, ib]
                if v != 0.0
                    push!(I, pids[ia]); push!(J, gb); push!(V, v)
                end
            end
        end
    end
    return sparse(I, J, V, sp.N, sp.N)
end

# Mapped body of the pressure stiffness: `int weight grad q_i . grad q_j dV`
# with the physical mapped gradients (chain rule).  See the cut-2 scope note on
# the mapped pressure mass above; the box body is untouched.
function _assemble_semquad_pressure_stiffness(g::AbstractGeometry, sp::SemQuad;
                                              weight::Union{Nothing,Function}=nothing)
    p = sp.p
    n = p + 1
    nv = n * n
    fd = make_fedata(max(2, p), p)
    nl = length(sp.leaves)
    I = Int[]; J = Int[]; V = Float64[]
    sizehint!(I, nl * nv * nv); sizehint!(J, nl * nv * nv); sizehint!(V, nl * nv * nv)
    gx_q = Vector{Float64}(undef, nv)
    gz_q = Vector{Float64}(undef, nv)
    Ke = Matrix{Float64}(undef, nv, nv)
    @inbounds for lf in sp.leaves
        lm = leaf_metric(g, sp, lf, fd)
        pids = sp.elem[lf]
        fill!(Ke, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            if weight !== nothing
                x, y = quad_point(lm, sp, lf, fd, qx, qy)
                w *= weight(x, y)
            end
            for b in 1:n, a in 1:n
                gxa, gza = basis_grad_p(lm, fd, qx, qy, a, b)
                k = (b - 1) * n + a
                gx_q[k] = gxa
                gz_q[k] = gza
            end
            for ib in 1:nv
                wgxb = w * gx_q[ib]
                wgzb = w * gz_q[ib]
                for ia in 1:nv
                    Ke[ia, ib] += gx_q[ia] * wgxb + gz_q[ia] * wgzb
                end
            end
        end
        for ib in 1:nv
            gb = pids[ib]
            for ia in 1:nv
                v = Ke[ia, ib]
                if v != 0.0
                    push!(I, pids[ia]); push!(J, gb); push!(V, v)
                end
            end
        end
    end
    return sparse(I, J, V, sp.N, sp.N)
end


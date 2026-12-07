# Discontinuous pressure `SemDGP` mass and stiffness assembly.

# Block-diagonal SPD pressure mass matrix `M_ij = int weight(x, y) phi_i phi_j dV`
# on `SemDGP` (strictly block-diagonal with `nloc x nloc` blocks per leaf).
function assemble_semquad_pressure_mass(sp::SemDGP;
                                        weight::Union{Nothing,Function}=nothing,
                                        nq::Int=0)
    return _assemble_semdgp_pressure_mass(sp.geom, sp; weight=weight, nq=nq)
end

function _assemble_semdgp_pressure_mass(::CartesianBox, sp::SemDGP;
                                        weight::Union{Nothing,Function}=nothing,
                                        nq::Int=0)
    q = sp.p
    nloc = sp.nloc
    nq_eff = nq > 0 ? nq : max(q + 2, 3)
    fd = make_fedata(max(q + 1, 2), max(q, 1); nq=nq_eff)
    nl = length(sp.leaves)
    I = Vector{Int}(undef, nl * nloc * nloc)
    J = Vector{Int}(undef, nl * nloc * nloc)
    V = Vector{Float64}(undef, nl * nloc * nloc)
    vals = Vector{Float64}(undef, nloc)
    Mloc = Matrix{Float64}(undef, nloc, nloc)
    ptr = 0
    @inbounds for li in 1:nl
        lf = sp.leaves[li]
        hx = leaf_hx(sp, lf[1]); hy = leaf_hy(sp, lf[1])
        x0 = lf[2] * hx; y0 = lf[3] * hy
        xc, yc = sp.centers[li]
        sx, sy = sp.scales[li]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        fill!(Mloc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            x = x0 + 0.5 * (fd.gl_x[qx] + 1.0) * hx
            y = y0 + 0.5 * (fd.gl_x[qy] + 1.0) * hy
            w = 0.25 * hx * hy * fd.gl_w[qx] * fd.gl_w[qy]
            weight === nothing || (w *= weight(x, y))
            _dgp_basis!(vals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            for b in 1:nloc
                wb = w * vals[b]
                for a in 1:nloc
                    Mloc[a, b] += wb * vals[a]
                end
            end
        end
        base = (li - 1) * nloc
        for b in 1:nloc, a in 1:nloc
            ptr += 1
            I[ptr] = base + a
            J[ptr] = base + b
            V[ptr] = Mloc[a, b]
        end
    end
    return sparse(I, J, V, sp.N, sp.N)
end

function _assemble_semdgp_pressure_mass(g::AbstractGeometry, sp::SemDGP;
                                        weight::Union{Nothing,Function}=nothing,
                                        nq::Int=0)
    q = sp.p
    nloc = sp.nloc
    nq_eff = nq > 0 ? nq : max(q + 2, 3)
    fd = make_fedata(max(q + 1, 2), max(q, 1); nq=nq_eff)
    nl = length(sp.leaves)
    I = Vector{Int}(undef, nl * nloc * nloc)
    J = Vector{Int}(undef, nl * nloc * nloc)
    V = Vector{Float64}(undef, nl * nloc * nloc)
    vals = Vector{Float64}(undef, nloc)
    Mloc = Matrix{Float64}(undef, nloc, nloc)
    ptr = 0
    @inbounds for li in 1:nl
        lf = sp.leaves[li]
        lm = leaf_metric(g, sp, lf, fd)
        xc, yc = sp.centers[li]
        sx, sy = sp.scales[li]
        inv_sx = 1.0 / sx; inv_sy = 1.0 / sy
        fill!(Mloc, 0.0)
        for qy in 1:fd.nq, qx in 1:fd.nq
            w = quad_measure(lm, fd, qx, qy)
            x, y = quad_point(lm, sp, lf, fd, qx, qy)
            weight === nothing || (w *= weight(x, y))
            _dgp_basis!(vals, q, (x - xc) * inv_sx, (y - yc) * inv_sy)
            for b in 1:nloc
                wb = w * vals[b]
                for a in 1:nloc
                    Mloc[a, b] += wb * vals[a]
                end
            end
        end
        base = (li - 1) * nloc
        for b in 1:nloc, a in 1:nloc
            ptr += 1
            I[ptr] = base + a
            J[ptr] = base + b
            V[ptr] = Mloc[a, b]
        end
    end
    return sparse(I, J, V, sp.N, sp.N)
end

function assemble_semquad_pressure_stiffness(sp::SemDGP;
                                             weight::Union{Nothing,Function}=nothing)
    throw(ArgumentError(
        "SemDGP is a discontinuous pressure space (P_{-(p-1)}) and has no " *
        "conforming H^1 pressure stiffness matrix; use " *
        "mg_pressure_precond = :mass, :scaled_mass, :bfbt, :lsc, or :auto."))
end

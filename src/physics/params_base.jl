# Base-state profiles Tbar/dTbar used by the energy assembly and diagnostics.

"""
    Tbar(z::Float64, H::Float64) -> Float64

1-D Cartesian steady conductive base temperature profile
`(1 - z) + (H / 2) * z * (1 - z)` for internal heating rate `H` on `z in [0, 1]`.
"""
@inline Tbar(z::Float64, H::Float64) = (1.0 - z) + 0.5 * H * z * (1.0 - z)

"""
    dTbar(z::Float64, H::Float64) -> Float64

Vertical derivative `dTbar/dz = -1 + (H / 2) * (1 - 2z)` of [`Tbar`](@ref).
"""
@inline dTbar(z::Float64, H::Float64) = -1.0 + 0.5 * H * (1.0 - 2.0 * z)


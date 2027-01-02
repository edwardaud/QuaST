# Stage X4: Zero-dependency safe recursive-descent mathematical expression
# compiler and evaluator for QuaST TOML parameter cards.
#
# Design principles:
#   - Never calls `Meta.parse`, `eval`, or `Base.invokelatest` (immune to code
#     injection and world-age overhead).
#   - Compiles expressions once into a flat immutable `Vector{_ExprNode}` of
#     `isbits` AST nodes; evaluation is allocation-free, type-stable (`Float64`),
#     and 100% thread-safe / reentrant.
#   - `MathExpr2 <: AbstractMathExpr <: Function` and
#     `MathExpr3 <: AbstractMathExpr <: Function` satisfy every `::Function`
#     signature in `Params` while preserving the verbatim `.source` string for
#     lossless `save_toml_card` round-trips.

const _EXPR_MAX_LEN = 4096
const _EXPR_MAX_NODES = 1024
const _EXPR_MAX_DEPTH = 64

# Flat AST opcodes
const _OP_CONST      = UInt8(1)
const _OP_X          = UInt8(2)
const _OP_Y          = UInt8(3)
const _OP_T          = UInt8(4)
const _OP_NEG        = UInt8(5)
const _OP_NOT        = UInt8(6)
const _OP_ADD        = UInt8(7)
const _OP_SUB        = UInt8(8)
const _OP_MUL        = UInt8(9)
const _OP_DIV        = UInt8(10)
const _OP_POW        = UInt8(11)
const _OP_LT         = UInt8(12)
const _OP_LE         = UInt8(13)
const _OP_GT         = UInt8(14)
const _OP_GE         = UInt8(15)
const _OP_EQ         = UInt8(16)
const _OP_NE         = UInt8(17)
const _OP_AND        = UInt8(18)
const _OP_OR         = UInt8(19)
const _OP_TERN       = UInt8(20)
const _OP_SIN        = UInt8(21)
const _OP_COS        = UInt8(22)
const _OP_TAN        = UInt8(23)
const _OP_ASIN       = UInt8(24)
const _OP_ACOS       = UInt8(25)
const _OP_ATAN       = UInt8(26)
const _OP_SINH       = UInt8(27)
const _OP_COSH       = UInt8(28)
const _OP_TANH       = UInt8(29)
const _OP_EXP        = UInt8(30)
const _OP_LOG        = UInt8(31)
const _OP_LOG10      = UInt8(32)
const _OP_SQRT       = UInt8(33)
const _OP_CBRT       = UInt8(34)
const _OP_ABS        = UInt8(35)
const _OP_SIGN       = UInt8(36)
const _OP_FLOOR      = UInt8(37)
const _OP_CEIL       = UInt8(38)
const _OP_ERF        = UInt8(39)
const _OP_ERFC       = UInt8(40)
const _OP_HEAVISIDE  = UInt8(41)
const _OP_ATAN2      = UInt8(42)
const _OP_HYPOT      = UInt8(43)
const _OP_MIN        = UInt8(44)
const _OP_MAX        = UInt8(45)
const _OP_MOD        = UInt8(46)
const _OP_STEP       = UInt8(47)
const _OP_CLAMP      = UInt8(48)
const _OP_SMOOTHSTEP = UInt8(49)
const _OP_CHAIN_HEAD = UInt8(50)
const _OP_CHAIN_STEP = UInt8(51)

struct _ExprNode
    op::UInt8
    a::Int32
    b::Int32
    c::Int32
    val::Float64
end

"""
    AbstractMathExpr <: Function

Abstract supertype for compiled, safe TOML mathematical expressions
([`MathExpr2`](@ref) and [`MathExpr3`](@ref)) produced by
[`parse_math_expr`](@ref).  Because subtypes inherit from `Function`, they can
be stored directly in [`Params`](@ref) callback fields (`eta_multiplier`,
`rho_multiplier`, `k_fun`, `H_fun`, `G_fun`, `wall_u`, `wall_un`, `wall_t`,
`wall_tn`) and round-trip losslessly through [`save_toml_card`](@ref).
"""
abstract type AbstractMathExpr <: Function end

"""
    MathExpr2 <: AbstractMathExpr

Compiled safe 2-argument mathematical expression callable as `f(x, y)::Float64`
(with `z` accepted as an alias for `y` in the source string).  Construct via
[`parse_math_expr`](@ref).
"""
struct MathExpr2 <: AbstractMathExpr
    source::String
    nodes::Vector{_ExprNode}
    root::Int32
end

"""
    MathExpr3 <: AbstractMathExpr

Compiled safe 3-argument time-dependent mathematical expression callable as
`f(x, y, t)::Float64` (with `z` accepted as an alias for `y` in the source
string).  Construct via [`parse_math_expr`](@ref).
"""
struct MathExpr3 <: AbstractMathExpr
    source::String
    nodes::Vector{_ExprNode}
    root::Int32
end

Base.:(==)(a::MathExpr2, b::MathExpr2) =
    a.source == b.source && a.root == b.root && a.nodes == b.nodes
Base.:(==)(a::MathExpr3, b::MathExpr3) =
    a.source == b.source && a.root == b.root && a.nodes == b.nodes
Base.hash(e::MathExpr2, h::UInt) = hash((e.source, e.root, e.nodes), h)
Base.hash(e::MathExpr3, h::UInt) = hash((e.source, e.root, e.nodes), h)
Base.show(io::IO, e::MathExpr2) = print(io, "MathExpr2(\"", e.source, "\")")
Base.show(io::IO, e::MathExpr3) = print(io, "MathExpr3(\"", e.source, "\")")

# Machine-precision (< 2e-15) zero-dependency pure-Julia erf and erfc:
#   - |x| <= 3.5: positive-term Kummer series
#       erf(x) = (2/sqrt(pi)) * x * exp(-x^2) * sum_{k>=0} (2*x^2)^k / (2k+1)!!
#   - |x| >  3.5: Laplace continued fraction for erfc via modified Lentz
const _INV_SQRT_PI = 0.56418958354775628695

@inline function _math_erfc_pos(x::Float64)::Float64
    x >= 27.5 && return 0.0
    # Continued fraction: erfc(x) = exp(-x^2)/sqrt(pi) * 1/(x + a1/(x + a2/(x + ...)))
    # where a_k = k / 2.
    tiny = 1.0e-300
    b = x
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for k in 1:64
        ak = 0.5 * Float64(k)
        d = b + ak * d
        abs(d) < tiny && (d = tiny)
        c = b + ak / c
        abs(c) < tiny && (c = tiny)
        d = 1.0 / d
        del = d * c
        h *= del
        abs(del - 1.0) <= 1.0e-15 && break
    end
    return _INV_SQRT_PI * exp(-x * x) * h
end

@inline function _math_erf_pos(x::Float64)::Float64
    x == 0.0 && return 0.0
    x >= 6.0 && return 1.0
    if x > 3.5
        return 1.0 - _math_erfc_pos(x)
    end
    x2 = 2.0 * x * x
    term = 1.0
    s = 1.0
    for k in 1:80
        term *= x2 / Float64(2 * k + 1)
        s += term
        term <= 1.0e-16 * s && break
    end
    return (2.0 * _INV_SQRT_PI) * x * exp(-x * x) * s
end

@inline function _math_erf(x::Float64)::Float64
    isnan(x) && return NaN
    return x < 0.0 ? -_math_erf_pos(-x) : _math_erf_pos(x)
end

@inline function _math_erfc(x::Float64)::Float64
    isnan(x) && return NaN
    if x >= 3.5
        return _math_erfc_pos(x)
    elseif x <= -3.5
        return 2.0 - _math_erfc_pos(-x)
    end
    return 1.0 - _math_erf(x)
end

@inline _expr_truthy(v::Float64)::Bool = !isnan(v) && v != 0.0

# Allocation-free recursive evaluator over the flat `isbits` node array.
function _eval_node(nodes::Vector{_ExprNode}, idx::Int32,
                    x::Float64, y::Float64, t::Float64)::Float64
    @inbounds nd = nodes[idx]
    op = nd.op
    if op == _OP_CONST
        return nd.val
    elseif op == _OP_X
        return x
    elseif op == _OP_Y
        return y
    elseif op == _OP_T
        return t
    elseif op == _OP_ADD
        return _eval_node(nodes, nd.a, x, y, t) + _eval_node(nodes, nd.b, x, y, t)
    elseif op == _OP_SUB
        return _eval_node(nodes, nd.a, x, y, t) - _eval_node(nodes, nd.b, x, y, t)
    elseif op == _OP_MUL
        return _eval_node(nodes, nd.a, x, y, t) * _eval_node(nodes, nd.b, x, y, t)
    elseif op == _OP_DIV
        return _eval_node(nodes, nd.a, x, y, t) / _eval_node(nodes, nd.b, x, y, t)
    elseif op == _OP_POW
        av = _eval_node(nodes, nd.a, x, y, t)
        bv = _eval_node(nodes, nd.b, x, y, t)
        return (av < 0.0 && isfinite(bv) && !isinteger(bv)) ? NaN : av^bv
    elseif op == _OP_NEG
        return -_eval_node(nodes, nd.a, x, y, t)
    elseif op == _OP_NOT
        return _expr_truthy(_eval_node(nodes, nd.a, x, y, t)) ? 0.0 : 1.0
    elseif op == _OP_LT
        return _eval_node(nodes, nd.a, x, y, t) < _eval_node(nodes, nd.b, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_LE
        return _eval_node(nodes, nd.a, x, y, t) <= _eval_node(nodes, nd.b, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_GT
        return _eval_node(nodes, nd.a, x, y, t) > _eval_node(nodes, nd.b, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_GE
        return _eval_node(nodes, nd.a, x, y, t) >= _eval_node(nodes, nd.b, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_CHAIN_HEAD
        prev = _eval_node(nodes, nd.a, x, y, t)
        cmp_op = UInt8(nd.c)
        step_idx = nd.b
        while step_idx != Int32(0)
            @inbounds st = nodes[step_idx]
            cur = _eval_node(nodes, st.a, x, y, t)
            ok = if cmp_op == _OP_LT
                prev < cur
            elseif cmp_op == _OP_LE
                prev <= cur
            elseif cmp_op == _OP_GT
                prev > cur
            else
                prev >= cur
            end
            ok || return 0.0
            prev = cur
            cmp_op = UInt8(st.c)
            step_idx = st.b
        end
        return 1.0
    elseif op == _OP_EQ
        return _eval_node(nodes, nd.a, x, y, t) == _eval_node(nodes, nd.b, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_NE
        return _eval_node(nodes, nd.a, x, y, t) != _eval_node(nodes, nd.b, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_AND
        return _expr_truthy(_eval_node(nodes, nd.a, x, y, t)) ?
               (_expr_truthy(_eval_node(nodes, nd.b, x, y, t)) ? 1.0 : 0.0) : 0.0
    elseif op == _OP_OR
        return _expr_truthy(_eval_node(nodes, nd.a, x, y, t)) ?
               1.0 : (_expr_truthy(_eval_node(nodes, nd.b, x, y, t)) ? 1.0 : 0.0)
    elseif op == _OP_TERN
        return _expr_truthy(_eval_node(nodes, nd.a, x, y, t)) ?
               _eval_node(nodes, nd.b, x, y, t) : _eval_node(nodes, nd.c, x, y, t)
    elseif op == _OP_SIN
        return sin(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_COS
        return cos(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_TAN
        return tan(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_ASIN
        v = _eval_node(nodes, nd.a, x, y, t)
        return abs(v) <= 1.0 ? asin(v) : (abs(v) <= 1.0 + 1.0e-12 ? asin(clamp(v, -1.0, 1.0)) : NaN)
    elseif op == _OP_ACOS
        v = _eval_node(nodes, nd.a, x, y, t)
        return abs(v) <= 1.0 ? acos(v) : (abs(v) <= 1.0 + 1.0e-12 ? acos(clamp(v, -1.0, 1.0)) : NaN)
    elseif op == _OP_ATAN
        return atan(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_SINH
        return sinh(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_COSH
        return cosh(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_TANH
        return tanh(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_EXP
        return exp(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_LOG
        v = _eval_node(nodes, nd.a, x, y, t)
        return v >= 0.0 ? log(v) : NaN
    elseif op == _OP_LOG10
        v = _eval_node(nodes, nd.a, x, y, t)
        return v >= 0.0 ? log10(v) : NaN
    elseif op == _OP_SQRT
        v = _eval_node(nodes, nd.a, x, y, t)
        return v >= 0.0 ? sqrt(v) : (v >= -1.0e-12 ? 0.0 : NaN)
    elseif op == _OP_CBRT
        return cbrt(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_ABS
        return abs(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_SIGN
        return Float64(sign(_eval_node(nodes, nd.a, x, y, t)))
    elseif op == _OP_FLOOR
        return floor(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_CEIL
        return ceil(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_ERF
        return _math_erf(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_ERFC
        return _math_erfc(_eval_node(nodes, nd.a, x, y, t))
    elseif op == _OP_HEAVISIDE
        return _eval_node(nodes, nd.a, x, y, t) >= 0.0 ? 1.0 : 0.0
    elseif op == _OP_ATAN2
        return atan(_eval_node(nodes, nd.a, x, y, t), _eval_node(nodes, nd.b, x, y, t))
    elseif op == _OP_HYPOT
        return hypot(_eval_node(nodes, nd.a, x, y, t), _eval_node(nodes, nd.b, x, y, t))
    elseif op == _OP_MIN
        return min(_eval_node(nodes, nd.a, x, y, t), _eval_node(nodes, nd.b, x, y, t))
    elseif op == _OP_MAX
        return max(_eval_node(nodes, nd.a, x, y, t), _eval_node(nodes, nd.b, x, y, t))
    elseif op == _OP_MOD
        return mod(_eval_node(nodes, nd.a, x, y, t), _eval_node(nodes, nd.b, x, y, t))
    elseif op == _OP_STEP
        return _eval_node(nodes, nd.b, x, y, t) >= _eval_node(nodes, nd.a, x, y, t) ? 1.0 : 0.0
    elseif op == _OP_CLAMP
        return clamp(_eval_node(nodes, nd.a, x, y, t),
                     _eval_node(nodes, nd.b, x, y, t),
                     _eval_node(nodes, nd.c, x, y, t))
    elseif op == _OP_SMOOTHSTEP
        e0 = _eval_node(nodes, nd.a, x, y, t)
        e1 = _eval_node(nodes, nd.b, x, y, t)
        xv = _eval_node(nodes, nd.c, x, y, t)
        denom = e1 - e0
        s = denom == 0.0 ? (xv >= e1 ? 1.0 : 0.0) : clamp((xv - e0) / denom, 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)
    end
    return NaN
end

@inline (e::MathExpr2)(x::Real, y::Real)::Float64 =
    _eval_node(e.nodes, e.root, Float64(x), Float64(y), 0.0)
@inline (e::MathExpr3)(x::Real, y::Real, t::Real)::Float64 =
    _eval_node(e.nodes, e.root, Float64(x), Float64(y), Float64(t))

# Integrate zero-overhead static dispatch with driver time-binding helpers.
@inline _is_time_fn(::MathExpr2) = false
@inline _is_time_fn(::MathExpr3) = true
@inline _bind_time_fn(e::MathExpr2, ::Float64) = e
function _bind_time_fn(e::MathExpr3, t::Float64)
    bound = Vector{_ExprNode}(undef, length(e.nodes))
    @inbounds for i in eachindex(e.nodes)
        nd = e.nodes[i]
        bound[i] = nd.op == _OP_T ? _ExprNode(_OP_CONST, Int32(0), Int32(0), Int32(0), t) : nd
    end
    return MathExpr2(e.source, bound, e.root)
end

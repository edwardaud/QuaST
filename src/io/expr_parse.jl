# Stage X4: Tokenizer and recursive-descent parser for safe TOML mathematical
# expressions (paired with the AST types & evaluator in `io/expr_eval.jl`).

const _TK_EOF    = UInt8(0)
const _TK_NUM    = UInt8(1)
const _TK_IDENT  = UInt8(2)
const _TK_PLUS   = UInt8(3)
const _TK_MINUS  = UInt8(4)
const _TK_STAR   = UInt8(5)
const _TK_SLASH  = UInt8(6)
const _TK_CARET  = UInt8(7)
const _TK_LPAREN = UInt8(8)
const _TK_RPAREN = UInt8(9)
const _TK_COMMA  = UInt8(10)
const _TK_QUEST  = UInt8(11)
const _TK_COLON  = UInt8(12)
const _TK_LT     = UInt8(13)
const _TK_LE     = UInt8(14)
const _TK_GT     = UInt8(15)
const _TK_GE     = UInt8(16)
const _TK_EQ     = UInt8(17)
const _TK_NE     = UInt8(18)
const _TK_AND    = UInt8(19)
const _TK_OR     = UInt8(20)
const _TK_NOT    = UInt8(21)

struct _ExprTok
    kind::UInt8
    pos::Int
    text::String
    num::Float64
end

function _expr_tokenize(src::String)
    toks = _ExprTok[]
    n = ncodeunits(src)
    i = 1
    while i <= n
        c = codeunit(src, i)
        if c == UInt8(' ') || c == UInt8('\t') || c == UInt8('\n') || c == UInt8('\r')
            i += 1
            continue
        end
        c < 0x80 || throw(ArgumentError(
            "non-ASCII byte at position $i in expression \"$src\""))
        start = i
        if (UInt8('0') <= c <= UInt8('9')) ||
           (c == UInt8('.') && i < n && UInt8('0') <= codeunit(src, i + 1) <= UInt8('9'))
            has_dot = (c == UInt8('.'))
            i += 1
            while i <= n
                ch = codeunit(src, i)
                if UInt8('0') <= ch <= UInt8('9')
                    i += 1
                elseif ch == UInt8('.') && !has_dot
                    has_dot = true
                    i += 1
                else
                    break
                end
            end
            if i <= n && (codeunit(src, i) == UInt8('e') || codeunit(src, i) == UInt8('E'))
                i += 1
                if i <= n && (codeunit(src, i) == UInt8('+') || codeunit(src, i) == UInt8('-'))
                    i += 1
                end
                exp_start = i
                while i <= n && UInt8('0') <= codeunit(src, i) <= UInt8('9')
                    i += 1
                end
                i > exp_start || throw(ArgumentError(
                    "malformed exponent at position $start in expression \"$src\""))
            end
            txt = src[start:(i - 1)]
            val = tryparse(Float64, txt)
            val === nothing && throw(ArgumentError(
                "invalid numeric literal \"$txt\" at position $start in expression \"$src\""))
            push!(toks, _ExprTok(_TK_NUM, start, txt, val))
        elseif (UInt8('a') <= c <= UInt8('z')) || (UInt8('A') <= c <= UInt8('Z')) || c == UInt8('_')
            i += 1
            while i <= n
                ch = codeunit(src, i)
                if (UInt8('a') <= ch <= UInt8('z')) || (UInt8('A') <= ch <= UInt8('Z')) ||
                   (UInt8('0') <= ch <= UInt8('9')) || ch == UInt8('_')
                    i += 1
                else
                    break
                end
            end
            push!(toks, _ExprTok(_TK_IDENT, start, src[start:(i - 1)], 0.0))
        elseif c == UInt8('+')
            push!(toks, _ExprTok(_TK_PLUS, start, "+", 0.0)); i += 1
        elseif c == UInt8('-')
            push!(toks, _ExprTok(_TK_MINUS, start, "-", 0.0)); i += 1
        elseif c == UInt8('*')
            push!(toks, _ExprTok(_TK_STAR, start, "*", 0.0)); i += 1
        elseif c == UInt8('/')
            push!(toks, _ExprTok(_TK_SLASH, start, "/", 0.0)); i += 1
        elseif c == UInt8('^')
            push!(toks, _ExprTok(_TK_CARET, start, "^", 0.0)); i += 1
        elseif c == UInt8('(')
            push!(toks, _ExprTok(_TK_LPAREN, start, "(", 0.0)); i += 1
        elseif c == UInt8(')')
            push!(toks, _ExprTok(_TK_RPAREN, start, ")", 0.0)); i += 1
        elseif c == UInt8(',')
            push!(toks, _ExprTok(_TK_COMMA, start, ",", 0.0)); i += 1
        elseif c == UInt8('?')
            push!(toks, _ExprTok(_TK_QUEST, start, "?", 0.0)); i += 1
        elseif c == UInt8(':')
            push!(toks, _ExprTok(_TK_COLON, start, ":", 0.0)); i += 1
        elseif c == UInt8('<')
            if i < n && codeunit(src, i + 1) == UInt8('=')
                push!(toks, _ExprTok(_TK_LE, start, "<=", 0.0)); i += 2
            else
                push!(toks, _ExprTok(_TK_LT, start, "<", 0.0)); i += 1
            end
        elseif c == UInt8('>')
            if i < n && codeunit(src, i + 1) == UInt8('=')
                push!(toks, _ExprTok(_TK_GE, start, ">=", 0.0)); i += 2
            else
                push!(toks, _ExprTok(_TK_GT, start, ">", 0.0)); i += 1
            end
        elseif c == UInt8('=') && i < n && codeunit(src, i + 1) == UInt8('=')
            push!(toks, _ExprTok(_TK_EQ, start, "==", 0.0)); i += 2
        elseif c == UInt8('!')
            if i < n && codeunit(src, i + 1) == UInt8('=')
                push!(toks, _ExprTok(_TK_NE, start, "!=", 0.0)); i += 2
            else
                push!(toks, _ExprTok(_TK_NOT, start, "!", 0.0)); i += 1
            end
        elseif c == UInt8('&') && i < n && codeunit(src, i + 1) == UInt8('&')
            push!(toks, _ExprTok(_TK_AND, start, "&&", 0.0)); i += 2
        elseif c == UInt8('|') && i < n && codeunit(src, i + 1) == UInt8('|')
            push!(toks, _ExprTok(_TK_OR, start, "||", 0.0)); i += 2
        else
            throw(ArgumentError(
                "unexpected character '$(Char(c))' at position $start in expression \"$src\""))
        end
    end
    push!(toks, _ExprTok(_TK_EOF, n + 1, "<eof>", 0.0))
    return toks
end

mutable struct _ExprParser
    src::String
    toks::Vector{_ExprTok}
    pos::Int
    nodes::Vector{_ExprNode}
    uses_t::Bool
    allow_t::Bool
    depth::Int
end

@inline _ep_peek(p::_ExprParser) = p.toks[p.pos]
@inline function _ep_next!(p::_ExprParser)
    tk = p.toks[p.pos]
    p.pos += 1
    return tk
end

function _ep_push!(p::_ExprParser, op::UInt8,
                   a::Int32=Int32(0), b::Int32=Int32(0), c::Int32=Int32(0),
                   val::Float64=0.0)::Int32
    length(p.nodes) < _EXPR_MAX_NODES || throw(ArgumentError(
        "expression exceeds maximum node limit ($_EXPR_MAX_NODES): \"$(p.src)\""))
    push!(p.nodes, _ExprNode(op, a, b, c, val))
    return Int32(length(p.nodes))
end

function _ep_enter!(p::_ExprParser)
    p.depth += 1
    p.depth <= _EXPR_MAX_DEPTH || throw(ArgumentError(
        "expression exceeds maximum nesting depth ($_EXPR_MAX_DEPTH): \"$(p.src)\""))
end
@inline _ep_leave!(p::_ExprParser) = (p.depth -= 1)

function _ep_parse_ternary!(p::_ExprParser)::Int32
    _ep_enter!(p)
    cond = _ep_parse_or!(p)
    if _ep_peek(p).kind == _TK_QUEST
        _ep_next!(p)
        br_t = _ep_parse_ternary!(p)
        tk_col = _ep_peek(p)
        tk_col.kind == _TK_COLON || throw(ArgumentError(
            "expected ':' in ternary expression at position $(tk_col.pos) in \"$(p.src)\""))
        _ep_next!(p)
        br_f = _ep_parse_ternary!(p)
        cond = _ep_push!(p, _OP_TERN, cond, br_t, br_f)
    end
    _ep_leave!(p)
    return cond
end

function _ep_parse_or!(p::_ExprParser)::Int32
    lhs = _ep_parse_and!(p)
    while _ep_peek(p).kind == _TK_OR
        _ep_next!(p)
        rhs = _ep_parse_and!(p)
        lhs = _ep_push!(p, _OP_OR, lhs, rhs)
    end
    return lhs
end

function _ep_parse_and!(p::_ExprParser)::Int32
    lhs = _ep_parse_eq!(p)
    while _ep_peek(p).kind == _TK_AND
        _ep_next!(p)
        rhs = _ep_parse_eq!(p)
        lhs = _ep_push!(p, _OP_AND, lhs, rhs)
    end
    return lhs
end

function _ep_parse_eq!(p::_ExprParser)::Int32
    lhs = _ep_parse_rel!(p)
    while true
        k = _ep_peek(p).kind
        if k == _TK_EQ || k == _TK_NE
            _ep_next!(p)
            rhs = _ep_parse_rel!(p)
            lhs = _ep_push!(p, k == _TK_EQ ? _OP_EQ : _OP_NE, lhs, rhs)
        else
            return lhs
        end
    end
end

function _ep_parse_rel!(p::_ExprParser)::Int32
    lhs = _ep_parse_add!(p)
    k = _ep_peek(p).kind
    if !(k == _TK_LT || k == _TK_LE || k == _TK_GT || k == _TK_GE)
        return lhs
    end
    _ep_next!(p)
    rhs = _ep_parse_add!(p)
    op1 = k == _TK_LT ? _OP_LT : (k == _TK_LE ? _OP_LE : (k == _TK_GT ? _OP_GT : _OP_GE))
    k2 = _ep_peek(p).kind
    if !(k2 == _TK_LT || k2 == _TK_LE || k2 == _TK_GT || k2 == _TK_GE)
        return _ep_push!(p, op1, lhs, rhs)
    end
    # Linearize chained comparisons (`e0 < e1 < e2 ...`) into an allocation-free
    # linked chain (`_OP_CHAIN_HEAD` -> `_OP_CHAIN_STEP`) so every shared operand
    # is evaluated at most once in O(N) time instead of O(2^d) DAG expansion (`V6-P2-09`).
    exprs = Int32[lhs, rhs]
    ops = UInt8[op1]
    while true
        kn = _ep_peek(p).kind
        if kn == _TK_LT || kn == _TK_LE || kn == _TK_GT || kn == _TK_GE
            _ep_next!(p)
            push!(exprs, _ep_parse_add!(p))
            push!(ops, kn == _TK_LT ? _OP_LT :
                       (kn == _TK_LE ? _OP_LE : (kn == _TK_GT ? _OP_GT : _OP_GE)))
        else
            break
        end
    end
    m = length(exprs)
    next_idx = _ep_push!(p, _OP_CHAIN_STEP, exprs[m], Int32(0), Int32(0))
    for i in (m - 1):-1:2
        next_idx = _ep_push!(p, _OP_CHAIN_STEP, exprs[i], next_idx, Int32(ops[i]))
    end
    return _ep_push!(p, _OP_CHAIN_HEAD, exprs[1], next_idx, Int32(ops[1]))
end

function _ep_parse_add!(p::_ExprParser)::Int32
    lhs = _ep_parse_mul!(p)
    while true
        k = _ep_peek(p).kind
        if k == _TK_PLUS || k == _TK_MINUS
            _ep_next!(p)
            rhs = _ep_parse_mul!(p)
            lhs = _ep_push!(p, k == _TK_PLUS ? _OP_ADD : _OP_SUB, lhs, rhs)
        else
            return lhs
        end
    end
end

function _ep_parse_mul!(p::_ExprParser)::Int32
    lhs = _ep_parse_unary!(p)
    while true
        k = _ep_peek(p).kind
        if k == _TK_STAR || k == _TK_SLASH
            _ep_next!(p)
            rhs = _ep_parse_unary!(p)
            lhs = _ep_push!(p, k == _TK_STAR ? _OP_MUL : _OP_DIV, lhs, rhs)
        else
            return lhs
        end
    end
end

function _ep_parse_unary!(p::_ExprParser)::Int32
    k = _ep_peek(p).kind
    if k == _TK_PLUS || k == _TK_MINUS || k == _TK_NOT
        _ep_enter!(p)
        _ep_next!(p)
        arg = _ep_parse_unary!(p)
        _ep_leave!(p)
        k == _TK_PLUS && return arg
        return _ep_push!(p, k == _TK_MINUS ? _OP_NEG : _OP_NOT, arg)
    end
    return _ep_parse_power!(p)
end

function _ep_parse_power!(p::_ExprParser)::Int32
    base = _ep_parse_primary!(p)
    if _ep_peek(p).kind == _TK_CARET
        _ep_enter!(p)
        _ep_next!(p)
        ex = _ep_parse_unary!(p)
        _ep_leave!(p)
        return _ep_push!(p, _OP_POW, base, ex)
    end
    return base
end

const _EXPR_UNARY_FUNCS = Dict{String,UInt8}(
    "sin" => _OP_SIN, "cos" => _OP_COS, "tan" => _OP_TAN,
    "asin" => _OP_ASIN, "acos" => _OP_ACOS, "atan" => _OP_ATAN,
    "sinh" => _OP_SINH, "cosh" => _OP_COSH, "tanh" => _OP_TANH,
    "exp" => _OP_EXP, "log" => _OP_LOG, "log10" => _OP_LOG10,
    "sqrt" => _OP_SQRT, "cbrt" => _OP_CBRT, "abs" => _OP_ABS,
    "sign" => _OP_SIGN, "floor" => _OP_FLOOR, "ceil" => _OP_CEIL,
    "erf" => _OP_ERF, "erfc" => _OP_ERFC, "heaviside" => _OP_HEAVISIDE,
)

const _EXPR_BINARY_FUNCS = Dict{String,UInt8}(
    "atan2" => _OP_ATAN2, "hypot" => _OP_HYPOT,
    "min" => _OP_MIN, "max" => _OP_MAX, "pow" => _OP_POW,
    "mod" => _OP_MOD, "step" => _OP_STEP,
)

function _ep_parse_call!(p::_ExprParser, name::String, pos::Int)::Int32
    _ep_next!(p)
    args = Int32[]
    if _ep_peek(p).kind != _TK_RPAREN
        while true
            push!(args, _ep_parse_ternary!(p))
            if _ep_peek(p).kind == _TK_COMMA
                _ep_next!(p)
            else
                break
            end
        end
    end
    tk_end = _ep_peek(p)
    tk_end.kind == _TK_RPAREN || throw(ArgumentError(
        "expected ')' closing call to $name at position $(tk_end.pos) in \"$(p.src)\""))
    _ep_next!(p)
    nargs = length(args)
    if name == "atan" && nargs == 2
        return _ep_push!(p, _OP_ATAN2, args[1], args[2])
    elseif haskey(_EXPR_UNARY_FUNCS, name)
        nargs == 1 || throw(ArgumentError(
            "function \"$name\" at position $pos expects 1 argument (got $nargs) in \"$(p.src)\""))
        return _ep_push!(p, _EXPR_UNARY_FUNCS[name], args[1])
    elseif haskey(_EXPR_BINARY_FUNCS, name)
        nargs == 2 || throw(ArgumentError(
            "function \"$name\" at position $pos expects 2 arguments (got $nargs) in \"$(p.src)\""))
        return _ep_push!(p, _EXPR_BINARY_FUNCS[name], args[1], args[2])
    elseif name == "clamp"
        nargs == 3 || throw(ArgumentError(
            "function \"clamp\" at position $pos expects 3 arguments (got $nargs) in \"$(p.src)\""))
        return _ep_push!(p, _OP_CLAMP, args[1], args[2], args[3])
    elseif name == "smoothstep"
        nargs == 3 || throw(ArgumentError(
            "function \"smoothstep\" at position $pos expects 3 arguments (got $nargs) in \"$(p.src)\""))
        return _ep_push!(p, _OP_SMOOTHSTEP, args[1], args[2], args[3])
    elseif name == "ifelse"
        nargs == 3 || throw(ArgumentError(
            "function \"ifelse\" at position $pos expects 3 arguments (got $nargs) in \"$(p.src)\""))
        return _ep_push!(p, _OP_TERN, args[1], args[2], args[3])
    else
        throw(ArgumentError(
            "unknown function \"$name\" at position $pos in expression \"$(p.src)\""))
    end
end

function _ep_parse_primary!(p::_ExprParser)::Int32
    tk = _ep_peek(p)
    if tk.kind == _TK_NUM
        _ep_next!(p)
        return _ep_push!(p, _OP_CONST, Int32(0), Int32(0), Int32(0), tk.num)
    elseif tk.kind == _TK_LPAREN
        _ep_next!(p)
        inner = _ep_parse_ternary!(p)
        tk_r = _ep_peek(p)
        tk_r.kind == _TK_RPAREN || throw(ArgumentError(
            "missing closing ')' at position $(tk_r.pos) in expression \"$(p.src)\""))
        _ep_next!(p)
        return inner
    elseif tk.kind == _TK_IDENT
        _ep_next!(p)
        if _ep_peek(p).kind == _TK_LPAREN
            return _ep_parse_call!(p, tk.text, tk.pos)
        end
        nm = tk.text
        if nm == "x"
            return _ep_push!(p, _OP_X)
        elseif nm == "y" || nm == "z"
            return _ep_push!(p, _OP_Y)
        elseif nm == "t"
            p.allow_t || throw(ArgumentError(
                "time variable \"t\" is not allowed in 2-argument expression \"$(p.src)\""))
            p.uses_t = true
            return _ep_push!(p, _OP_T)
        elseif nm == "pi"
            return _ep_push!(p, _OP_CONST, Int32(0), Int32(0), Int32(0), Float64(pi))
        elseif nm == "e"
            return _ep_push!(p, _OP_CONST, Int32(0), Int32(0), Int32(0), Float64(MathConstants.e))
        elseif nm == "inf" || nm == "Inf"
            return _ep_push!(p, _OP_CONST, Int32(0), Int32(0), Int32(0), Inf)
        elseif nm == "true"
            return _ep_push!(p, _OP_CONST, Int32(0), Int32(0), Int32(0), 1.0)
        elseif nm == "false"
            return _ep_push!(p, _OP_CONST, Int32(0), Int32(0), Int32(0), 0.0)
        else
            throw(ArgumentError(
                "unknown identifier \"$nm\" at position $(tk.pos) in expression \"$(p.src)\" " *
                "(allowed variables: x, y, z" * (p.allow_t ? ", t" : "") * "; constants: pi, e, inf, true, false)"))
        end
    else
        throw(ArgumentError(
            "unexpected token \"$(tk.text)\" at position $(tk.pos) in expression \"$(p.src)\""))
    end
end

"""
    parse_math_expr(src::AbstractString; vars=:auto) -> Union{MathExpr2,MathExpr3}

Compile a safe, zero-dependency mathematical expression string into a callable
[`MathExpr2`](@ref) (`(x, y) -> Float64`) or [`MathExpr3`](@ref)
(`(x, y, t) -> Float64`) without invoking `Meta.parse` or `eval`.

- `vars = :auto` (default): returns [`MathExpr3`](@ref) when `t` appears in
  `src`, and [`MathExpr2`](@ref) otherwise.
- `vars = :xy`: requires a time-independent expression (rejects `t`) and always
  returns [`MathExpr2`](@ref).
- `vars = :xyt`: always returns [`MathExpr3`](@ref).

Supported variables: `x`, `y` (alias `z`), and `t`.
Supported constants: `pi`, `e`, `inf`, `true`, `false`.
Supported operators: `+`, `-`, `*`, `/`, `^`, unary `+`/`-`/`!`, comparisons
`<`, `<=`, `>`, `>=`, `==`, `!=`, logical `&&`, `||`, ternary `cond ? a : b`.
Supported functions: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`,
`sinh`, `cosh`, `tanh`, `exp`, `log`, `log10`, `sqrt`, `cbrt`, `abs`, `sign`,
`floor`, `ceil`, `erf`, `erfc`, `heaviside`, `hypot`, `min`, `max`, `pow`,
`mod`, `step`, `clamp`, `smoothstep`, `ifelse`.
"""
function parse_math_expr(src::AbstractString; vars::Symbol=:auto)
    vars in (:auto, :xy, :xyt) || throw(ArgumentError(
        "parse_math_expr: vars must be :auto, :xy, or :xyt (got :$vars)"))
    s = String(strip(String(src)))
    isempty(s) && throw(ArgumentError("parse_math_expr: expression string cannot be empty"))
    ncodeunits(s) <= _EXPR_MAX_LEN || throw(ArgumentError(
        "parse_math_expr: expression exceeds maximum length ($_EXPR_MAX_LEN bytes)"))
    toks = _expr_tokenize(s)
    allow_t = (vars !== :xy)
    p = _ExprParser(s, toks, 1, _ExprNode[], false, allow_t, 0)
    root = _ep_parse_ternary!(p)
    tk_end = _ep_peek(p)
    tk_end.kind == _TK_EOF || throw(ArgumentError(
        "unexpected trailing token \"$(tk_end.text)\" at position $(tk_end.pos) in expression \"$s\""))
    if vars === :xyt || (vars === :auto && p.uses_t)
        return MathExpr3(s, p.nodes, root)
    end
    return MathExpr2(s, p.nodes, root)
end

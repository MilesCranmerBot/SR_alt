module EvaluateInverseModule

using DynamicExpressions:
    OperatorEnum, AbstractExpressionNode, eval_tree_array, get_child, preserve_sharing

using ..InverseFunctionsModule: approx_inverse

# Helper struct for returning results
struct ResultOk{T}
    x::T
    ok::Bool
end

is_bad_array(x) = any(isnan, x) || any(isinf, x)

"""
Inverse the tree evaluation at some `node_to_invert_at` in the `tree`,
given some output of the `tree`, `y` and feature values `X`.

For example, inverting `y = cos(x) * 2.1` with `x` as
`node_to_invert_at` would return an evaluation of the
tree `acos(y / 2.1)`.

!!! warning
    This API supports an experimental mutation and will change in minor version
    increments.
"""
function eval_inverse_tree_array(
    tree::N,
    X::AbstractMatrix{T},
    operators::OperatorEnum,
    node_to_invert_at::N,
    y::AbstractVector{T};
    eval_kws...,
) where {T,D,N<:AbstractExpressionNode{T,D}}
    if preserve_sharing(tree)
        throw(
            ArgumentError(
                "eval_inverse_tree_array does not currently support shared-node expressions.",
            ),
        )
    end
    result = _eval_inverse_tree_array(
        tree, X, operators, node_to_invert_at, copy(y), (; eval_kws...)
    )
    return (result.x, result.ok && !is_bad_array(result.x))
end

@generated function _eval_inverse_tree_array(
    tree::N,
    X::AbstractMatrix{T},
    operators::O,
    node_to_invert_at::N,
    y::Y,
    eval_kws::NamedTuple,
)::ResultOk{
    Y
} where {T,D,N<:AbstractExpressionNode{T,D},O<:OperatorEnum,Y<:AbstractVector{T}}
    op_type = O.parameters[1]
    nops_by_degree = ntuple(d -> length(op_type.parameters[d].parameters), D)
    no_matching_degree = :(throw(
        ArgumentError(
            "eval_inverse_tree_array cannot invert node degree $(tree.degree) with the configured operators.",
        ),
    ))
    degree_dispatch = no_matching_degree
    for degree in D:-1:1
        nops = nops_by_degree[degree]
        no_matching_op = :(throw(
            ArgumentError(
                "eval_inverse_tree_array cannot invert node degree $(tree.degree) with the configured operators.",
            ),
        ))
        op_dispatch = no_matching_op
        for op_idx in nops:-1:1
            op_dispatch = :(
                if tree.op == $op_idx
                    let op = operators.ops[$degree][$op_idx]
                        return dispatch_degn(
                            tree,
                            X,
                            Val($degree),
                            op,
                            operators,
                            node_to_invert_at,
                            y,
                            eval_kws,
                        )
                    end
                else
                    $op_dispatch
                end
            )
        end
        degree_dispatch = :(
            if degree == $degree
                $op_dispatch
            else
                $degree_dispatch
            end
        )
    end

    return quote
        tree === node_to_invert_at && return ResultOk(y, true)
        tree.degree == 0 && return ResultOk(y, false)

        degree = Int(tree.degree)
        $degree_dispatch
    end
end

function dispatch_degn(
    tree::N,
    X::AbstractMatrix{T},
    ::Val{degree},
    op::F,
    operators::OperatorEnum,
    node_to_invert_at::N,
    y::Y,
    eval_kws::NamedTuple,
)::ResultOk{Y} where {degree,F,T,D,N<:AbstractExpressionNode{T,D},Y<:AbstractVector{T}}
    child_to_invert = findfirst(
        i -> any(Base.Fix1(===, node_to_invert_at), get_child(tree, i)), 1:degree
    )
    child_to_invert === nothing && return ResultOk(y, false)

    fixed_values = Vector{AbstractVector{T}}(undef, degree)
    for i in 1:degree
        i == child_to_invert && continue
        result, complete = eval_tree_array(get_child(tree, i), X, operators; eval_kws...)
        !complete && return ResultOk(y, false)
        fixed_values[i] = result
    end

    complete_inv = degn_invert!(y, fixed_values, op, Val(degree), Val(child_to_invert))
    (!complete_inv || is_bad_array(y)) && return ResultOk(y, false)
    return _eval_inverse_tree_array(
        get_child(tree, child_to_invert), X, operators, node_to_invert_at, y, eval_kws
    )
end

function degn_invert!(
    y::Y,
    fixed_values::Vector{<:AbstractVector{T}},
    op::F,
    ::Val{degree},
    ::Val{child_to_invert},
)::Bool where {T,Y<:AbstractVector{T},F,degree,child_to_invert}
    @inbounds for i in eachindex(y)
        args = ntuple(j -> j == child_to_invert ? y[i] : fixed_values[j][i], Val(degree))
        op_inv = approx_inverse(op, Val(child_to_invert), args)
        op_inv === nothing && return false
        y[i] = op_inv(y[i])
    end
    return true
end

end

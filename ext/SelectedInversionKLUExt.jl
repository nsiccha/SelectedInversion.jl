module SelectedInversionKLUExt

# Selected inversion from KLU factorizations. KLU factors a square matrix as
# `L * U + F == Diagonal(1 ./ Rs) * A[p, q]`: block triangular form with block
# diagonal `L` and `U`, the strictly block-upper part in `F`, and row scale
# factors `Rs` that divide the rows in permuted order. `_set_factors!` turns this
# into the `(R A)[P, Q] = L U` layout the LU selected inversion works on.

using SelectedInversion
using SelectedInversion: LUSelInvWorkspace, _check_lu_factorization,
    _lu_workspace, _selinv_lu, _selinv_lu!, _selinv_lu_diag, _set_factors!
using KLU
using SparseArrays

const _KLUFactorization = KLU.AbstractKLUFactorization

SelectedInversion._lu_types(::_KLUFactorization{Tv, Ti}) where {Tv, Ti} = (Tv, Ti)
SelectedInversion.LUSelInvWorkspace(K::_KLUFactorization, B::SparseMatrixCSC) = _lu_workspace(K, B)

SelectedInversion.selinv(K::_KLUFactorization, B::SparseMatrixCSC) = _selinv_lu(K, B)

SelectedInversion.selinv!(dest::SparseMatrixCSC, ws::LUSelInvWorkspace, K::_KLUFactorization) =
    _selinv_lu!(dest, ws, K)

SelectedInversion.selinv_diag(K::_KLUFactorization; depermute = true) =
    _selinv_lu_diag(K, depermute)

# KLU.jl releases after 0.6.0 serialize calls on one factorization with
# `lock(K)`; hold it across all reads so that they see one factorization.
function _with_factor_lock(f, K::_KLUFactorization)
    hasmethod(lock, Tuple{typeof(K)}) || return f()
    lock(K)
    try
        return f()
    finally
        unlock(K)
    end
end

# The inverse of a block upper triangular matrix has the same diagonal
# blocks as the inverse with the coupling removed, and zeros below them.
# Its rows follow q, its columns p. Even a diagonal request in the original
# numbering can therefore require the coupling.
function _block_requests(ws, p, q, R, coupled)
    length(R) <= 2 && return nothing
    row_block = similar(q)
    for b in 1:(length(R) - 1), k in R[b]:(R[b + 1] - 1)
        row_block[q[k]] = b
    end
    zero_requests = falses(length(ws.B_rowval))
    for b in 1:(length(R) - 1), k in R[b]:(R[b + 1] - 1)
        col = p[k]
        for t in ws.B_colptr[col]:(ws.B_colptr[col + 1] - 1)
            row = row_block[ws.B_rowval[t]]
            coupled && row < b && return nothing
            zero_requests[t] = row != b
        end
    end
    return zero_requests
end

function SelectedInversion._read_lu!(ws::LUSelInvWorkspace, K::_KLUFactorization)
    return _with_factor_lock(K) do
        _check_lu_factorization(K)
        p, q = K.p, K.q
        coupled = !iszero(K.nzoff)
        # With a coupling we must classify before choosing the upper factor.
        # Otherwise defer copying the block boundaries until preparation.
        zero_requests = coupled ? _block_requests(ws, p, q, K.R, true) : nothing
        F = coupled && isnothing(zero_requests) ? K.F : nothing
        _set_factors!(ws.factors, K.L, K.U, F, p, q, K.Rs)
        changed = !SelectedInversion._factor_structure_matches(ws)
        if changed && !coupled && K.nblocks > 1
            zero_requests = _block_requests(ws, p, q, K.R, false)
        end
        return changed, zero_requests
    end
end

end

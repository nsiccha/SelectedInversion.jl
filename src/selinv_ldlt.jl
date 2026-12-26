# Selected inversion for LDLt factorizations

"""
    selinv(F::LDLt; depermute=false) -> @NamedTuple{Z::AbstractMatrix, p::Vector{Int64}}

Compute the selected inverse based on Julia's built-in LDL^T factorization.

This method converts the LDL^T factorization to LL^T format by copying the L factor
and setting the diagonal to 1/D[k,k], then uses the existing simplicial selected 
inversion algorithm.

# Arguments
- `F::LDLt`: Built-in Julia LDL^T factorization (e.g., from `ldlt(A)` on SymTridiagonal)

# Keyword arguments
- `depermute::Bool`: Whether to depermute the selected inverse or not.

# Returns
A named tuple `Zp`.
`Zp.Z` is the selected inverse, and `Zp.p` is the permutation vector.
"""
function selinv(F::LDLt; depermute = false)
    # Convert LDL^T to LL^T format for existing algorithm
    # Copy L factor as sparse matrix and modify diagonal to be 1/D[k,k]
    Z = sparse(F.L)

    for k in axes(Z, 2)
        Z[k, k] = 1 / F.D[k, k]
    end

    # Use existing simplicial algorithm
    _selinv_simplicial_Z!(Z)

    # No permutation for basic LDLt (identity permutation)
    p = collect(1:size(Z, 1))

    if depermute
        return (Z = Symmetric(Z, :L), p = p)
    else
        return (Z = Symmetric(Z, :L), p = p)
    end
end

"""
    selinv_diag(F::LDLt{T, SymTridiagonal{T, Vector{T}}}; depermute=true) -> Vector{Float64}

Optimized diagonal computation for LDLt factorizations of SymTridiagonal matrices.
Leverages precomputed D and L factors to skip the forward pass entirely.
Throws `ZeroPivotException` if the last pivot is zero, that is, if the matrix is
singular: `ldlt` itself only rejects earlier zero pivots.

# Arguments
- `F::LDLt`: LDLt factorization of a SymTridiagonal matrix

# Keyword arguments  
- `depermute::Bool`: Whether to depermute the diagonal or not. Default is `true`.

# Returns
A vector containing the diagonal entries of the selected inverse.
"""
function selinv_diag(F::LDLt{T, SymTridiagonal{T, Vector{T}}}; depermute = true) where {T}
    # The factors are precomputed, so no forward pass is needed.
    return _tridiagonal_inverse_diag(i -> F.L[i + 1, i], diag(F.D))
end

# Diagonal of inv(L * Diagonal(D) * L') for unit lower bidiagonal L with
# subdiagonal entries l(i) = L[i + 1, i]: the backward pass (Kalman
# smoother-like) shared by the matrix and factorization methods. An unpivoted
# factorization stops at a zero pivot before the last one, so only the last
# pivot can still be zero here.
function _tridiagonal_inverse_diag(l, D::AbstractVector)
    inv_diag = similar(D)
    n = length(D)
    n == 0 && return inv_diag
    iszero(D[n]) && throw(ZeroPivotException(n))
    inv_diag[n] = 1 / D[n]
    @inbounds for i in (n - 1):-1:1
        l_elem = l(i)
        inv_diag[i] = 1 / D[i] + l_elem * (l_elem * inv_diag[i + 1])
    end
    return inv_diag
end

"""
    selinv_diag(A::SymTridiagonal; depermute=true) -> Vector{Float64}

Compute the diagonal of the selected inverse of a symmetric tridiagonal matrix.

This method uses a specialized Kalman smoother-inspired algorithm that is much faster
than the general approach, achieving O(n) time complexity with only two passes through
the data and minimal allocations.

# Arguments
- `A::SymTridiagonal`: The symmetric tridiagonal matrix

# Keyword arguments
- `depermute::Bool`: Whether to depermute the diagonal or not. Default is `true`.
                     For SymTridiagonal matrices, no permutation is applied, so this
                     parameter has no effect but is kept for interface consistency.

# Returns
A vector containing the diagonal entries of the selected inverse.
"""
function selinv_diag(A::SymTridiagonal; depermute = true)
    n = size(A, 1)
    d = A.dv  # diagonal elements
    e = A.ev  # off-diagonal elements

    # Forward pass: compute modified diagonal elements (Kalman filter-like)
    # This corresponds to computing the diagonal of the Cholesky factor
    mod_diag = similar(d, typeof(inv(one(eltype(d)))))
    n == 0 && return mod_diag
    mod_diag[1] = d[1]

    @inbounds for i in 2:n
        iszero(mod_diag[i - 1]) && throw(ZeroPivotException(i - 1))
        mod_diag[i] = d[i] - (e[i - 1] / mod_diag[i - 1]) * e[i - 1]
    end

    return _tridiagonal_inverse_diag(i -> e[i] / mod_diag[i], mod_diag)
end

"""
    selinv(A::SymTridiagonal; depermute=false) -> @NamedTuple{Z::AbstractMatrix, p::Vector{Int64}}

Compute the selected inverse of a symmetric tridiagonal matrix.

This method leverages Julia's efficient built-in `ldlt` factorization for `SymTridiagonal` 
matrices, which has a specialized fast implementation for tridiagonal structures.

# Arguments
- `A::SymTridiagonal`: The symmetric tridiagonal matrix

# Keyword arguments
- `depermute::Bool`: Whether to depermute the selected inverse or not.

# Returns
A named tuple `Zp`.
`Zp.Z` is the selected inverse, and `Zp.p` is the permutation vector.
"""
selinv(A::SymTridiagonal; depermute = false) = selinv(ldlt(A); depermute = depermute)

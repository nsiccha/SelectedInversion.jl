using SelectedInversion
using LinearAlgebra, SparseArrays

# Largest deviation of `Z` (a sparse result) from the dense reference `E` on
# Z's stored entries, relative to the largest entry of `E`.
function lu_relerr(Z::SparseMatrixCSC, E::AbstractMatrix)
    i, j, v = findnz(Z)
    err = maximum(t -> abs(v[t] - E[i[t], j[t]]), eachindex(v); init = 0.0)
    return err / max(1.0, maximum(abs, E))
end

pattern_of(A) = SparseMatrixCSC(size(A)..., copy(A.colptr), copy(rowvals(A)), ones(Bool, nnz(A)))
full_pattern(n) = sparse(ones(Bool, n, n))

# Rotated augmented system whose Schur complement is D + B' W B; its local
# pivots can be zero or indefinite even when the Schur complement is positive
# definite.
function augmented(D, B, W)
    r = size(B, 1)
    E = spdiagm(0 => ones(r))
    C = B / sqrt(2)
    return [D C' C'; C E + W / 2 -W / 2; C -W / 2 -E + W / 2]
end

# Arrow system with a zero first prior curvature (as in the consumer's gate).
function arrow_augmented(n)
    D = spdiagm(0 => [0.0; ones(n - 1)])
    B = sparse(fill(1, n), 1:n, [1.0; fill(0.01, n - 1)], 1, n)
    return augmented(D, B, sparse([1.0;;]))
end

# tr(K * Z) from Z stored at the pattern of transpose(K).
trace_product(K, Z) = sum(nonzeros(K .* copy(transpose(Z))))

# Number of entries of X the workspace computes, the diagonal included.
closure_size(ws::LUSelInvWorkspace) = length(ws.X_val)

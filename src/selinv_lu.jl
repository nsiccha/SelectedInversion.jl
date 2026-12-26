# Selected inversion from a pivoted sparse LU factorization (UMFPACK, or KLU
# through the `SelectedInversionKLUExt` extension).
#
# The factors are read as `(R A)[P, Q] = L U` (see `lu_factors.jl`), with a row
# scaling `R`, independent row and column permutations `P` and `Q`, `L` unit
# lower and `U` upper triangular; KLU's block triangular form is folded into `U`
# when the request needs it. With `M = (R A)[P, Q]` and `X = M⁻¹`,
#
#     A⁻¹[Q[j], P[i]] = X[j, i] * r[P[i]],
#
# where `r` denotes the row multipliers (applied as division when a reciprocal
# would overflow). `X` follows from `X L = U⁻¹` and
# `U X = L⁻¹` (scalar form of Algorithm 1 in Jacquelin, Lin & Yang, 2018,
# https://arxiv.org/abs/1708.04539), processing k = n, …, 1:
#
#     X[r, k] = -Σ_{i ∈ C(k)} X[r, i] L[i, k]             (r > k)
#     X[k, c] = -Σ_{j ∈ R(k)} U[k, j] X[j, c] / U[k, k]   (c > k)
#     X[k, k] = (1 - Σ_{j ∈ R(k)} U[k, j] X[j, k]) / U[k, k]
#
# with C(k) the stored rows of column k of L and R(k) the stored columns of row k
# of U (both strictly off the diagonal).
#
# Which entries of X are computed is decided symbolically. Starting from the
# requested entries and all diagonal entries, the set N is closed under the
# dependencies of the recurrences:
#
#   (a) (r, k) ∈ N, i ∈ C(k)      ⇒ (r, i) ∈ N
#   (b) (k, c) ∈ N, j ∈ R(k)      ⇒ (j, c) ∈ N
#   (d) (k, k) ∈ N, j ∈ R(k)      ⇒ (j, k) ∈ N
#
# Without numerical cancellation, the closure of the transposed pattern of `M`
# is the transposed pattern of `L + U`, the usual selected inverse. UMFPACK drops
# entries of `L` and `U` that cancel to exactly zero, so the closure is computed
# from the stored factors instead of assumed; it also covers requested entries
# outside the transposed pattern of `L + U` (for example the pattern of `A`
# itself when `A` is unsymmetric). The closure costs as many set operations as
# the numeric recurrence has multiply-adds.

export LUSelInvWorkspace, selinv!

# Pattern of a strict triangle. Segment k holds the sorted indices greater than
# k: the rows of column k of a lower triangle, or the columns of row k of an
# upper triangle. In this form the recurrences and closure rules for the two
# triangles of X are mirror images, so one routine serves both.
struct _StrictTriangle
    ptr::Vector{Int}
    idx::Vector{Int}
end

_StrictTriangle() = _StrictTriangle(Int[], Int[])

@inline _segment(T::_StrictTriangle, k) = @inbounds T.ptr[k]:(T.ptr[k + 1] - 1)

# Strict triangle of L or U; src[t] indexes the native storage of its values.
struct _FactorTriangle{Tv}
    pattern::_StrictTriangle
    src::Vector{Int}
    val::Vector{Tv}
end

_FactorTriangle{Tv}() where {Tv} = _FactorTriangle{Tv}(_StrictTriangle(), Int[], Tv[])

"""
    LUSelInvWorkspace(F, B::SparseMatrixCSC)

Workspace for computing the entries of `A⁻¹` at the stored positions of `B` from
a sparse LU factorization `F` of a square matrix `A`: `F = lu(A)` (UMFPACK), or
`F = klu(A)` (KLU, after `using KLU`).

The constructor prepares the symbolic structure for the pivot sequence and factor
pattern of `F` and the pattern of `B`. Pass the workspace to
[`selinv!(dest, ws, F)`](@ref selinv!)
to compute the values, including after refactorizing `F` (`lu!` or `klu!`).

Every stored entry of `B` is a requested position, including explicitly stored
zeros; the values of `B` are ignored. `B` uses the original row and column
numbering of `A`. The workspace takes its value and index types from `F`.
The request may use other types, for example a Boolean pattern with 32-bit
indices for a complex factorization with 64-bit indices.

A workspace is not safe for concurrent use. Give each task or thread its own
workspace.
"""
mutable struct LUSelInvWorkspace{Tv, Ti}
    const n::Int
    const factors::_LUFactors{Tv, Ti}
    # Copy of the `_factor_structure` the symbolic data below belongs to; its
    # first array is empty while there is none.
    const prepared::NTuple{6, Vector{Ti}}
    const L::_FactorTriangle{Tv}
    const U::_FactorTriangle{Tv}
    const U_diag_src::Vector{Int}
    # Computed entries of X. Values are stored in `X_val` as
    # [lower; upper; diagonal].
    const lo::_StrictTriangle
    const up::_StrictTriangle
    const X_val::Vector{Tv}
    # Requested pattern (original numbering) and, per stored entry, its source
    # in X_val. A zero source denotes a known structural zero.
    const B_colptr::Vector{Int}
    const B_rowval::Vector{Int}
    const B_src::Vector{Int}
    preparations::Int
end

Base.size(ws::LUSelInvWorkspace) = (ws.n, ws.n)

_lu_types(::_UmfpackLU{Tv, Ti}) where {Tv, Ti} = (Tv, Ti)
LUSelInvWorkspace(F::_UmfpackLU, B::SparseMatrixCSC) = _lu_workspace(F, B)

function _lu_workspace(F::Factorization, B::SparseMatrixCSC)
    Tv, Ti = _lu_types(F)
    n = size(F, 1)
    size(B) == size(F) || throw(
        DimensionMismatch("requested pattern has size $(size(B)), factorization has size $(size(F))"),
    )
    ws = LUSelInvWorkspace{Tv, Ti}(
        n, _LUFactors{Tv, Ti}(), ntuple(_ -> Ti[], 6),
        _FactorTriangle{Tv}(), _FactorTriangle{Tv}(), Int[],
        _StrictTriangle(), _StrictTriangle(), Tv[],
        Vector{Int}(SparseArrays.getcolptr(B)), Vector{Int}(rowvals(B)), Int[],
        0,
    )
    return _refresh_lu!(ws, F)
end

# On reuse, equal effective patterns and permutations preserve every structural
# zero, even when the new factors come from a different solver.
function _refresh_lu!(ws, F)
    changed, zero_requests = _read_lu!(ws, F)
    changed && _prepare!(ws, zero_requests)
    return ws
end

# Each reader reports whether symbolic preparation is needed and which
# requests, if any, are zero by block structure.
function _read_lu!(ws::LUSelInvWorkspace, F::_UmfpackLU)
    _read_factors!(ws.factors, F)
    return !_factor_structure_matches(ws), nothing
end

"""
    selinv(F::SparseArrays.UMFPACK.UmfpackLU, B::SparseMatrixCSC) -> SparseMatrixCSC
    selinv(F::KLU.KLUFactorization, B::SparseMatrixCSC) -> SparseMatrixCSC

Compute the entries of `A⁻¹` at the stored positions of `B`, where `F` is a
sparse LU factorization of a square, nonsingular matrix `A`: `F = lu(A)`
(UMFPACK), or `F = klu(A)` (KLU, available after `using KLU`).

The result has exactly the sparsity pattern of `B` (including explicitly stored
zeros of `B`, whose values are ignored) and is indexed like `A`: entry `(i, j)`
of the result is `inv(A)[i, j]`. The factorization's row scaling and its
independent row and column permutations are undone internally, as is KLU's
block triangular form. `A` may be unsymmetric or indefinite, have zeros on its
diagonal, and be real or complex.

Only the entries of `A⁻¹` needed to obtain the requested ones are computed, using
the sparse factors: no dense inverse is formed and no solve is performed per
requested entry. The entries needed are the closure of the requested pattern
under the selected-inversion recurrences. KLU can omit the coupling between
diagonal blocks if no request is strictly above the block diagonal in the
permuted inverse. Even an original diagonal entry can require that coupling
when the row and column permutations differ.

To repeat the computation for refactorizations of matrices with the same
pattern, prepare an [`LUSelInvWorkspace`](@ref) once and call
[`selinv!`](@ref).

# Example
```julia
F = lu(A)
Z = selinv(F, A)           # inv(A) at the pattern of A
Z = selinv(F, sparse(A'))  # inv(A) at the pattern of A', as in tr(inv(A) * dA)
```
"""
selinv(F::_UmfpackLU, B::SparseMatrixCSC) = _selinv_lu(F, B)

function _selinv_lu(F::Factorization, B::SparseMatrixCSC)
    ws = LUSelInvWorkspace(F, B)
    _selinv_lu_numeric!(ws)
    dest = SparseMatrixCSC(
        size(B, 1), size(B, 2), copy(ws.B_colptr), copy(ws.B_rowval),
        Vector{eltype(ws.X_val)}(undef, length(ws.B_rowval)),
    )
    return _selinv_lu_extract!(dest, ws)
end

"""
    selinv!(dest::SparseMatrixCSC, ws::LUSelInvWorkspace, F) -> dest

Overwrite the stored values of `dest` with the entries of `inv(A)` at the
requested pattern of `ws`, where `F` is a sparse LU factorization of `A`
(`lu(A)`, or `klu(A)` after `using KLU`). `dest` must have the requested
pattern (same `colptr` and `rowval`), for example `similar(B, eltype(F))` for
the `B` passed to [`LUSelInvWorkspace`](@ref).

`F` may come from either solver, including after `lu!` or `klu!`. Its size,
value type and index type must match those of the original factorization.
A value or index type mismatch raises `ArgumentError` before modifying `dest`
or `ws`. Construct a new workspace to change either factor type.

`selinv!` compares the pivot sequence and factor pattern of `F` with those `ws`
was prepared for. When they agree, only the numeric phase runs; for UMFPACK the
only memory allocated is the temporary `O(n)` workspace UMFPACK uses while
handing out its factors, while reading KLU's factors allocates copies of them.
When they differ, `ws` is prepared again for `F` (allocating) before the
numeric phase. `ws.preparations` counts the preparations, including the
initial one.
"""
selinv!(dest::SparseMatrixCSC, ws::LUSelInvWorkspace, F::_UmfpackLU) = _selinv_lu!(dest, ws, F)

function _selinv_lu!(dest::SparseMatrixCSC, ws::LUSelInvWorkspace{Tv, Ti}, F::Factorization) where {Tv, Ti}
    size(F) == size(ws) || throw(
        DimensionMismatch("factorization has size $(size(F)), workspace has size $(size(ws))"),
    )
    Fv, Fi = _lu_types(F)
    (Fv === Tv && Fi === Ti) || throw(
        ArgumentError(
            "workspace expects $Tv values and $Ti indices, factorization has $Fv values and $Fi indices. " *
                "Construct a new LUSelInvWorkspace(F, B) for these factor types.",
        ),
    )
    _check_dest_pattern(dest, size(ws), ws.B_colptr, ws.B_rowval)
    _refresh_lu!(ws, F)
    _selinv_lu_numeric!(ws)
    return _selinv_lu_extract!(dest, ws)
end

"""
    selinv_diag(F::SparseArrays.UMFPACK.UmfpackLU; depermute=true) -> Vector
    selinv_diag(F::KLU.KLUFactorization; depermute=true) -> Vector

Compute the diagonal of `inv(A)` from a sparse LU factorization `F` of `A`
(`lu(A)`, or `klu(A)` after `using KLU`). Entry `i` of the result is
`inv(A)[i, i]` in the original numbering of `A`; `depermute=false` is not
supported because the row and column permutations of a pivoted LU factorization
differ.
"""
selinv_diag(F::_UmfpackLU; depermute = true) = _selinv_lu_diag(F, depermute)

function _selinv_lu_diag(F::Factorization, depermute::Bool)
    depermute || throw(
        ArgumentError("LU selected inverses are only available in the original numbering (depermute=true)"),
    )
    n = _check_lu_factorization(F)
    D = SparseMatrixCSC(n, n, collect(1:(n + 1)), collect(1:n), ones(Bool, n))
    return nonzeros(_selinv_lu(F, D))
end

_factor_structure_matches(ws::LUSelInvWorkspace) = ws.prepared == _factor_structure(ws.factors)

# ── Symbolic preparation ─────────────────────────────────────────────────────

function _prepare!(ws::LUSelInvWorkspace, zero_requests)
    f = ws.factors
    n = ws.n
    # Forget the old structure first and record the new one last. If preparation
    # is interrupted, the next call then prepares again instead of trusting
    # half-built arrays.
    empty!(first(ws.prepared))
    _transpose_strict!(ws.L, f.Lp, f.Lj, n)
    _transpose_strict!(ws.U, f.Up, f.Ui, n, ws.U_diag_src)
    pinv = Vector{Int}(undef, n)
    qinv = Vector{Int}(undef, n)
    @inbounds for k in 1:n
        pinv[f.P[k] + 1] = k
        qinv[f.Q[k] + 1] = k
    end
    _closure!(ws, pinv, qinv, zero_requests)
    _request_sources!(ws, pinv, qinv, zero_requests)
    resize!(ws.X_val, length(ws.lo.idx) + length(ws.up.idx) + n)
    foreach(ws.prepared, _factor_structure(f)) do dst, src
        copyto!(resize!(dst, length(src)), src)
    end
    ws.preparations += 1
    return ws
end

# Both native layouts store strict entries with inner index < outer index:
# L by rows, U by columns. Transpose that structure to 1-based storage and
# retain each entry's source position for numeric refresh. Optionally collect
# the diagonal sources in the same pass (U needs them; L is unit triangular).
function _transpose_strict!(factor::_FactorTriangle, native_ptr, native_idx, n, diag_src = nothing)
    ptr, idx, src = factor.pattern.ptr, factor.pattern.idx, factor.src
    resize!(ptr, n + 1)
    fill!(ptr, 0)
    if diag_src !== nothing
        resize!(diag_src, n)
        fill!(diag_src, 0)
    end
    @inbounds for i in 1:n, t in (native_ptr[i] + 1):native_ptr[i + 1]
        k = native_idx[t] + 1
        if k < i
            ptr[k + 1] += 1
        elseif k == i && diag_src !== nothing
            diag_src[i] = t
        end
    end
    ptr[1] = 1
    @inbounds for k in 1:n
        ptr[k + 1] += ptr[k]
    end
    nz = ptr[n + 1] - 1
    resize!(idx, nz)
    resize!(src, nz)
    resize!(factor.val, nz)
    next = ptr[1:n]
    # Outer indices are visited in order, so each output segment is sorted.
    @inbounds for i in 1:n, t in (native_ptr[i] + 1):native_ptr[i + 1]
        k = native_idx[t] + 1
        if k < i
            s = next[k]
            idx[s] = i
            src[s] = t
            next[k] = s + 1
        end
    end
    return factor
end

@inline _is_known_zero(::Nothing, t) = false
@inline _is_known_zero(zero_requests, t) = @inbounds zero_requests[t]

# One triangle of the closure N while it is built. Linked lists give, for an
# index t, the segments that contain it: `head[t]` is the last entry s of `out`
# with `out.idx[s] == t`, `link[s]` the one before it (0 if none) and `owner[s]`
# the segment of s. `request[k]` starts the list of requests for segment k.
struct _ClosureSide
    out::_StrictTriangle
    seen::Vector{Int}
    head::Vector{Int}
    link::Vector{Int}
    owner::Vector{Int}
    request::Vector{Int}
end

function _ClosureSide(out::_StrictTriangle, n, expected)
    resize!(out.ptr, n + 1)[1] = 1
    sizehint!(empty!(out.idx), expected)
    return _ClosureSide(out, zeros(Int, n), zeros(Int, n), Int[], Int[], zeros(Int, n))
end

# Add index t to segment i, the last one of `idx`, unless `seen` there.
@inline function _insert!(idx, seen, i, t)
    @inbounds if seen[t] != i
        seen[t] = i
        push!(idx, t)
    end
    return nothing
end

# Add the indices greater than i of segment k of T.
@inline function _insert_above!(idx, seen, i, T::_StrictTriangle, k)
    from = T.idx
    @inbounds lo, hi = T.ptr[k], T.ptr[k + 1] - 1
    lo = searchsortedfirst(from, i + 1, lo, hi, Base.Order.Forward)
    @inbounds for s in lo:hi
        _insert!(idx, seen, i, from[s])
    end
    return nothing
end

# Compute the closure N of the requested entries and the diagonal (see the
# header comment) column by column. With low(i) the rows r > i of column i of N
# and upp(i) the columns c > i of row i of N, the closure rules give, for
# ascending i,
#
#   low(i) = req ∪ R(i) ∪ ⋃_{k<i, i ∈ C(k)} low(k) ∩ (i, n]
#                       ∪ ⋃_{k<i, i ∈ upp(k)} R(k) ∩ (i, n]
#   upp(i) = req        ∪ ⋃_{k<i, i ∈ R(k)} upp(k) ∩ (i, n]
#                       ∪ ⋃_{k<i, i ∈ low(k)} C(k) ∩ (i, n]
#
# Every set on the right-hand sides is final when i is reached. Apart from the
# term R(i) of rule (d), the two lines are one rule with the triangles swapped.
function _closure!(ws::LUSelInvWorkspace, pinv, qinv, zero_requests)
    f = ws.factors
    n = ws.n
    L, U = ws.L.pattern, ws.U.pattern
    low = _ClosureSide(ws.lo, n, length(U.idx))
    upp = _ClosureSide(ws.up, n, length(L.idx))
    # Requested entries (r, c) of X, grouped by segment. Diagonal entries are
    # always computed and need no record.
    request_idx = Vector{Int}(undef, length(ws.B_rowval))
    request_link = Vector{Int}(undef, length(ws.B_rowval))
    @inbounds for b in 1:n, t in ws.B_colptr[b]:(ws.B_colptr[b + 1] - 1)
        r, c = qinv[ws.B_rowval[t]], pinv[b]
        (r == c || _is_known_zero(zero_requests, t)) && continue
        k, request_idx[t] = minmax(r, c)
        head = (r > c ? low : upp).request
        request_link[t] = head[k]
        head[k] = t
    end
    for i in 1:n
        _insert_above!(low.out.idx, low.seen, i, U, i)
        _close_segment!(low, upp, i, f.Lp, f.Lj, U, request_idx, request_link)
        _close_segment!(upp, low, i, f.Up, f.Ui, L, request_idx, request_link)
    end
    return ws
end

# Finish segment i of `side`. `native_ptr` and `native_idx` hold the factor on
# this side of the diagonal in its native storage, whose segment i lists the
# k < i with i in segment k of that factor. `opposite_factor` is the factor on
# the other side.
function _close_segment!(
        side::_ClosureSide, opposite::_ClosureSide, i, native_ptr, native_idx,
        opposite_factor::_StrictTriangle, request_idx, request_link,
    )
    out, seen, head, link, owner = side.out, side.seen, side.head, side.link, side.owner
    idx = out.idx
    @inbounds begin
        t = side.request[i]
        while t != 0
            _insert!(idx, seen, i, request_idx[t])
            t = request_link[t]
        end
        for t in (native_ptr[i] + 1):native_ptr[i + 1]
            k = native_idx[t] + 1
            k < i && _insert_above!(idx, seen, i, out, k)
        end
        s = opposite.head[i]
        while s != 0
            _insert_above!(idx, seen, i, opposite_factor, opposite.owner[s])
            s = opposite.link[s]
        end
        segment = out.ptr[i]:length(idx)
        sort!(view(idx, segment))
        out.ptr[i + 1] = last(segment) + 1
        resize!(link, last(segment))
        resize!(owner, last(segment))
        for s in segment
            t = idx[s]
            owner[s] = i
            link[s] = head[t]
            head[t] = s
        end
    end
    return nothing
end

# For each requested entry of A⁻¹, its source in X_val.
function _request_sources!(ws::LUSelInvWorkspace, pinv, qinv, zero_requests)
    nlo = length(ws.lo.idx)
    nup = length(ws.up.idx)
    src = resize!(ws.B_src, length(ws.B_rowval))
    @inbounds for b in 1:ws.n, t in ws.B_colptr[b]:(ws.B_colptr[b + 1] - 1)
        r, c = qinv[ws.B_rowval[t]], pinv[b]
        src[t] = if _is_known_zero(zero_requests, t)
            0
        elseif r > c
            _find(ws.lo.idx, ws.lo.ptr[c], ws.lo.ptr[c + 1] - 1, r)
        elseif r < c
            nlo + _find(ws.up.idx, ws.up.ptr[r], ws.up.ptr[r + 1] - 1, c)
        else
            nlo + nup + r
        end
    end
    return ws
end

# Position of x in the sorted v[lo:hi], searching forward from lo.
@inline function _find(v, lo, hi, x)
    @inbounds begin
        s = (lo > hi || v[lo] >= x) ? lo : _gallop(v, lo, hi, x)
        (s <= hi && v[s] == x) || _closure_error()
    end
    return s
end

@noinline _closure_error() = error(
    "SelectedInversion: an entry required by the LU selected-inversion recurrence is " *
        "missing from the prepared structure (internal error)",
)

# ── Numeric phase ────────────────────────────────────────────────────────────

function _load_values!(factor::_FactorTriangle, native)
    @inbounds for t in eachindex(factor.val, factor.src)
        factor.val[t] = native[factor.src[t]]
    end
    return factor
end

# Overwrite segment k of the triangle `same` of X with
#
#     X⟨t, k⟩ = Σ_{i ∈ factor(k)} X⟨t, i⟩ factor⟨i, k⟩.
#
# For the lower triangle ⟨t, k⟩ is row t, column k and the factor is L; for the
# upper triangle it is row k, column t and the factor is U. X⟨t, i⟩ is stored in
# segment i of `same` if t > i, on the diagonal if t = i and in segment t of the
# `opposite` triangle if t < i. Each part of X starts after its offset.
@inline function _accumulate_segment!(
        X, k, same::_StrictTriangle, same_offset, opposite::_StrictTriangle,
        opposite_offset, diag_offset, factor::_FactorTriangle,
    )
    idx, factor_idx, factor_val = same.idx, factor.pattern.idx, factor.val
    a_lo, a_hi = first(_segment(same, k)), last(_segment(same, k))
    s_lo, s_hi = first(_segment(factor.pattern, k)), last(_segment(factor.pattern, k))
    @inbounds begin
        for a in a_lo:a_hi
            X[same_offset + a] = zero(eltype(X))
        end
        # Entries with t ≥ i: the diagonal and segment i of the same triangle.
        a0 = a_lo
        for s in s_lo:s_hi
            i = factor_idx[s]
            v = factor_val[s]
            while a0 <= a_hi && idx[a0] < i
                a0 += 1
            end
            a = a0
            if a <= a_hi && idx[a] == i
                X[same_offset + a] += X[diag_offset + i] * v
                a += 1
            end
            b, b_hi = same.ptr[i], same.ptr[i + 1] - 1
            while a <= a_hi
                b = _find(idx, b, b_hi, idx[a])
                X[same_offset + a] += X[same_offset + b] * v
                a += 1
                b += 1
            end
        end
        # Entries with t < i: segment t of the opposite triangle.
        s0 = s_lo
        for a in a_lo:a_hi
            t = idx[a]
            while s0 <= s_hi && factor_idx[s0] <= t
                s0 += 1
            end
            s0 > s_hi && break
            b, b_hi = opposite.ptr[t], opposite.ptr[t + 1] - 1
            acc = zero(eltype(X))
            for s in s0:s_hi
                b = _find(opposite.idx, b, b_hi, factor_idx[s])
                acc += X[opposite_offset + b] * factor_val[s]
                b += 1
            end
            X[same_offset + a] += acc
        end
    end
    return nothing
end

function _selinv_lu_numeric!(ws::LUSelInvWorkspace{Tv}) where {Tv}
    f = ws.factors
    L, U, lo, up, X = ws.L, ws.U, ws.lo, ws.up, ws.X_val
    _load_values!(L, f.Lx)
    _load_values!(U, f.Ux)
    nlo = length(lo.idx)
    dg = nlo + length(up.idx)
    @inbounds for k in ws.n:-1:1
        s = ws.U_diag_src[k]
        ukk = iszero(s) ? zero(Tv) : f.Ux[s]
        iszero(ukk) && throw(SingularException(Int(f.Q[k]) + 1))
        inv_ukk = inv(ukk)

        # X[r, k] = -Σ_{i ∈ C(k)} X[r, i] L[i, k] for r ∈ low(k)
        _accumulate_segment!(X, k, lo, 0, up, nlo, dg, L)
        for a in _segment(lo, k)
            X[a] = -X[a]
        end

        # X[k, c] = -Σ_{j ∈ R(k)} U[k, j] X[j, c] / U[k, k] for c ∈ upp(k)
        _accumulate_segment!(X, k, up, nlo, lo, 0, dg, U)
        for c in _segment(up, k)
            X[nlo + c] = -X[nlo + c] * inv_ukk
        end

        # X[k, k] = (1 - Σ_{j ∈ R(k)} U[k, j] X[j, k]) / U[k, k]
        acc = zero(Tv)
        b, b_hi = lo.ptr[k], lo.ptr[k + 1] - 1
        for s in _segment(U.pattern, k)
            b = _find(lo.idx, b, b_hi, U.pattern.idx[s])
            acc += U.val[s] * X[b]
            b += 1
        end
        X[dg + k] = (one(Tv) - acc) * inv_ukk
    end
    return ws
end

# inv(A)[a, b] = X[qinv[a], pinv[b]] * r[b]
function _selinv_lu_extract!(dest::SparseMatrixCSC, ws::LUSelInvWorkspace)
    nz = nonzeros(dest)
    X = ws.X_val
    src = ws.B_src
    f = ws.factors
    divide = iszero(f.do_recip[])
    B_colptr = ws.B_colptr
    @inbounds for b in 1:ws.n
        scale = f.Rs[b]
        entries = B_colptr[b]:(B_colptr[b + 1] - 1)
        # A subnormal divisor can have an infinite reciprocal even when
        # X / scale is finite. Avoid forming it, including for zero entries.
        if divide && issubnormal(scale)
            for t in entries
                nz[t] = iszero(src[t]) ? zero(eltype(X)) : X[src[t]] / scale
            end
        else
            multiplier = divide ? inv(scale) : scale
            for t in entries
                nz[t] = iszero(src[t]) ? zero(eltype(X)) : X[src[t]] * multiplier
            end
        end
    end
    return dest
end

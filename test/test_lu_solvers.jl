using SelectedInversion
using KLU
using LinearAlgebra, SparseArrays
using Test

include("lu_utils.jl")

# Contracts that hold for every supported sparse LU solver.

# Number of computed entries of X = inv((R A)[P, Q]) that are not in the stored
# pattern of transpose(L + U) or on the diagonal: entries the closure added
# because UMFPACK dropped exactly cancelled factor entries, or because the
# request lies outside transpose(L + U).
function closure_excess(ws::LUSelInvWorkspace, F)
    LU = F.L + F.U
    lo, up = ws.lo, ws.up
    count = 0
    for i in 1:size(F, 1)
        for s in lo.ptr[i]:(lo.ptr[i + 1] - 1)
            count += iszero(LU[i, lo.idx[s]])
        end
        for s in up.ptr[i]:(up.ptr[i + 1] - 1)
            count += iszero(LU[up.idx[s], i])
        end
    end
    return count
end

@testset "Augmented scalar systems with zero or indefinite pivots ($factorize)" for factorize in (lu, klu)
    n_cases = 0
    n_excess = 0
    full = full_pattern(3)
    for d in (-1.0, 0.0, 1.0, 2.0), b in (0.1, 1.0, 2.0), w in (-2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
        d + b^2 * w > 0 || continue
        n_cases += 1
        K = augmented(sparse([d;;]), sparse([b;;]), sparse([w;;]))
        F = factorize(K)
        E = inv(Matrix(K))
        @test lu_relerr(selinv(F, K), E) < 1.0e-12
        ws = LUSelInvWorkspace(F, full)
        @test lu_relerr(selinv!(similar(full, eltype(F)), ws, F), E) < 1.0e-12
        @test selinv_diag(F) ≈ diag(E)
        factorize === lu && (n_excess += closure_excess(LUSelInvWorkspace(F, K), F) > 0)
    end
    @test n_cases == 43
    # Some of UMFPACK's factorizations drop an exactly cancelled entry that the
    # recurrence needs; the closure must have restored it.
    @test (n_excess > 0) == (factorize === lu)
end

@testset "Bounded fill on arrow systems: computed entries grow linearly ($factorize)" for factorize in (lu, klu)
    ratios = Float64[]
    for n in (512, 4096, 32768)
        K = arrow_augmented(n)
        @test iszero(K[1, 1])                # not stored, but requested below
        B = pattern_of(K) .| sparse(I, size(K)...)
        F = factorize(K)
        ws = LUSelInvWorkspace(F, B)
        push!(ratios, closure_size(ws) / size(K, 1))
        Z = similar(B, eltype(F))
        selinv!(Z, ws, F)
        @test Z[1, 1] ≈ 1 + (n - 1) * 1.0e-4
        @test Z[2, 2] ≈ 1
        @test trace_product(K, Z) ≈ size(K, 1)   # tr(K * inv(K))
    end
    @test maximum(ratios) <= 1.1 * minimum(ratios)
end

# Stands in for the reader's `zero_requests` (none are zero) and raises an
# interrupt on the given access, that is, in the middle of the preparation.
mutable struct InterruptOnAccess <: AbstractVector{Bool}
    const n::Int
    remaining::Int
end
Base.size(v::InterruptOnAccess) = (v.n,)
function Base.getindex(v::InterruptOnAccess, ::Int)
    v.remaining -= 1
    v.remaining == 0 && throw(InterruptException())
    return false
end

@testset "An interrupted preparation is not reused ($factorize)" for factorize in (lu, klu)
    n = 8
    A1 = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(4.0, n), 1 => fill(-1.0, n - 1))
    A2 = A1[[2, 1, 3, 4, 5, 6, 8, 7], :] + spdiagm(3 => fill(0.5, n - 3))
    B = full_pattern(n)
    F1, F2 = factorize(A1), factorize(A2)
    # Requests are read twice: while building the closure (off the diagonal of X
    # only) and while locating their sources.
    for access in (1, n * (n - 1), n * (n - 1) + 1, n * (2n - 1))
        ws = LUSelInvWorkspace(F1, B)
        Z = similar(B, Float64)
        SelectedInversion._read_lu!(ws, F2)
        @test_throws InterruptException SelectedInversion._prepare!(ws, InterruptOnAccess(nnz(B), access))
        @test ws.preparations == 1
        # Neither the new nor the old structure may be taken as prepared.
        for (F, A) in (access == 1 ? (F2 => A2, F1 => A1) : (F1 => A1, F2 => A2))
            @test Matrix(selinv!(Z, ws, F)) ≈ inv(Matrix(A))
        end
        @test ws.preparations == 3
    end
end

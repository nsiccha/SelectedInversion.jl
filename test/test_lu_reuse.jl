using SelectedInversion
using KLU
using LinearAlgebra, SparseArrays
using Test

@testset "LU row scales across the reciprocal overflow boundary" begin
    # H² = 2I, so inv(sH) = (0.5 / s)H, even when 1 / s overflows.
    # An independent third row gives requested zeros in the tiny columns.
    threshold = ldexp(1.0, -1024)
    B = sparse(ones(Bool, 3, 3))
    for factorize in (lu, klu), Ti in (Int32, Int64), phase in (1.0, 1.0im)
        Tv = typeof(phase)
        H = [1.0 1; 1 -1]
        A = zeros(Tv, 3, 3)
        A[3, 3] = 2
        E = zeros(Tv, 3, 3)
        E[3, 3] = 0.5
        Z = similar(B, Tv)
        ws = nothing
        for s in (1.0, prevfloat(threshold), threshold, nextfloat(threshold), 1.0)
            A[1:2, 1:2] .= (s * phase) .* H
            E[1:2, 1:2] .= ((0.5 / s) * conj(phase)) .* H
            F = factorize(SparseMatrixCSC{Tv, Ti}(sparse(A)))
            isnothing(ws) && (ws = LUSelInvWorkspace(F, B))
            @test all(isfinite, E)
            @test selinv_diag(F) == diag(E)
            @test Matrix(selinv(F, B)) == E
            @test Matrix(selinv!(Z, ws, F)) == E
            @test all(isfinite, nonzeros(Z))
            @test ws.preparations == 1
            if s == threshold
                @test iszero(ws.factors.do_recip[])
            end
        end
    end
end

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

@testset "LU reuse with Boolean requests and explicit zeros" begin
    for (factorize, update!) in ((lu, lu!), (klu, klu!)), x in (4.0, 1.0 + im)
        A = spdiagm([2, x])
        B = spdiagm([true, false])
        F = factorize(A)
        ws = LUSelInvWorkspace(F, B)
        Z = similar(B, eltype(F))
        update!(F, 2A)
        @test selinv!(Z, ws, F) === Z
        @test Z.colptr == B.colptr && rowvals(Z) == rowvals(B)
        @test nnz(Z) == 2
        @test nonzeros(Z) ≈ diag(inv(Matrix(2A)))
        @test nonzeros(B) == [true, false]
    end
end

@testset "LU factor types are checked before workspace reuse" begin
    for Ti in (Int32, Int64), Tv in (Float64, ComplexF64)
        Tj = Ti === Int32 ? Int64 : Int32
        Tw = Tv === Float64 ? ComplexF64 : Float64
        A = spdiagm([2.0, 4.0])
        # Neither the Boolean request nor its index type matches the factor.
        B = SparseMatrixCSC{Bool, Tj}(spdiagm([true, false]))
        for first_solver in (lu, klu), next_solver in (lu, klu)
            F = first_solver(SparseMatrixCSC{Tv, Ti}(A))
            ws = LUSelInvWorkspace(F, B)
            Z = similar(B, Tv)
            for other in (SparseMatrixCSC{Tv, Tj}(A), SparseMatrixCSC{Tw, Ti}(A))
                fill!(nonzeros(Z), -42)
                bad = next_solver(other)
                @test_throws ArgumentError selinv!(Z, ws, bad)
                @test all(==(-42), nonzeros(Z))
                @test ws.preparations == 1
                @test nonzeros(selinv(bad, B)) == [0.5, 0.25]
                @test nonzeros(selinv!(Z, ws, F)) == [0.5, 0.25]
            end
            G = next_solver(SparseMatrixCSC{Tv, Ti}(2A))
            @test selinv!(Z, ws, G) == selinv(G, B)
            @test nonzeros(Z) == [0.25, 0.125]
        end
    end
end

using SelectedInversion
using KLU
using LinearAlgebra, SparseArrays
using Random
using Test

include("lu_utils.jl")

# A nonsingular matrix whose block triangular form has several blocks coupled by
# a nonzero off-diagonal part: random diagonal blocks, a strictly block-upper
# coupling, then independent random row and column permutations.
function reducible(rng, sizes; T = Float64)
    n = sum(sizes)
    A = spzeros(T, n, n)
    offsets = cumsum([0; sizes])
    for (b, m) in enumerate(sizes)
        r = (offsets[b] + 1):offsets[b + 1]
        A[r, r] = sprandn(rng, T, m, m, min(1.0, 2 / m)) + spdiagm(0 => 2 .+ rand(rng, m))
        for c in (b + 1):length(sizes)
            s = (offsets[c] + 1):offsets[c + 1]
            A[r, s] = sprandn(rng, T, m, sizes[c], 0.3)
        end
    end
    return A[randperm(rng, n), randperm(rng, n)]
end

@testset "Pivoted sparse LU (KLU)" begin
    @testset "Factor row buffers survive reuse and resizing" begin
        for Tv in (Float64, ComplexF64), Ti in (Int32, Int64)
            f = SelectedInversion._LUFactors{Tv, Ti}()
            for n in (8, 3, 12), shift in (0.0, 0.1)
                offdiag = Tv === ComplexF64 ? Tv(-0.2 + 0.3im) : Tv(-0.2)
                A = SparseMatrixCSC{Tv, Ti}(
                    spdiagm(
                        -1 => fill(offdiag, n - 1), 0 => fill(Tv(2 + shift), n),
                        1 => fill(Tv(0.1), n - 1),
                    )
                )
                K = klu(A)
                factors = (K.L, K.U, K.F, K.p, K.q, K.Rs)
                original = deepcopy(factors)
                SelectedInversion._set_factors!(f, factors...)
                L = factors[1]
                # The adapter's native L storage is a plain transpose, with
                # zero-based indices. Complex values must not be conjugated.
                Lrows = SparseMatrixCSC(n, n, f.Lp .+ 1, f.Lj .+ 1, copy(f.Lx))
                @test Lrows == transpose(L)
                @test factors == original
                buffers = (f.Lp, f.Lj, f.Lx)
                SelectedInversion._set_factors!(f, factors...)
                @test all(a === b for (a, b) in zip(buffers, (f.Lp, f.Lj, f.Lx)))
                @test f.Lx == nonzeros(Lrows)
                @test factors == original
            end
        end
    end

    @testset "Block triangular form with off-diagonal blocks" begin
        # Symmetric pattern, zero diagonal entry: two BTF blocks coupled by F.
        A = sparse([0.0 1; 1 1])
        F = klu(A)
        @test F.nblocks == 2
        @test nnz(F.F) > 0
        @test lu_relerr(selinv(F, full_pattern(2)), inv(Matrix(A))) < 1.0e-14
        @test selinv_diag(F) ≈ diag(inv(Matrix(A)))

        rng = Xoshiro(17)
        seen_coupled = 0
        for sizes in ([3, 4], [1, 5, 2, 6], [8, 1, 1, 9, 4], [20, 15, 25])
            A = reducible(rng, sizes)
            F = klu(A)
            seen_coupled += F.nblocks > 1 && nnz(F.F) > 0
            E = inv(Matrix(A))
            n = size(A, 1)
            # Exercise the original pattern, the transposed pattern and the
            # full inverse, which includes the strictly block-upper part.
            @test lu_relerr(selinv(F, A), E) < 1.0e-9
            @test lu_relerr(selinv(F, sparse(A')), E) < 1.0e-9
            @test lu_relerr(selinv(F, full_pattern(n)), E) < 1.0e-9
            @test selinv_diag(F) ≈ diag(E)
        end
        @test seen_coupled >= 3
    end

    @testset "Block coupling follows the request in factor coordinates" begin
        # inv([T I; 0 I]) = [inv(T) -inv(T); 0 I]. Expanding L⁻¹I or
        # propagating requests for the lower zero block can cost O(m²).
        for m in (8, 128, 256, 512)
            T = spdiagm(-1 => -ones(m - 1), 0 => fill(4.0, m), 1 => -ones(m - 1))
            D = spdiagm(ones(m))
            O = spzeros(m, m)
            A = [T D; O D]
            K = klu(A)
            @test K.nzoff == m
            expected = selinv_diag(klu([T O; O D]))
            @test selinv_diag(K) ≈ expected
            for B in (spdiagm(zeros(2m)), sparse(transpose(A)))
                ws = LUSelInvWorkspace(K, B)
                Z = similar(B)
                for _ in 1:2
                    selinv!(Z, ws, K)
                    @test diag(Z) ≈ expected
                    @test all(i -> iszero(Z[m + i, i]), 1:m)
                    @test length(ws.factors.Ux) == K.unz
                    @test length(ws.X_val) <= 4m
                    @test ws.preparations == 1
                end
            end
            if m == 8
                E = inv(Matrix(A))
                B = sparse([1], [m + 1], [0.0], 2m, 2m)
                @test !iszero(E[1, m + 1])
                @test selinv(K, B)[1, m + 1] ≈ E[1, m + 1]
            end
        end

        # The same original request alternates between an irrelevant coupling,
        # a necessary one after permutation, and no coupling.
        B = spdiagm(zeros(2))
        A = sparse([1.0 1; 0 1])
        P = sparse([0.0 1; 1 1])
        ws = LUSelInvWorkspace(klu(A), B)
        Z = similar(B)
        for M in (A, P, sparse(1.0I, 2, 2), P, A)
            K = klu(M)
            @test diag(selinv!(Z, ws, K)) ≈ diag(inv(Matrix(M)))
            @test length(ws.factors.Ux) == K.unz + (M === P)
        end

        # A stored zero below the blocks becomes a nonzero inverse entry
        # when only the direction of the coupling changes.
        B = sparse([2], [1], [0.0], 2, 2)
        D = sparse(1.0I, 2, 2)
        ws = LUSelInvWorkspace(klu(D), B)
        Z = similar(B)
        for M in (D, A, copy(transpose(A)), A, D)
            K = klu(M)
            for _ in 1:2
                fill!(nonzeros(Z), -42)
                @test nonzeros(selinv!(Z, ws, K)) == [inv(Matrix(M))[2, 1]]
            end
        end
    end

    @testset "Random unsymmetric matrices and row scaling" begin
        rng = Xoshiro(29)
        seen_distinct_perms = false
        for n in (1, 2, 5, 20, 60), trial in 1:5
            A = sprandn(rng, n, n, min(1.0, 3 / n)) + spdiagm(0 => randn(rng, n))
            # Widely different row scales, so the scale factors matter: applying
            # them in the wrong order gives errors of the size of their ratios.
            # The scaled matrices are ill-conditioned (up to about 1e14), so the
            # tolerance is the forward-error scale eps * cond.
            A = spdiagm(0 => exp10.(rand(rng, -6:6, n))) * A
            F = klu(A)
            seen_distinct_perms |= F.p != F.q
            E = inv(Matrix(A))
            tol = max(1.0e-10, eps() * cond(Matrix(A)))
            @test lu_relerr(selinv(F, A), E) < tol
            @test lu_relerr(selinv(F, sparse(A')), E) < tol
            @test lu_relerr(selinv(F, sprand(rng, Bool, n, n, 0.2)), E) < tol
            @test norm(selinv_diag(F) - diag(E), Inf) < tol * max(1.0, maximum(abs, E))
        end
        @test seen_distinct_perms
    end

    @testset "Complex matrices and 32-bit indices" begin
        rng = Xoshiro(31)
        for n in (3, 20, 50)
            A = sprandn(rng, ComplexF64, n, n, 3 / n) + spdiagm(0 => randn(rng, ComplexF64, n))
            F = klu(A)
            Z = selinv(F, A)
            @test eltype(Z) == ComplexF64
            @test lu_relerr(Z, inv(Matrix(A))) < 1.0e-9
        end
        A = reducible(rng, [4, 6, 3]; T = ComplexF64)
        @test lu_relerr(selinv(klu(A), full_pattern(13)), inv(Matrix(A))) < 1.0e-9
        A = sprandn(rng, 30, 30, 0.1) + spdiagm(0 => randn(rng, 30))
        A32 = SparseMatrixCSC{Float64, Int32}(A)
        F = klu(A32)
        @test F isa KLU.KLUFactorization{Float64, Int32}
        @test lu_relerr(selinv(F, A32), inv(Matrix(A))) < 1.0e-9
    end

    @testset "Workspace reuse across klu!" begin
        rng = Xoshiro(37)
        A1 = reducible(rng, [10, 15, 12])
        F = klu(A1)
        ws = LUSelInvWorkspace(F, A1)
        dest = similar(A1)
        selinv!(dest, ws, F)
        @test lu_relerr(dest, inv(Matrix(A1))) < 1.0e-9
        A2 = copy(A1)
        nonzeros(A2) .*= 1 .+ 0.01 .* rand(rng, nnz(A2))
        klu!(F, A2)
        selinv!(dest, ws, F)
        @test lu_relerr(dest, inv(Matrix(A2))) < 1.0e-9
        @test ws.preparations == 1
        # A factorization from another solver re-prepares the same workspace.
        selinv!(dest, ws, lu(A2))
        @test ws.preparations == 2
        @test lu_relerr(dest, inv(Matrix(A2))) < 1.0e-9
        @test_throws ArgumentError selinv!(similar(A1)[:, end:-1:1], ws, F)
        @test_throws ArgumentError selinv_diag(F; depermute = false)
    end
end

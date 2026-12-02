using Test
using SelectedInversion
using SparseArrays, LinearAlgebra

# Small explicit layout, independent of CHOLMOD's supernode heuristics.
function boundary_supernodal(; transpose_chunks = false, depermuted_access = false)
    return SupernodalMatrix(
        4, 4, [0, 1, 2, 4], [0, 3, 5, 9], [0, 3, 5, 7],
        [2.0, 0.2, 0.3, 3.0, 0.4, 4.0, 0.5, 0.5, 5.0],
        [0, 2, 3, 1, 2, 2, 3], 2, [3, 1, 4, 2];
        transpose_chunks, symmetric_access = true, depermuted_access,
    )
end

boundary_fill_alloc(dest, S, plan) = @allocated selinv_extract!(dest, S, plan)

@testset "Sparse boundary contracts" begin
    @testset "Empty tridiagonal diagonal" begin
        A = SymTridiagonal(Float64[], Float64[])
        for dep in (false, true)
            @test selinv_diag(A; depermute = dep) == Float64[]
            @test selinv_diag(ldlt(A); depermute = dep) == Float64[]
        end
    end
    @testset "Supernodal access, extraction and dot" begin
        for tr in (false, true), dep in (false, true)
            S = boundary_supernodal(; transpose_chunks = tr, depermuted_access = dep)
            E = sparse(S)
            B = sparse([1, 2, 4, 2, 3], [1, 1, 2, 3, 4], zeros(5), 4, 4)
            src_before = copy(S.vals)
            B_before = copy(B)
            expected = [E[rowvals(B)[t], j] for j in 1:4 for t in nzrange(B, j)]
            @test all(S[i, j] == E[i, j] for i in 1:4, j in 1:4)
            for (i, j) in ((0, 1), (5, 1), (1, 0), (1, 5))
                @test_throws BoundsError S[i, j]
            end
            Z = selinv_extract(S, B)
            @test nonzeros(Z) == expected
            @test Z.colptr == B.colptr && rowvals(Z) == rowvals(B)
            plan = selinv_extract_setup(S, B)
            @test selinv_extract!(Z, S, plan) === Z
            @test nonzeros(Z) == expected
            boundary_fill_alloc(Z, S, plan)
            @test boundary_fill_alloc(Z, S, plan) == 0
            @test S.vals == src_before
            @test B.colptr == B_before.colptr && rowvals(B) == rowvals(B_before)
            @test nonzeros(B) == nonzeros(B_before)

            C = sparse([1, 4, 2], [1, 2, 3], [1 + 2im, 3 - 4im, -2 + im], 4, 4)
            @test dot(S, C) ≈ dot(E, C)
            @test dot(C, S) ≈ dot(C, E)

            for wrong_size in (spzeros(3, 3), spzeros(5, 5), spzeros(4, 3))
                @test_throws DimensionMismatch dot(S, wrong_size)
                @test_throws DimensionMismatch dot(wrong_size, S)
                @test_throws DimensionMismatch selinv_extract(S, wrong_size)
                @test_throws DimensionMismatch selinv_extract_setup(S, wrong_size)
                @test_throws DimensionMismatch selinv_extract!(wrong_size, S, plan)
            end
        end
    end

    @testset "Extraction validates before writing" begin
        B = sparse([1, 2], [1, 2], [0.0, 0.0], 4, 4)
        # Same nnz, different positions: cannot be detected by value count.
        wrong_pattern = sparse([2, 1], [1, 2], [17.0, 19.0], 4, 4)
        for Z in (boundary_supernodal(), sparse(2.0I, 4, 4), Symmetric(sparse(2.0I, 4, 4)))
            dest = copy(wrong_pattern)
            @test_throws ArgumentError selinv_extract!(dest, Z, B)
            @test nonzeros(dest) == [17.0, 19.0]
            @test_throws DimensionMismatch selinv_extract!(spzeros(3, 3), Z, B)
            @test_throws DimensionMismatch selinv_extract(Z, spzeros(3, 3))
            # Also reject a destination with fewer stored entries before an
            # unchecked write can overrun its value buffer.
            @test_throws ArgumentError selinv_extract!(spzeros(4, 4), Z, B)
            dest = copy(B)
            @test selinv_extract!(dest, Z, B) === dest
            @test nonzeros(dest) == [Z[1, 1], Z[2, 2]]
        end
    end

    @testset "Extraction snapshots aliased source values" begin
        dest = sparse([1.0 2; 3 4])
        expected = copy(transpose(dest))
        @test selinv_extract!(dest, transpose(dest), dest) === dest
        @test dest == expected

        vals = [2.0, 3.0, 5.0]
        S = SupernodalMatrix(3, 3, [0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3],
            vals, [0, 1, 2], 0, [3, 1, 2]; depermuted_access = true)
        dest = SparseMatrixCSC(3, 3, [1, 2, 3, 4], [1, 2, 3], vals)
        plan = selinv_extract_setup(S, dest)
        expected = diag(S)
        @test selinv_extract!(dest, S, plan) === dest
        @test nonzeros(dest) == expected
    end

    @testset "CHOLMOD numeric storage requires a successful real factor" begin
        A = sparse([2.0 0; 0 -1])
        F = cholesky(A; check = false, perm = 1:2)
        @test !issuccess(F)
        for f in (selinv, selinv_simplicial, selinv_diag)
            @test_throws PosDefException f(F)
        end
        F = ldlt(sparse([1.0 1; 1 1]); check = false, perm = 1:2)
        @test !issuccess(F)
        for f in (selinv, selinv_simplicial, selinv_diag)
            @test_throws ZeroPivotException f(F)
        end
        # Dense 80x80 SPD fixture is small but selects CHOLMOD's supernodal path.
        A = sparse(fill(0.01, 80, 80) + I)
        for Ti in (Int32, Int64)
            F = cholesky(SparseMatrixCSC{Float64, Ti}(A))
            @test Bool(unsafe_load(pointer(F)).is_super)
            S = selinv(F; depermute = true).Z
            @test Matrix(S) ≈ inv(Matrix(A))
            @test Matrix(SupernodalMatrix(F)) ≈ Matrix(sparse(F.L))
            # Returned storage must outlive, and not alias, the factor.
            saved = copy(S.vals)
            cholesky!(F, SparseMatrixCSC{Float64, Ti}(2A))
            @test S.vals == saved
        end
        symbolic = SparseArrays.CHOLMOD.analyze(SparseArrays.CHOLMOD.Sparse(A))
        @test Bool(unsafe_load(pointer(symbolic)).is_super)
        for f in (selinv, selinv_supernodal, SupernodalMatrix)
            @test_throws SparseArrays.CHOLMOD.CHOLMODException f(symbolic)
        end
        failed = cholesky(-A; check = false)
        @test Bool(unsafe_load(pointer(failed)).is_super)
        for f in (selinv, selinv_supernodal, SupernodalMatrix)
            @test_throws PosDefException f(failed)
        end
        Fc = cholesky(complex(A))
        @test Bool(unsafe_load(pointer(Fc)).is_super)
        @test_throws ArgumentError selinv_supernodal(Fc)
        @test_throws ArgumentError SupernodalMatrix(Fc)
    end

    @testset "LU workspace owns its requested pattern" begin
        A = sparse([3.0 1 0; 0 4 2; 1 0 5])
        F = lu(A)
        B = copy(A)
        ws = LUSelInvWorkspace(F, B)
        dest = similar(B)
        B[1, 3] = 1
        selinv!(dest, ws, F)
        E = inv(Matrix(A))
        @test all(dest[rowvals(dest)[t], j] ≈ E[rowvals(dest)[t], j]
            for j in 1:3 for t in nzrange(dest, j))
        @test ws.preparations == 1
    end
end

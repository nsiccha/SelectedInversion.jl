using Test
using SelectedInversion, LinearAlgebra

@testset "Tridiagonal scale and scalar-type contracts" begin
    for scale in (1.0e-200, 1.0, 1.0e200)
        A = SymTridiagonal(fill(2scale, 2), [-scale])
        expected = fill(2 / (3scale), 2)
        @test selinv_diag(A) ≈ expected
        @test selinv_diag(ldlt(A)) ≈ expected
    end
    A = SymTridiagonal([2, 2], [-1])
    @test selinv_diag(A) ≈ [2 / 3, 2 / 3]
    @test A.dv == [2, 2] && A.ev == [-1]
    @test selinv_diag(SymTridiagonal(Float32[2, 2], Float32[-1])) ≈ Float32[2 / 3, 2 / 3]
    @test selinv_diag(SymTridiagonal(Rational{Int}[2, 2], Rational{Int}[-1])) == [2 // 3, 2 // 3]

    # L[2,1]^2 overflows although every inverse entry is representable.
    A = SymTridiagonal([1.0e-300, 2.0e100], [1.0e-100])
    # Supply the valid factor explicitly: Julia 1.10's ldlt(A) itself
    # overflows D[2] to -Inf for this extreme dynamic range.
    F = LDLt(SymTridiagonal([1.0e-300, 1.0e100], [1.0e200]))
    for result in (selinv_diag(A), selinv_diag(F))
        @test result[1] ≈ 2.0e300
        @test result[2] ≈ 1.0e-100
    end

    # Like unpivoted ldlt, reject a zero leading pivot even if A is invertible.
    @test_throws ZeroPivotException selinv_diag(SymTridiagonal([0.0, 1.0], [1.0]))
    # ldlt itself accepts a zero last pivot; the diagonal of the inverse does not.
    for A in (SymTridiagonal([1.0, 1.0], [1.0]), SymTridiagonal([0.0], Float64[]))
        @test_throws ZeroPivotException selinv_diag(A)
        @test_throws ZeroPivotException selinv_diag(ldlt(A))
    end
end

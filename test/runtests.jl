using SelectedInversion
using Test
using Aqua

include("utils.jl")
include("changelog.jl")
include("test_precision_matrix.jl")
include("test_spd_matrix_collection.jl")
include("test_ldlt_support.jl")
include("test_tridiagonal_scaling.jl")
include("test_dot.jl")
include("test_extract.jl")
include("test_boundary_contracts.jl")
include("test_simplicial.jl")
include("test_lu_solvers.jl")
include("test_lu.jl")
include("test_klu.jl")
include("test_lu_reuse.jl")

@testset "SelectedInversion.jl" begin
    @testset "Code quality (Aqua.jl)" begin
        Aqua.test_all(SelectedInversion)
    end
    # Write your tests here.
end

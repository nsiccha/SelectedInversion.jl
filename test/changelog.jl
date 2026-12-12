using SelectedInversion
using Test

@testset "Changelog matches the package version" begin
    lines = eachline(joinpath(pkgdir(SelectedInversion), "CHANGELOG.md"))
    headings = [VersionNumber(m[1]) for m in (match(r"^## (\d+\.\d+\.\d+)\s*$", line) for line in lines) if m !== nothing]
    @test !isempty(headings)
    @test first(headings) == pkgversion(SelectedInversion)
    @test allunique(headings)
    @test issorted(headings; rev = true)
end

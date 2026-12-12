# Changelog

## 0.2.3

- LU selected inversion now divides by subnormal row scales directly when
  the solver uses division. A finite result stays finite even when the
  reciprocal of the scale would overflow.
- KLU skips off-diagonal block expansion for requests confined to diagonal
  blocks and structural zeros below them in the permuted inverse.
- `selinv!` raises `ArgumentError` before writing if the factor's value or
  index type differs from the workspace's. The two solvers can share a
  workspace when those types and the matrix size match.
- Correct the LU reuse examples for complex factors and Boolean patterns.

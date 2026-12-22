# Optimization 10: remove redundant positive-J sign state

Surface metric trials already require a finite, strictly positive determinant. Its recorded sign can only be +1, so the extra sign variable/check has been removed. Near-degeneracy, interior orientation, cell Jacobian and production checks remain unchanged.

Reviewer `perf10_review` found the change equivalent. Stencil, Jacobian and radial-face metric unit tests pass; three-rank spectator/four-rank split-3x optimizer histories exactly match optimization9. This is primarily simplification; any runtime benefit may be negligible.

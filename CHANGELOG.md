# Changelog

## 0.2.0

- Fixed: NSGA-II tournament picked the worse parent.
- Fixed: roulette selection gave no preference when all fitness values were negative; fitness sharing improved crowded individuals with negative fitness.
- Fixed: GA and NSGA-II children could leave the bounds.
- Fixed: hangs and panics on small populations, short genomes, odd settings and NaN.
- Fixed: individuals with infinite fitness or crowding distance did not load again.
- Changed (breaking): run functions, `Individual::random`, `NKLandscape::new`, `GPTree::random` and `subtree_mutation` return `Result`; selection functions return `Option`.
- Changed: unknown GP variables and operators, and empty benchmark inputs, give NaN.
- Fixed: rank selection over a single individual at pressure 2 panicked.

# SimplicialFW

SimplicialFW is a Python package for computing weighted Fermat–Weber points
under directed simplicial distances, along with tropical medians and
phylogenetic Fermat–Weber trees. The optimization problems are formulated as
linear programs and solved with SciPy's HiGHS backend.

## Install

Requires Python 3.15 or newer. With [uv](https://docs.astral.sh/uv/), install
the project and its dependencies with:

```sh
uv sync
```

## Example

```python
import numpy as np
from simplicialfw.solver import simplicial_fermat_weber

result = simplicial_fermat_weber(
    sources=np.array([[0, 1, 3], [2, 0, 1]]),
    destinations=np.array([[1, 2, 0]]),
    source_weights=[1, 2],
    destination_weights=[1.5],
    lam=[0.2, 0.3, 0.5],
)

print(result["x"])          # a minimizing point
print(result["objective"])  # minimum weighted distance
```

The main API is in `simplicialfw.solver`, `simplicialfw.medians`, and
`simplicialfw.phylo`. It includes symmetric tropical Fermat–Weber points,
Hilbert simplex medians, symmetric tropical median selection, and
phylogenetic variants that accept rooted equidistant trees as Newick strings
or `Bio.Phylo` trees. Results include optimization diagnostics; phylogenetic
functions also return a reconstructed tree.

## References

- Comăneci, A., Joswig, M. Tropical medians by transportation. *Math. Program.*
  205, 813–839 (2024).
  [https://doi.org/10.1007/s10107-023-01996-8](https://doi.org/10.1007/s10107-023-01996-8)
- Comăneci, A. (2026). Simplicial Fermat–Weber Problems Are Dual to Minimum
  Cost Flow Problems. In: Ott, A., Reichel, W., Warwicker, J.A. (eds)
  *Applications of Mathematics in Sciences, Engineering, and Economics*.
  MathSEE Symposium 2023. Springer Proceedings in Mathematics & Statistics,
  vol 515. Springer, Cham.
  [doi:10.1007/978-3-032-01279-1_2](https://doi.org/10.1007/978-3-032-01279-1_2)
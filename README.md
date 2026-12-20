# SimplicialFW

SimplicialFW is a Python package for computing weighted Fermat–Weber points
under directed simplicial distances, symmetric tropical medians, Hilbert
simplex medians, and phylogenetic Fermat–Weber trees.

The optimization problems are formulated as sparse linear programs and
solved using SciPy's HiGHS backend.

## Installation

Requires Python 3.15 or newer. From the project directory, install the
project and its dependencies using [uv](https://docs.astral.sh/uv/):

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

print(result["x"])          # one minimizing point
print(result["objective"])  # minimum weighted distance
```

## API overview

- `simplicialfw.solver`: directed simplicial Fermat–Weber problems.
- `simplicialfw.medians`: symmetric tropical medians, Hilbert simplex
  medians, and regularized tropical median selection.
- `simplicialfw.phylo`: phylogenetic variants accepting Newick strings
  or `Bio.Phylo` trees.

Results include optimization diagnostics. Phylogenetic routines also
return a reconstructed tree.

## Mathematical problems

Points are represented in $\mathbb R^n/\mathbb R\mathbf1$:
adding the same constant to every coordinate does not change a point.

### Simplicial Fermat–Weber points

For $\lambda_j>0$ with $\sum_j\lambda_j=1$, define the directed distance

$$
d_\lambda(a,b)
=\lambda^\top(b-a)-\min_j(b_j-a_j).
$$

`simplicial_fermat_weber` minimizes

$$
\sum_{s\in S}w_s d_\lambda(s,x)
+\sum_{d\in D}\omega_d d_\lambda(x,d).
$$

Weights are positive, and either collection may be empty, but not both.
Direction matters: sources and destinations have different roles.
The returned representative satisfies $\lambda^\top x\approx0$.

These problems are dual to minimum-cost-flow problems.[^transport][^flow]
The implementation solves the primal LP rather than using a dedicated
minimum-cost-flow algorithm.

### Tropical and Hilbert simplex medians

`tropical_fermat_weber` minimizes the weighted sum of symmetric tropical
distances:[^symmetric]

$$
d_{\mathrm{trop}}(a,b)
=\max_j(a_j-b_j)-\min_j(a_j-b_j).
$$

This is implemented as a round-trip simplicial problem, using the
identity[^flow]

$$
d_{\mathrm{trop}}(a,b)=d_\lambda(a,b)+d_\lambda(b,a).
$$

`hilbert_simplex_median` applies this optimization in centered logarithmic
coordinates and maps the result back to the positive simplex.[^hilbert]
All input components must be strictly positive.

### Regularized selection

`regularized_tropical_fermat_weber` selects a solution in the
max-tropical convex hull of the input.[^location]

- By default, it first minimizes the symmetric objective, then minimizes
  a directed distance from the sample-derived tropical center over the
  optimal set.
- With an explicit positive regularization coefficient, it minimizes
  the symmetric objective plus the scaled directed distance.
  This need not preserve the unregularized symmetric optimum.

### Phylogenetic variants

Trees are encoded by pairwise leaf distances. Inputs must be rooted,
equidistant trees with identical named taxa and nonnegative edge lengths.

- `phylogenetic_fermat_weber` uses the source-only simplicial objective
  with uniform $\lambda$.
- `phylogenetic_tropical_fermat_weber` uses regularized symmetric
  tropical median selection.

By default, the output uses the smallest nonnegative distance
representative, so its minimum pairwise distance is zero.
Use `root_height` to request another admissible height.

### Solution selection and numerical accuracy

All routines return **one selected solution**, not the entire optimal set.
They do not compute the average of the tropical vertices used to define
the tropical median consensus tree.[^transport][^thesis]

Computations use floating-point arithmetic and are subject to solver
tolerances. Phylogenetic reconstruction accepts only tolerance-sized
discrepancies from an ultrametric.

## Further reading

The thesis *Tropical consensus trees* provides extended background on
tropical convexity, regularization, consensus selection, and computing
entire Fermat–Weber sets.[^thesis]

[^transport]: Comăneci, A.; Joswig, M. (2024).
    Tropical medians by transportation.
    *Mathematical Programming*, 205, 813–839.
    [DOI](https://doi.org/10.1007/s10107-023-01996-8)

[^flow]: Comăneci, A. (2026).
    Simplicial Fermat–Weber Problems Are Dual to Minimum Cost Flow Problems.
    In A. Ott, W. Reichel, and J. A. Warwicker (eds.),
    *Applications of Mathematics in Sciences, Engineering, and Economics*.
    Springer Proceedings in Mathematics & Statistics, vol. 515.
    Springer, Cham.
    [DOI](https://doi.org/10.1007/978-3-032-01279-1_2)

[^symmetric]: Lin, B.; Yoshida, R. (2018).
    Tropical Fermat–Weber points.
    *SIAM Journal on Discrete Mathematics*, 32(2), 1229–1245.
    [DOI](https://doi.org/10.1137/16M1071122)

[^hilbert]: Nielsen, F.; Sun, K. (2019).
    Clustering in Hilbert's projective geometry: the case studies of the
    probability simplex and the elliptope of correlation matrices.
    In *Geometric Structures of Information*, pp. 297–331.
    Springer, Cham.
    [DOI](https://doi.org/10.1007/978-3-030-02520-5_11)

[^location]: Comăneci, A. (2024).
    Tropical convexity in location problems.
    *Mathematical Methods of Operations Research*, 100, 509–534.
    [DOI](https://doi.org/10.1007/s00186-024-00869-w)

[^thesis]: Comăneci, A. (2024).
    *Tropical consensus trees*.
    PhD thesis, Technische Universität Berlin.
    [Repository](https://depositonce.tu-berlin.de/items/d67a35f7-56b9-4d75-b5f0-8c7bf69cdc83)
from io import StringIO

import numpy as np
from Bio import Phylo

from simplicialfw.phylo import (
    phylogenetic_fermat_weber,
    phylogenetic_tropical_fermat_weber,
)
from simplicialfw.solver import simplicial_fermat_weber

S = np.array(
    [
        [0.0, 1.0, 3.0],
        [2.0, 0.0, 1.0],
    ]
)
D = np.array(
    [
        [1.0, 2.0, 0.0],
    ]
)

lam = np.array([0.2, 0.3, 0.5])
w = np.array([1.0, 2.0])
omega = np.array([1.5])

answer = simplicial_fermat_weber(
    S,
    D,
    source_weights=w,
    destination_weights=omega,
    lam=lam,
)

print("Fermat-Weber point:", answer["x"])
print("Objective:", answer["objective"])
print("Duality gap:", answer["duality_gap"])

# Verify the dual flow constraints from the manuscript.
y = answer["source_flow"]
z = answer["destination_flow"]

np.testing.assert_allclose(y.sum(axis=1), w, atol=1e-7)
np.testing.assert_allclose(z.sum(axis=0), omega, atol=1e-7)
np.testing.assert_allclose(
    y.sum(axis=0) - z.sum(axis=1),
    lam * (w.sum() - omega.sum()),
    atol=1e-7,
)
np.testing.assert_allclose(lam @ answer["x"], 0.0, atol=1e-7)
np.testing.assert_allclose(
    answer["objective"],
    answer["dual_objective"],
    rtol=1e-7,
    atol=1e-7,
)

print("=====================")
print("=== PHYLOGENETICS ===")
print("=====================")

trees = [
    "((A:1,B:1):2,C:3);",
    "((A:2,B:2):1,C:3);",
    "((A:1.5,B:1.5):1.5,C:3);",
]

result = phylogenetic_fermat_weber(
    trees,
    root_height=3.0,
)

output = StringIO()
Phylo.write(result["tree"], output, "newick")
print(output.getvalue().strip())

print("Taxa:", result["taxa"])
print("Leaf-pair distances:", result["distance_vector"])
print("Objective:", result["optimization"]["objective"])
print("Duality gap:", result["optimization"]["duality_gap"])
print("Reconstruction error:", result["reconstruction_error"])

print("=== MORE ===")
trees = [
    "(A:8,((B:2,(C:1,D:1):1):5,((E:1,F:1):3,(G:2,(H:1,I:1):1):2):3):1);",
    "((A:3,(C:2,(B:1,D:1):1):1):5,((E:1,F:1):3,(G:2,(H:1,I:1):1):2):4);",
    "((A:2,(C:1,D:1):1):6,(E:2,(F:1,B:1):1):6,(G:2,H:2,I:2):6);",
]

answer = phylogenetic_tropical_fermat_weber(
    trees,
    root_height=8.0,
)

Phylo.write(answer["tree"], "symmetric_median.nwk", "newick")

print("Symmetric objective:", answer["optimization"]["objective"])
print("Symmetric excess:", answer["optimization"]["symmetric_excess"])
print("Reconstruction error:", answer["reconstruction_error"])

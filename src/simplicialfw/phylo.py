from collections.abc import Sequence
from io import StringIO
from itertools import combinations
from typing import TypedDict

import numpy as np
from Bio import Phylo
from Bio.Phylo.BaseTree import Clade, Tree
from numpy.typing import ArrayLike
from scipy.cluster.hierarchy import cophenet, linkage

from simplicialfw.medians import (
    RegularizedTropicalFermatWeberResult,
    regularized_tropical_fermat_weber,
)
from simplicialfw.solver import (
    simplicial_fermat_weber,
    FloatArray,
    SimplicialFermatWeberResult,
)


class PhylogeneticMedianResult(TypedDict):
    tree: Tree
    taxa: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]
    input_vectors: FloatArray
    distance_vector: FloatArray
    projective_shift: float
    reconstruction_error: float
    optimization: SimplicialFermatWeberResult


def _parse_tree(value: str | Tree) -> Tree:
    if isinstance(value, Tree):
        return value
    if isinstance(value, str):
        # Strings are Newick contents, not filenames.
        return Phylo.read(StringIO(value), "newick")
    raise TypeError("Expected a Newick string or Bio.Phylo Tree.")


def _leaf_map(tree: Tree) -> dict[str, Clade]:
    leaves = tree.get_terminals()
    names = [leaf.name for leaf in leaves]

    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Every leaf must have a nonempty string name.")
    if len(set(names)) != len(names):
        raise ValueError("Leaf names must be unique.")

    return dict(zip(names, leaves))


def _tree_vector(
    tree: Tree,
    taxa: tuple[str, ...],
    *,
    atol: float,
    rtol: float,
) -> FloatArray:
    leaves = _leaf_map(tree)
    if set(leaves) != set(taxa):
        raise ValueError("All trees must have exactly the same taxa.")

    # The supplied root is interpreted as the biological root.
    # Its own branch_length is a stem above the root and is ignored.
    for clade in tree.find_clades():
        if clade is tree.root:
            continue
        length = clade.branch_length
        if length is None or not np.isfinite(length) or length < 0:
            raise ValueError("Every non-root edge needs a finite, nonnegative length.")

    heights = np.array(
        [tree.distance(leaves[name]) for name in taxa],
        dtype=np.float64,
    )
    if not np.isfinite(heights).all():
        raise ValueError("Root-to-leaf distances overflowed.")
    if not np.allclose(heights, heights[0], atol=atol, rtol=rtol):
        raise ValueError(
            "Expected an equidistant rooted tree: root-to-leaf distances differ."
        )

    vector = np.array(
        [tree.distance(leaves[a], leaves[b]) for a, b in combinations(taxa, 2)],
        dtype=np.float64,
    )
    if not np.isfinite(vector).all():
        raise ValueError("Pairwise leaf distances overflowed.")
    return vector


def _decode_ultrametric(
    vector: FloatArray,
    taxa: tuple[str, ...],
    *,
    atol: float,
    rtol: float,
) -> tuple[Tree, FloatArray, float]:
    """Reconstruct, accepting only tolerance-sized discrepancies."""
    n = len(taxa)
    if (
        vector.shape != (n * (n - 1) // 2,)
        or not np.isfinite(vector).all()
        or np.any(vector < 0)
    ):
        raise ValueError("Expected finite nonnegative condensed distances.")

    # For an ultrametric, single linkage reproduces the distances.
    # For a general dissimilarity it need not: check before accepting.
    Z = linkage(vector, method="single")
    reconstructed = np.asarray(cophenet(Z), dtype=np.float64)
    error = float(np.max(np.abs(reconstructed - vector)))

    if not np.allclose(reconstructed, vector, atol=atol, rtol=rtol):
        raise RuntimeError(
            "LP output is not ultrametric within tolerance; "
            f"maximum reconstruction discrepancy is {error:g}. "
            "Check input precision and LP tolerances."
        )

    nodes = [Clade(name=name) for name in taxa]
    heights = [0.0] * n

    for left, right, distance, _ in Z:
        parent_height = float(distance) / 2.0
        children: list[Clade] = []

        for child_id in (int(left), int(right)):
            child = nodes[child_id]
            edge_length = parent_height - heights[child_id]
            if edge_length < 0:
                raise RuntimeError("Non-monotone reconstruction hierarchy.")

            # Remove exact zero-length internal refinements created by ties.
            # Do not remove leaves or collapse small positive edges.
            if child.clades and edge_length == 0.0:
                children.extend(child.clades)
            else:
                child.branch_length = edge_length
                children.append(child)

        nodes.append(Clade(clades=children))
        heights.append(parent_height)

    root = nodes[-1]
    root.branch_length = 0.0
    return Tree(root=root, rooted=True), reconstructed, error


def phylogenetic_fermat_weber(
    trees: Sequence[str | Tree],
    weights: ArrayLike | None = None,
    *,
    root_height: float | None = None,
    atol: float = 1e-7,
    rtol: float = 1e-9,
) -> PhylogeneticMedianResult:
    """
    Return one asymmetric Fermat-Weber tree.

    Inputs:
        Rooted, equidistant trees with identical named taxa.
        Strings are Newick contents; Tree objects are not modified.

    Output normalization:
        If root_height is None, use the smallest nonnegative
        representative, whose minimum pairwise distance is zero.
        Otherwise choose the representative with the requested
        root height, rejecting heights that are too small.

    This does not compute the average of all tropical vertices
    of a non-singleton optimal set.
    """
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative.")
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative.")

    parsed = [_parse_tree(tree) for tree in trees]
    if not parsed:
        raise ValueError("Provide at least one tree.")

    taxa = tuple(sorted(_leaf_map(parsed[0])))
    if len(taxa) < 2:
        raise ValueError("At least two taxa are required.")

    V = np.stack([_tree_vector(tree, taxa, atol=atol, rtol=rtol) for tree in parsed])

    # Crucial: sources only, uniform lambda.
    answer = simplicial_fermat_weber(
        sources=V,
        source_weights=weights,
    )
    x = answer["x"]

    # Choose a nonnegative representative of x + R*1.
    shifted = x - x.min()
    shift = -float(x.min())

    if root_height is not None:
        height = float(root_height)
        if not np.isfinite(height) or height < 0:
            raise ValueError("root_height must be finite and nonnegative.")

        minimum_height = float(shifted.max()) / 2.0
        if height < minimum_height:
            raise ValueError(
                f"root_height must be at least {minimum_height:g} "
                "for this projective tree."
            )

        extra = 2.0 * (height - minimum_height)
        shifted = shifted + extra
        shift += extra

    tree, reconstructed, error = _decode_ultrametric(
        shifted, taxa, atol=atol, rtol=rtol
    )

    return {
        "tree": tree,
        "taxa": taxa,
        "pairs": tuple(combinations(taxa, 2)),
        "input_vectors": V,
        # Actual distances represented by the reconstructed tree.
        "distance_vector": reconstructed,
        "projective_shift": shift,
        "reconstruction_error": error,
        # Diagnostics refer to the original LP, before reconstruction.
        "optimization": answer,
    }


class SymmetricPhylogeneticMedianResult(TypedDict):
    tree: Tree
    taxa: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]
    input_vectors: FloatArray
    distance_vector: FloatArray
    projective_shift: float
    reconstruction_error: float
    tree_objective: float
    optimization: RegularizedTropicalFermatWeberResult


def phylogenetic_tropical_fermat_weber(
    trees: Sequence[str | Tree],
    weights: ArrayLike | None = None,
    *,
    regularization: float | None = None,
    root_height: float | None = None,
    atol: float = 1e-7,
    rtol: float = 1e-9,
) -> SymmetricPhylogeneticMedianResult:
    """
    Return one regularized symmetric tropical Fermat-Weber tree.

    Inputs:
        Rooted, equidistant trees with identical named taxa.
        Strings are Newick contents, not filenames.
        Tree objects are not modified.

    Modes:
        regularization=None:
            Minimize the symmetric objective first, then minimize
            asymmetric distance from the tropical center over the
            symmetric optimal set.

        regularization > 0:
            Minimize H + regularization * R.

            For unit observation weights, the sufficient range from
            arXiv:2307.04465v1, adjusted to our distance normalization,
            is 0 < regularization < number_of_taxon_pairs.

    Output normalization:
        root_height=None:
            Use the smallest nonnegative representative, whose minimum
            pairwise distance is zero.

        root_height specified:
            Use the requested root height, rejecting values too small
            for the selected projective tree.

    Diagnostics:
        optimization describes the LP solution before reconstruction.
        tree_objective is the symmetric objective of the decoded tree.

    Returns one selected optimum, not all optimal trees and not an
    average of the tropical vertices of the optimal set.
    """
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative.")
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative.")

    height: float | None = None
    if root_height is not None:
        height = float(root_height)
        if not np.isfinite(height) or height < 0:
            raise ValueError("root_height must be finite and nonnegative.")

    parsed = [_parse_tree(tree) for tree in trees]
    if not parsed:
        raise ValueError("Provide at least one tree.")

    taxa = tuple(sorted(_leaf_map(parsed[0])))
    if len(taxa) < 2:
        raise ValueError("At least two taxa are required.")

    V = np.stack([_tree_vector(tree, taxa, atol=atol, rtol=rtol) for tree in parsed])

    # Validate here as well because weights are used again to evaluate
    # the reconstructed tree.
    if weights is None:
        w = np.ones(len(parsed), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (len(parsed),) or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError(
                f"weights must have shape ({len(parsed)},) and positive finite entries."
            )

    answer = regularized_tropical_fermat_weber(
        V,
        w,
        regularization=regularization,
        atol=atol,
        rtol=rtol,
    )
    x = answer["x"]

    # Choose a nonnegative representative of x + R*1.
    shift = -float(x.min())
    with np.errstate(over="ignore", invalid="ignore"):
        shifted = x + shift

    if not np.isfinite(shifted).all():
        raise ValueError("Output normalization overflowed.")

    if height is not None:
        minimum_height = float(shifted.max()) / 2.0
        if height < minimum_height:
            raise ValueError(
                f"root_height must be at least {minimum_height:g} "
                "for this projective tree."
            )

        extra = 2.0 * (height - minimum_height)
        with np.errstate(over="ignore", invalid="ignore"):
            shifted = shifted + extra
            shift += extra

        if not np.isfinite(shifted).all() or not np.isfinite(shift):
            raise ValueError("Output normalization overflowed.")

    # This helper accepts only tolerance-sized discrepancies.
    # It does not silently turn an arbitrary vector into a tree.
    tree, reconstructed, error = _decode_ultrametric(
        shifted,
        taxa,
        atol=atol,
        rtol=rtol,
    )

    # Objective of the actual reconstructed tree, including any
    # tolerance-sized changes introduced by reconstruction.
    with np.errstate(over="ignore", invalid="ignore"):
        tree_distances = np.ptp(V - reconstructed, axis=1)
        tree_objective = float(w @ tree_distances)

    if not np.isfinite(tree_objective):
        raise RuntimeError("Reconstructed-tree objective overflowed.")

    return {
        "tree": tree,
        "taxa": taxa,
        "pairs": tuple(combinations(taxa, 2)),
        "input_vectors": V,
        "distance_vector": reconstructed,
        "projective_shift": shift,
        "reconstruction_error": error,
        "tree_objective": tree_objective,
        "optimization": answer,
    }

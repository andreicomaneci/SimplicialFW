# tests/test_literature.py
import json
from pathlib import Path

import numpy as np
import pytest

from simplicialfw.phylo import phylogenetic_fermat_weber

DATA = Path(__file__).parent / "data" / "literature"
CASES = sorted(DATA.glob("*.json"))


@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_unique_asymmetric_literature_case(path):
    case = json.loads(path.read_text(encoding="utf-8"))
    expected = case["expected"]

    # This test intentionally handles only this fixture contract.
    assert case["problem"] == "asymmetric_sources_only"
    assert expected["unique_projectively"]

    result = phylogenetic_fermat_weber(
        case["trees"],
        weights=case["weights"],
        root_height=case["root_height"],
    )

    assert result["taxa"] == tuple(case["taxa"])
    assert result["pairs"] == tuple(map(tuple, case["pair_order"]))

    np.testing.assert_allclose(
        result["input_vectors"],
        expected["input_vectors"],
        rtol=0,
        atol=1e-8,
    )

    target = np.asarray(expected["distance_vector"], dtype=float)

    # Check the LP answer itself, modulo its additive gauge.
    np.testing.assert_allclose(
        result["optimization"]["x"],
        target - target.mean(),
        rtol=0,
        atol=1e-7,
    )

    # Independently check the actual reconstructed tree.
    tree = result["tree"]
    leaves = {leaf.name: leaf for leaf in tree.get_terminals()}
    actual = np.array([tree.distance(leaves[a], leaves[b]) for a, b in result["pairs"]])

    np.testing.assert_allclose(actual, target, rtol=0, atol=1e-7)

    expected_objective = (
        expected["objective_numerator"] / expected["objective_denominator"]
    )
    assert result["optimization"]["objective"] == pytest.approx(
        expected_objective, rel=1e-8, abs=1e-8
    )
    assert abs(result["optimization"]["duality_gap"]) < 1e-7

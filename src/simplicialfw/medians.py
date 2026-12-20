from __future__ import annotations

from typing import TypedDict

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import OptimizeResult, linprog

from simplicialfw.solver import (
    SimplicialFermatWeberResult,
    simplicial_fermat_weber,
    FloatArray,
    _read_points,
    _read_weights,
)


def tropical_fermat_weber(
    points: ArrayLike,
    weights: ArrayLike | None = None,
) -> SimplicialFermatWeberResult:
    return simplicial_fermat_weber(
        sources=points,
        destinations=points,
        source_weights=weights,
        destination_weights=weights,
    )


def hilbert_simplex_median(
    compositions: ArrayLike,
    weights: ArrayLike | None = None,
) -> tuple[FloatArray, SimplicialFermatWeberResult]:
    P = np.asarray(compositions, dtype=np.float64)
    if P.ndim != 2 or min(P.shape) == 0 or not np.isfinite(P).all() or np.any(P <= 0):
        raise ValueError("Expected a nonempty matrix of positive finite entries.")

    # np.log creates a new array, so centering in place is safe.
    logP = np.log(P)
    logP -= logP.mean(axis=1, keepdims=True)

    answer = tropical_fermat_weber(logP, weights)
    x = answer["x"]

    median = np.exp(x - x.max())
    median /= median.sum()

    return median, answer


# Additional import:
from scipy.sparse import vstack, csr_matrix


class RegularizedTropicalFermatWeberResult(TypedDict):
    x: FloatArray
    objective: float
    distances: FloatArray
    symmetric_optimum: float
    symmetric_excess: float
    regularizer: float
    regularization: float | None
    center: FloatArray
    hull_error: float
    primary_solver: OptimizeResult
    solver: OptimizeResult


def regularized_tropical_fermat_weber(
    points: ArrayLike,
    weights: ArrayLike | None = None,
    *,
    regularization: float | None = None,
    atol: float = 1e-7,
    rtol: float = 1e-9,
) -> RegularizedTropicalFermatWeberResult:
    """
    Select a symmetric tropical Fermat-Weber point in the max-tropical hull.

    Define:
        H(x) = sum_i weights[i] * (
            max(x - points[i]) - min(x - points[i])
        )

        R(x) = mean(x - center) - min(x - center)

    The center is obtained by centering the input rows, taking their
    coordinatewise maximum, and centering the resulting vector.

    Modes:
        regularization=None:
            First minimize H, then minimize R over the optimal set of H.
            This preserves the symmetric optimum up to solver tolerances.

        regularization > 0:
            Minimize H + regularization * R.
            Also solve the unregularized problem for diagnostics.

    Normalization:
        R = d_triangle(center, x) / dimension, using the paper's
        definition of d_triangle.

        For unit observation weights, the final appendix calculation
        of arXiv:2307.04465v1 gives the sufficient range

            0 < regularization < dimension

        for preserving the unregularized symmetric optimum.
        Do not apply this numerical bound unchanged to arbitrary weights.

    Results:
        objective:
            Recomputed symmetric objective H(x), excluding regularization.

        symmetric_excess:
            H(x) minus the first LP's optimal value.

        solver:
            Second LP's OptimizeResult. Its objective is R in
            lexicographic mode, and H + regularization * R otherwise.

        primary_solver:
            First LP's OptimizeResult, minimizing H.

    Input arrays are not modified. The returned x has approximately
    zero mean. Guarantees are subject to floating-point tolerances.
    """
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative.")
    if not np.isfinite(rtol) or rtol < 0:
        raise ValueError("rtol must be finite and nonnegative.")

    epsilon: float | None = None
    if regularization is not None:
        epsilon = float(regularization)
        if not np.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("regularization must be finite and strictly positive.")

    P = _read_points(points, "points")
    if P is None or P.shape[0] == 0:
        raise ValueError("Provide at least one point.")

    m, n = P.shape
    w = _read_weights(weights, m, "weights")

    # New arrays; caller-owned data are not modified.
    with np.errstate(over="ignore", invalid="ignore"):
        V = P - P.mean(axis=1, keepdims=True)
        center = V.max(axis=0)
        center -= center.mean()

    if not np.isfinite(V).all() or not np.isfinite(center).all():
        raise ValueError("Centering overflowed; rescale the input.")

    # Variables: [x (n), t (m), u (m), r (1)].
    #
    # All points and x are represented in the zero-mean gauge.
    #
    # Source constraints:
    #     -x_j - t_i <= -V[i, j]
    #
    # Destination constraints:
    #      x_j - u_i <= V[i, j]
    #
    # Regularizer constraints:
    #     -x_j - r <= -center[j]
    #
    # At an optimum:
    #     H(x) = w @ (t + u)
    #     R(x) = r
    #
    # Every inequality row has exactly two nonzeros.
    block_count = 2 * m + 1
    row_count = n * block_count
    variable_count = n + block_count

    index_dtype = (
        np.int32
        if max(2 * row_count, variable_count) <= np.iinfo(np.int32).max
        else np.int64
    )

    indices = np.empty((block_count, n, 2), dtype=index_dtype)
    indices[:, :, 0] = np.arange(n, dtype=index_dtype)
    indices[:, :, 1] = np.arange(n, variable_count, dtype=index_dtype)[:, None]

    data = np.empty((block_count, n, 2), dtype=np.float64)
    data[:, :, 1] = -1.0
    data[:m, :, 0] = -1.0
    data[m : 2 * m, :, 0] = 1.0
    data[-1, :, 0] = -1.0

    indptr = np.arange(row_count + 1, dtype=index_dtype)
    indptr *= 2

    A_ub = csr_matrix(
        (data.ravel(), indices.ravel(), indptr),
        shape=(row_count, variable_count),
    )

    b_ub = np.empty((block_count, n), dtype=np.float64)
    b_ub[:m] = -V
    b_ub[m : 2 * m] = V
    b_ub[-1] = -center
    b_ub = b_ub.ravel()

    # Gauge: mean(x) = 0.
    gauge = csr_matrix(
        (
            np.full(n, 1.0 / n, dtype=np.float64),
            np.arange(n, dtype=index_dtype),
            np.array([0, n], dtype=index_dtype),
        ),
        shape=(1, variable_count),
    )

    primary_cost = np.zeros(variable_count, dtype=np.float64)
    primary_cost[n : n + m] = w
    primary_cost[n + m : n + 2 * m] = w

    secondary_cost = np.zeros(variable_count, dtype=np.float64)
    secondary_cost[-1] = 1.0

    def solve(
        cost: FloatArray,
        A_eq: csr_matrix,
        b_eq: FloatArray,
        *,
        stage: str,
    ) -> OptimizeResult:
        result = linprog(
            cost,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(None, None),
            method="highs",
            options={
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
                "ipm_optimality_tolerance": 1e-10,
            },
        )
        if not result.success:
            raise RuntimeError(f"{stage} LP failed: {result.message}")
        return result

    # The regularizer variable r is unpenalized in this first LP.
    # Its constraints impose no restriction on x because r is free.
    primary = solve(
        primary_cost,
        gauge,
        np.zeros(1, dtype=np.float64),
        stage="Primary",
    )
    symmetric_optimum = float(primary.fun)

    if not np.isfinite(symmetric_optimum):
        raise RuntimeError("The primary LP returned a nonfinite objective.")

    if epsilon is None:
        # Restrict the second LP to the primary optimal face.
        A_eq = vstack(
            [gauge, csr_matrix(primary_cost[None, :])],
            format="csr",
        )
        b_eq = np.array(
            [0.0, symmetric_optimum],
            dtype=np.float64,
        )

        result = solve(
            secondary_cost,
            A_eq,
            b_eq,
            stage="Lexicographic",
        )
    else:
        cost = primary_cost.copy()
        cost[-1] = epsilon

        result = solve(
            cost,
            gauge,
            np.zeros(1, dtype=np.float64),
            stage="Regularized",
        )

    x = result.x[:n].copy()
    x -= x.mean()

    # Recompute geometric quantities rather than relying on epigraph
    # variables or solver.fun.
    with np.errstate(over="ignore", invalid="ignore"):
        delta = x - V
        distances = np.ptp(delta, axis=1)
        objective = float(w @ distances)

        center_delta = x - center
        regularizer = float(center_delta.mean() - center_delta.min())

    if (
        not np.isfinite(x).all()
        or not np.isfinite(distances).all()
        or not np.isfinite(objective)
        or not np.isfinite(regularizer)
    ):
        raise RuntimeError("Solution evaluation overflowed; rescale the input.")

    symmetric_excess = objective - symmetric_optimum
    objective_tolerance = atol + rtol * max(abs(objective), abs(symmetric_optimum))

    if symmetric_excess < -objective_tolerance:
        raise RuntimeError(
            "Recomputed objective is below the primary optimum beyond "
            "tolerance; check input scaling and LP tolerances."
        )

    if epsilon is None and symmetric_excess > objective_tolerance:
        raise RuntimeError(
            "Lexicographic solve changed the symmetric objective beyond "
            "tolerance; check input scaling and LP tolerances."
        )

    # Verify membership in the max-tropical hull without modifying x.
    #
    # The tropical projection is:
    #     pi(x)_j = max_i(V[i, j] + min_l(x_l - V[i, l])).
    offsets = delta.min(axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        projected = np.max(V + offsets[:, None], axis=0)
        hull_error = float(np.max(np.abs(projected - x)))

    if not np.isfinite(projected).all() or not np.isfinite(hull_error):
        raise RuntimeError("Tropical-hull verification overflowed.")

    hull_scale = max(
        float(np.max(np.abs(x))),
        float(np.max(np.abs(projected))),
    )
    if hull_error > atol + rtol * hull_scale:
        raise RuntimeError(
            "LP output is outside the max-tropical hull beyond tolerance. "
            "Check scaling and LP tolerances. A finite regularization "
            "coefficient may be too small relative to solver tolerances."
        )

    return {
        "x": x,
        "objective": objective,
        "distances": distances,
        "symmetric_optimum": symmetric_optimum,
        "symmetric_excess": symmetric_excess,
        "regularizer": regularizer,
        "regularization": epsilon,
        "center": center,
        "hull_error": hull_error,
        "primary_solver": primary,
        "solver": result,
    }

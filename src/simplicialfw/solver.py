from __future__ import annotations

from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import OptimizeResult, linprog
from scipy.sparse import csr_matrix


FloatArray: TypeAlias = NDArray[np.float64]


class SimplicialFermatWeberResult(TypedDict):
    x: FloatArray
    objective: float
    source_distances: FloatArray
    destination_distances: FloatArray
    source_flow: FloatArray
    destination_flow: FloatArray
    dual_objective: float
    duality_gap: float
    solver: OptimizeResult


def _read_points(
    points: ArrayLike | None,
    name: str,
) -> FloatArray | None:
    if points is None:
        return None

    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError(f"{name} must have shape (m, n), with n >= 1.")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _read_weights(
    weights: ArrayLike | None,
    size: int,
    name: str,
) -> FloatArray:
    if weights is None:
        return np.ones(size, dtype=np.float64)

    array = np.asarray(weights, dtype=np.float64)
    if array.shape != (size,) or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(
            f"{name} must have shape ({size},) and positive finite entries."
        )
    return array


def _distances(
    points: FloatArray,
    x: FloatArray,
    lam: FloatArray,
    *,
    from_points: bool,
) -> FloatArray:
    # Only one point-sized temporary; never modify the input.
    delta = x - points if from_points else points - x
    return delta @ lam - delta.min(axis=1)


def simplicial_fermat_weber(
    sources: ArrayLike | None = None,
    destinations: ArrayLike | None = None,
    *,
    source_weights: ArrayLike | None = None,
    destination_weights: ArrayLike | None = None,
    lam: ArrayLike | None = None,
) -> SimplicialFermatWeberResult:
    """
    Minimize weighted directed simplicial distances.

    d_lam(a, b) = lam @ (b - a) - min(b - a).

    Returns one minimizer with lam @ x approximately zero,
    distances, dual flows, and the underlying HiGHS result.
    Input arrays are not modified.
    """
    shared_points = sources is not None and sources is destinations

    S = _read_points(sources, "sources")
    D = S if shared_points else _read_points(destinations, "destinations")

    if S is None and D is None:
        raise ValueError("Provide at least one source or destination.")

    n = S.shape[1] if S is not None else D.shape[1]
    if S is not None and D is not None and S.shape[1] != D.shape[1]:
        raise ValueError("Sources and destinations must have the same dimension.")

    if S is None:
        S = np.empty((0, n), dtype=np.float64)
    if D is None:
        D = np.empty((0, n), dtype=np.float64)

    m, k = S.shape[0], D.shape[0]
    p = m + k
    if p == 0:
        raise ValueError("Provide at least one source or destination.")

    if lam is None:
        lam_array = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        lam_array = np.asarray(lam, dtype=np.float64)
        if (
            lam_array.shape != (n,)
            or not np.isfinite(lam_array).all()
            or np.any(lam_array <= 0)
        ):
            raise ValueError("lam must have n finite, strictly positive entries.")

        total = lam_array.sum()
        if not np.isclose(total, 1.0, rtol=1e-10, atol=1e-12):
            raise ValueError("lam must sum to one.")
        lam_array = lam_array / total

    w = _read_weights(source_weights, m, "source_weights")
    omega = _read_weights(destination_weights, k, "destination_weights")

    # Center once if both collections are the same object.
    S = S - (S @ lam_array)[:, None]
    D = S if shared_points else D - (D @ lam_array)[:, None]

    # Variables: [x (n), t (m), u (k)].
    #
    # Source rows:      -x_j - t_s <= -S[s, j]
    # Destination rows:  x_j - u_d <=  D[d, j]
    #
    # Every row has exactly two nonzeros, already in column order.
    count = n * p
    source_count = n * m
    variable_count = n + p

    index_dtype = (
        np.int32
        if max(2 * count, variable_count) <= np.iinfo(np.int32).max
        else np.int64
    )

    indices = np.empty((p, n, 2), dtype=index_dtype)
    indices[:, :, 0] = np.arange(n, dtype=index_dtype)
    indices[:, :, 1] = np.arange(n, variable_count, dtype=index_dtype)[:, None]

    data = np.empty((count, 2), dtype=np.float64)
    data[:, 1] = -1.0
    data[:source_count, 0] = -1.0
    data[source_count:, 0] = 1.0

    indptr = np.arange(count + 1, dtype=index_dtype)
    indptr *= 2

    A_ub = csr_matrix(
        (data.ravel(), indices.ravel(), indptr),
        shape=(count, variable_count),
    )

    b_ub = np.empty(count, dtype=np.float64)
    np.negative(S, out=b_ub[:source_count].reshape(m, n))
    b_ub[source_count:].reshape(k, n)[:] = D

    c = np.empty(variable_count, dtype=np.float64)
    c[:n] = 0.0
    c[n : n + m] = w
    c[n + m :] = omega

    A_eq = csr_matrix(
        (
            lam_array,
            np.arange(n, dtype=index_dtype),
            np.array([0, n], dtype=index_dtype),
        ),
        shape=(1, variable_count),
    )

    result = linprog(
        c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=np.zeros(1),
        bounds=(None, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"LP failed: {result.message}")

    x = result.x[:n].copy()
    x -= lam_array @ x

    source_distances = _distances(S, x, lam_array, from_points=True)
    destination_distances = _distances(D, x, lam_array, from_points=False)
    objective = float(w @ source_distances + omega @ destination_distances)

    # The equality RHS is zero, and all variables are free.
    marginals = result.ineqlin.marginals
    dual_objective = float(b_ub @ marginals)

    multipliers = -marginals
    source_flow = multipliers[:source_count].reshape(m, n)
    destination_flow = multipliers[source_count:].reshape(k, n).T

    return {
        "x": x,
        "objective": objective,
        "source_distances": source_distances,
        "destination_distances": destination_distances,
        "source_flow": source_flow,
        "destination_flow": destination_flow,
        "dual_objective": dual_objective,
        "duality_gap": objective - dual_objective,
        "solver": result,
    }

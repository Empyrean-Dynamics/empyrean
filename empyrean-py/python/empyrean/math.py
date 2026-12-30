"""Covariance and mixture math primitives.

Public Python wrappers for the 6-dimensional state-covariance utilities
exposed by the engine: dominant-eigenvector extraction (used wherever
you need the principal axis of an uncertainty ellipsoid) and Gaussian
mixture splitting along that axis (the building block of the AGM
uncertainty propagation method).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import numpy as np


class GaussianSplitRefusal(str, enum.Enum):
    """What the engine's splitter refused in the input of
    :func:`split_gaussian`."""

    INVALID_K = "invalid_k"
    """``k`` was zero: a split must produce at least one component."""
    K_ABOVE_LIBRARY = "k_above_library"
    """``k`` exceeds the splitting library's widest entry (``max``)."""
    INVALID_DIRECTION = "invalid_direction"
    """The split direction is the zero vector or holds a NaN or infinity."""
    NON_FINITE_INPUT = "non_finite_input"
    """The mean or the covariance holds a NaN or infinity."""
    NEGATIVE_VARIANCE_ALONG_DIRECTION = "negative_variance_along_direction"
    """The covariance has negative variance along the split direction."""
    DEGENERATE_VARIANCE_ALONG_DIRECTION = "degenerate_variance_along_direction"
    """The variance along the split direction is too small to deflate by
    without overflow."""


class GaussianSplitError(ValueError):
    """:func:`split_gaussian` refused its input.

    Attributes
    ----------
    kind : GaussianSplitRefusal
        Which refusal.
    k : int
        The ``k`` requested, set for ``K_ABOVE_LIBRARY``, else 0.
    max : int
        The widest split the library has, set for ``K_ABOVE_LIBRARY``, else 0.
    """

    def __init__(self, kind: GaussianSplitRefusal, k: int, max: int, message: str) -> None:
        super().__init__(message)
        self.kind = kind
        self.k = k
        self.max = max


@dataclass(frozen=True)
class MixtureComponent:
    """One weighted component of a 6D Gaussian mixture.

    Returned by :func:`split_gaussian`.

    Attributes
    ----------
    weight : float
        Component weight (sum across components is 1.0).
    mean : numpy.ndarray
        6-element mean vector.
    covariance : numpy.ndarray
        6 × 6 covariance matrix.
    """

    weight: float
    mean: np.ndarray
    covariance: np.ndarray


def eigenvector_max_6x6(matrix: np.ndarray) -> tuple[float, np.ndarray]:
    """Dominant eigenvalue / eigenvector of a 6 × 6 symmetric matrix.

    Parameters
    ----------
    matrix : numpy.ndarray
        6 × 6 symmetric (covariance-like) matrix.

    Returns
    -------
    eigenvalue : float
        Largest eigenvalue.
    eigenvector : numpy.ndarray
        Corresponding 6-element unit eigenvector.
    """
    from empyrean._empyrean_rs import _eigenvector_max_6x6

    arr = np.ascontiguousarray(matrix, dtype=np.float64)
    if arr.shape != (6, 6):
        raise ValueError(f"matrix must be 6x6, got shape {arr.shape}")
    eigenvalue, eigenvector = _eigenvector_max_6x6(arr)
    return float(eigenvalue), np.asarray(eigenvector, dtype=np.float64)


def split_gaussian(
    mean: np.ndarray,
    covariance: np.ndarray,
    k: int,
) -> list[MixtureComponent]:
    """Split a 6D Gaussian into ``k`` weighted components along the
    dominant eigenvector of the covariance.

    The split direction is the principal axis of the input covariance
    (the engine's adaptive Gaussian-mixture splitter), and the split is the
    engine's own: the same mixture the Rust wrapper and the C ABI return.

    Parameters
    ----------
    mean : numpy.ndarray
        6-element mean vector of the input distribution.
    covariance : numpy.ndarray
        6 × 6 covariance of the input distribution.
    k : int
        Number of mixture components. Must be ≥ 1 and at most the splitting
        library's widest entry.

    Returns
    -------
    list[MixtureComponent]
        ``k`` weighted components (unequal weights, from the engine's
        tabulated split) whose mixture has the input mean and covariance.

    Raises
    ------
    GaussianSplitError
        The engine refused the input; ``.kind`` names which refusal (a ``k`` of
        zero or above the library, a non-finite input, a covariance with no
        usable variance along the split direction).
    """
    from empyrean._empyrean_rs import _split_gaussian

    if k < 0:
        raise ValueError(f"k must be a non-negative integer, got {k}")

    mean_arr = np.ascontiguousarray(mean, dtype=np.float64)
    cov_arr = np.ascontiguousarray(covariance, dtype=np.float64)
    if mean_arr.shape != (6,):
        raise ValueError(f"mean must have shape (6,), got {mean_arr.shape}")
    if cov_arr.shape != (6, 6):
        raise ValueError(f"covariance must be 6x6, got shape {cov_arr.shape}")

    result = _split_gaussian(mean_arr, cov_arr, k)
    refusal = result["refusal"]
    if refusal is not None:
        raise GaussianSplitError(
            GaussianSplitRefusal(refusal["kind"]),
            int(refusal["k"]),
            int(refusal["max"]),
            refusal["message"],
        )
    weights = np.asarray(result["weights"], dtype=np.float64)
    means = np.asarray(result["means"], dtype=np.float64)
    covs = np.asarray(result["covariances"], dtype=np.float64)

    return [
        MixtureComponent(
            weight=float(weights[i]),
            mean=means[i].copy(),
            covariance=covs[i].copy(),
        )
        for i in range(k)
    ]

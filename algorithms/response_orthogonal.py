"""Local closed-loop response decomposition; no stability or global novelty claim."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ResponseProjection:
    coefficients: np.ndarray
    explained: np.ndarray
    remainder: np.ndarray
    rank: int
    singular_values: np.ndarray
    normal_equation_error: float
    unexplained_fraction: float | None


def project_response(basis, target, *, weights=None, rtol=1e-8):
    """Minimum-norm weighted least squares in measured response space.

    Columns of basis are closed-loop response derivatives, not action vectors.
    Rank truncation orthogonalizes against the retained numerical subspace.
    """
    basis, target = np.asarray(basis, dtype=float), np.asarray(target, dtype=float)
    if basis.ndim != 2 or target.shape != (basis.shape[0],) or not basis.size:
        raise ValueError("Expected a nonempty response matrix and matching vector")
    if not np.isfinite(basis).all() or not np.isfinite(target).all():
        raise ValueError("Response data must be finite")
    if not np.isfinite(rtol) or not 0 < rtol < 1:
        raise ValueError("rtol must be between zero and one")
    weights = np.ones_like(target) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != target.shape or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Weights must be finite and strictly positive")
    root = np.sqrt(weights)
    matrix, vector = basis * root[:, None], target * root
    u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    keep = singular > rtol * singular[0] if singular[0] > 0 else np.zeros_like(singular, bool)
    coefficients = vh[keep].T @ ((u[:, keep].T @ vector) / singular[keep])
    explained = basis @ coefficients
    remainder = target - explained
    total = float(vector @ vector)
    remaining = float((remainder * root) @ (remainder * root))
    return ResponseProjection(
        coefficients,
        explained,
        remainder,
        int(keep.sum()),
        singular,
        float(np.linalg.norm(matrix.T @ (remainder * root))),
        remaining / total if total > np.finfo(float).eps else None,
    )


def split_action(raw, basis, coefficients):
    """Transfer a simple function without changing the composed correction.

    Clip the sum once downstream. Separate branch clipping breaks preservation.
    """
    raw, basis, coefficients = map(np.asarray, (raw, basis, coefficients))
    if basis.shape[:-1] != raw.shape or basis.shape[-1:] != coefficients.shape:
        raise ValueError("Action basis must have shape (*action.shape, n_coefficients)")
    simple = basis @ coefficients
    return simple, raw - simple


def select_pruning(candidates, *, max_relative_error=0.1):
    """Calibration-only minimax selection; keep the teacher when no fit qualifies.

    Each candidate reports per-model *squared* relative response errors and
    task-quality checks. This gate is empirical, not a safety certificate.
    """
    if not np.isfinite(max_relative_error) or max_relative_error < 0:
        raise ValueError("Pruning threshold must be finite and nonnegative")
    qualified = []
    for candidate in candidates:
        errors = np.asarray(candidate["relative_errors"], dtype=float)
        if not errors.size or not np.isfinite(errors).all() or (errors < 0).any():
            continue
        if candidate["quality_passed"] and errors.max() <= max_relative_error:
            qualified.append((float(errors.max()), candidate["name"]))
    if not qualified:
        return {
            "prune": False,
            "selected": "teacher",
            "reason": "No calibration candidate meets the model-wise response and quality limits",
        }
    return {
        "prune": True,
        "selected": min(qualified)[1],
        "calibration_worst_relative_error": min(qualified)[0],
    }


def consolidated_action(raw, basis, coefficients, *, keep_neural):
    """Canonical execution avoids roundoff from adding/subtracting the transfer.

    Keep the neural branch: execute the original total exactly. Prune it:
    execute only the absorbed simple controller. Saturation remains downstream.
    """
    raw = np.asarray(raw)
    simple, _ = split_action(raw, basis, coefficients)
    return raw.copy() if keep_neural else simple

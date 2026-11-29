"""Response equivalence differs from action matching; projection has local scope."""

import numpy as np
import pytest

from algorithms.response_orthogonal import project_response, split_action


def test_closed_loop_equivalence_can_be_invisible_in_action_space():
    plant = np.array([[5.0, 1.0]])
    simple = np.array([[1.0], [0.0]])
    teacher = np.array([0.0, 1.0])
    action_fit = project_response(simple, teacher)
    response_fit = project_response(plant @ simple, plant @ teacher)
    assert action_fit.coefficients[0] == pytest.approx(0.0)
    assert response_fit.coefficients[0] == pytest.approx(0.2)
    assert np.linalg.norm(plant @ (teacher - simple @ action_fit.coefficients)) == 1.0
    np.testing.assert_allclose(response_fit.remainder, 0, atol=1e-12)


def test_weighted_projection_normal_equation_and_pythagorean_identity():
    rng = np.random.default_rng(7)
    matrix, target = rng.normal(size=(30, 4)), rng.normal(size=30)
    weights = np.linspace(0.2, 3, 30)
    fit = project_response(matrix, target, weights=weights)
    np.testing.assert_allclose(matrix.T @ (weights * fit.remainder), 0, atol=1e-12)
    assert np.dot(weights, target**2) == pytest.approx(
        np.dot(weights, fit.explained**2 + fit.remainder**2)
    )
    assert 0 <= fit.unexplained_fraction <= 1


def test_rank_deficiency_uses_minimum_norm_and_zero_response_is_unresolved():
    fit = project_response(np.array([[1.0, 1.0], [2.0, 2.0]]), [1.0, 2.0])
    assert fit.rank == 1
    np.testing.assert_allclose(fit.coefficients, [0.5, 0.5])
    assert project_response(np.zeros((3, 2)), np.zeros(3)).unexplained_fraction is None


def test_absorbing_simple_part_preserves_total_before_shared_clipping():
    rng = np.random.default_rng(5)
    raw, basis, coeff = rng.normal(size=(12, 3)), rng.normal(size=(12, 3, 2)), np.array([2, -1])
    simple, remainder = split_action(raw, basis, coeff)
    np.testing.assert_allclose(simple + remainder, raw, atol=1e-14)
    np.testing.assert_allclose(np.clip(simple + remainder, -0.05, 0.05), np.clip(raw, -0.05, 0.05))


def test_pooling_models_does_not_imply_each_model_can_be_matched():
    fit = project_response([[5], [2]], [1, 4])
    assert fit.coefficients[0] == pytest.approx(13 / 29)
    assert np.max(np.abs(fit.remainder)) > 1
    assert fit.normal_equation_error < 1e-12


@pytest.mark.parametrize("weights", [[-1, 1], [0, 1], [1, np.nan]])
def test_nonpositive_or_nonfinite_weights_are_rejected(weights):
    with pytest.raises(ValueError, match="Weights"):
        project_response([[1], [2]], [1, 2], weights=weights)


def test_pruning_requires_every_model_and_actual_quality():
    from algorithms.response_orthogonal import select_pruning

    candidates = [
        {"name": "bad_model", "relative_errors": [0.01, 0.2], "quality_passed": True},
        {"name": "bad_quality", "relative_errors": [0.01, 0.02], "quality_passed": False},
        {"name": "accepted", "relative_errors": [0.04, 0.03], "quality_passed": True},
    ]
    assert select_pruning(candidates)["selected"] == "accepted"
    assert not select_pruning(candidates[:2])["prune"]


def test_unknown_or_zero_teacher_response_cannot_justify_pruning():
    from algorithms.response_orthogonal import select_pruning

    assert not select_pruning(
        [{"name": "unknown", "relative_errors": [np.nan], "quality_passed": True}]
    )["prune"]


def test_canonical_composition_preserves_float32_bits_when_cancellation_does_not():
    from algorithms.response_orthogonal import consolidated_action

    raw = np.array([[1e-7, -1e-7]], dtype=np.float32)
    basis = np.full((1, 2, 1), 10000, dtype=np.float32)
    coeff = np.array([1], dtype=np.float32)
    simple, remainder = split_action(raw, basis, coeff)
    assert not np.array_equal(simple + remainder, raw)
    assert np.array_equal(consolidated_action(raw, basis, coeff, keep_neural=True), raw)

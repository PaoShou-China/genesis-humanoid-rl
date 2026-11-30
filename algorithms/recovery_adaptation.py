"""Evidence-limited diagnosis and cost-aware recovery intervention selection.

These routines do not infer physical impossibility from a failed search, and
prediction mismatch alone is never labeled an identified parameter change.
"""

from dataclasses import dataclass
import math

import numpy as np


def finite_array(value, *, ndim=None):
    value = np.asarray(value, dtype=float)
    if (ndim is not None and value.ndim != ndim) or not np.isfinite(value).all():
        raise ValueError("Expected a finite array with the declared dimension")
    return value


def history_features(states, actions, context, history=2):
    """Causal transition features; callers supply one uninterrupted episode.

    Row t contains states/actions/context through t, and predicts state[t+1].
    Known external force is context for simulator diagnosis, never a policy input.
    """
    s, a, c = [finite_array(v, ndim=2) for v in (states, actions, context)]
    if type(history) is not int or history < 1:
        raise ValueError("history must be a positive integer")
    if len(s) != len(a) + 1 or len(c) != len(a) or len(a) < history:
        raise ValueError("A history needs T+1 states and T actions/context, without resets")
    z = np.concatenate([s[:-1], a, c], axis=1)
    x = np.stack([z[t - history + 1 : t + 1].ravel() for t in range(history - 1, len(a))])
    return x, s[history:] - s[history - 1 : -1]


@dataclass
class HistoryPredictor:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    output_scale: np.ndarray
    error_threshold: float
    support_threshold: float
    action_excitation: float

    @classmethod
    def fit(cls, x, y, calibration_x, calibration_y, actions, *, ridge=0.01, quantile=0.99):
        """Fit and calibrate on separate episode sets; thresholds are empirical."""
        x, y, cx, cy, actions = [
            finite_array(v, ndim=2) for v in (x, y, calibration_x, calibration_y, actions)
        ]
        if (
            len(x) != len(y)
            or len(cx) != len(cy)
            or x.shape[1] != cx.shape[1]
            or y.shape[1] != cy.shape[1]
            or min(len(x), len(cx), len(actions)) < 2
        ):
            raise ValueError("Incompatible training/calibration arrays")
        if not math.isfinite(ridge) or ridge <= 0 or not 0 < quantile < 1:
            raise ValueError("Invalid ridge or calibration quantile")
        mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
        z = (x - mean) / scale
        design = np.column_stack([np.ones(len(z)), z])
        penalty = np.eye(design.shape[1]) * ridge
        penalty[0, 0] = 0
        weights = np.linalg.solve(design.T @ design + penalty, design.T @ y)
        output_scale = np.maximum(y.std(0), 1e-4)
        cz = (cx - mean) / scale
        error = np.sqrt(
            np.mean(
                ((cy - np.column_stack([np.ones(len(cz)), cz]) @ weights) / output_scale) ** 2,
                axis=1,
            )
        )
        # A coordinate-wise support guard intentionally rejects extrapolation.
        support = np.max(np.abs(cz), axis=1)
        singular = np.linalg.svd(actions - actions.mean(0), compute_uv=False)
        excitation = (
            float(singular[-1] / np.sqrt(len(actions)))
            if (len(actions) >= actions.shape[1] and len(singular) == actions.shape[1])
            else 0.0
        )
        return cls(
            mean,
            scale,
            weights,
            output_scale,
            max(float(np.quantile(error, quantile)), 1e-6),
            max(float(np.quantile(support, quantile)), 1.0),
            excitation,
        )

    def assess(self, x, y, *, minimum_samples=16, minimum_excitation=1e-4):
        x, y = finite_array(x, ndim=2), finite_array(y, ndim=2)
        if (
            x.shape[1:] != self.mean.shape
            or len(x) != len(y)
            or y.shape[1] != len(self.output_scale)
        ):
            raise ValueError("Prediction dimensions differ from fitted model")
        if len(x) == 0:
            return {"status": "unknown", "reason": "empty_history"}
        z = (x - self.mean) / self.scale
        supported = np.max(np.abs(z), axis=1) <= self.support_threshold
        errors = np.sqrt(
            np.mean(
                ((y - np.column_stack([np.ones(len(z)), z]) @ self.weights) / self.output_scale)
                ** 2,
                axis=1,
            )
        )
        report = {
            "samples": len(x),
            "supported_samples": int(supported.sum()),
            "action_excitation": self.action_excitation,
            "threshold": self.error_threshold,
        }
        if supported.sum() < minimum_samples or self.action_excitation < minimum_excitation:
            return report | {"status": "unknown", "reason": "coverage_or_excitation"}
        rate = float(np.mean(errors[supported] > self.error_threshold))
        # Repeated exceedances flag mismatch, not causal identification.
        return report | {
            "status": "model_mismatch" if rate > 0.2 else "compatible",
            "exceedance_rate": rate,
            "reason": "empirical_prediction_check",
        }


def compare_model_hypotheses(assessments, *, reference):
    """Conditional finite-family discrimination, never an unrestricted cause claim.

    All hypotheses must have supported histories. A single compatible model
    with every alternative mismatching is empirical separating evidence.
    Overlap, missing coverage and an incomplete family require abstention.
    """
    if reference not in assessments or not assessments:
        raise ValueError("A declared reference hypothesis is required")
    statuses = {name: value["status"] for name, value in assessments.items()}
    if any(value not in {"compatible", "model_mismatch", "unknown"} for value in statuses.values()):
        raise ValueError("Invalid hypothesis status")
    compatible = [name for name, value in statuses.items() if value == "compatible"]
    supported = None
    if len(assessments) >= 2 and "unknown" not in statuses.values() and len(compatible) == 1:
        supported = compatible[0]
    return {
        "supported_candidate": supported,
        "candidate_change_evidence": supported is not None and supported != reference,
        "reason": "separated_empirical_hypotheses" if supported else "ambiguous_or_unsupported",
        "causal_identification_claimed": False,
    }


def diagnose(
    *, policy_success, model_status, same_budget_witness=False, expanded_budget_witness=False
):
    """A witness must be replayed under identical physics/state/limits.

    A same-budget witness establishes a policy gap at that case even if the
    predictive model also mismatches. An expanded witness is not a lower-budget
    infeasibility certificate. Unknown is a first-class outcome.
    """
    if model_status not in {"unknown", "compatible", "model_mismatch"}:
        raise ValueError("Unknown prediction assessment")
    signals = []
    if model_status == "model_mismatch":
        signals.append("model_mismatch")
    if not policy_success and same_budget_witness:
        signals.append("policy_gap")
    if not policy_success and not same_budget_witness and expanded_budget_witness:
        signals.append("authority_candidate")
    if not signals:
        signals = ["policy_success" if policy_success else "unknown"]
    return {
        "signals": signals,
        "physical_impossibility_claimed": False,
        "dynamics_change_identified": False,
    }


def evidence_tilt(base, success, witnesses, *, kl_budget=0.15, exploration=0.2):
    """Tilt toward witnessed policy gaps, retaining support for unknown cases.

    This is a simple evidence-conditioned sampling baseline inspired by TILT;
    it is not a reproduction of the user's original TILT implementation.
    """
    p, s, w = [finite_array(v, ndim=1) for v in (base, success, witnesses)]
    if len(p) == 0 or p.shape != s.shape or p.shape != w.shape or np.any(p <= 0):
        raise ValueError("Positive base probabilities and matching vectors required")
    if np.any((s < 0) | (s > 1) | (w < 0) | (w > 1)):
        raise ValueError("Success and witness values must lie in [0,1]")
    if not math.isfinite(kl_budget) or kl_budget < 0 or not 0 < exploration <= 1:
        raise ValueError("Invalid KL budget or exploration floor")
    p = p / p.sum()
    score = (1 - s) * w

    def distribution(beta):
        logits = np.log(p) + beta * score
        tilted = np.exp(logits - logits.max())
        return exploration * p + (1 - exploration) * tilted / tilted.sum()

    lo, hi = 0.0, 100.0
    for _ in range(70):
        mid = (lo + hi) / 2
        q = distribution(mid)
        if float(np.sum(q * np.log(q / p))) <= kl_budget:
            lo = mid
        else:
            hi = mid
    return distribution(lo)


def select_intervention(
    baseline, candidates, *, cost_weight=0.01, delta=0.05, independent_cases=False
):
    """Paired independent-case outcomes, simultaneous Hoeffding lower bounds.

    Candidate selection uses development cases only; reported bounds assume
    independent case draws and frozen candidates. Correlated banks are
    descriptive only. Unknown/negative lower benefits lead to abstention.
    """
    base = finite_array(baseline, ndim=1)
    if len(base) < 2 or np.any((base < 0) | (base > 1)):
        raise ValueError("At least two bounded baseline outcomes required")
    if not 0 < delta < 1 or not math.isfinite(cost_weight) or cost_weight < 0:
        raise ValueError("Invalid confidence/cost configuration")
    radius = math.sqrt(2 * math.log(max(1, len(candidates)) / delta) / len(base))
    reports = []
    for name, candidate in candidates.items():
        values = finite_array(candidate["success"], ndim=1)
        cost = candidate["extra_cost"]
        if values.shape != base.shape or np.any((values < 0) | (values > 1)):
            raise ValueError("Paired outcome vectors must match and lie in [0,1]")
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Extra cost must be finite and nonnegative")
        gain = float(np.mean(values - base))
        lower = gain - radius - cost_weight * cost
        reports.append(
            {"name": name, "paired_gain": gain, "extra_cost": cost, "lower_net_gain": lower}
        )
    best = max(reports, key=lambda r: r["lower_net_gain"], default=None)
    return {
        "selected": best["name"]
        if independent_cases and best and best["lower_net_gain"] > 0
        else "abstain",
        "candidates": reports,
        "radius": radius,
        "bounds_applicable": independent_cases,
        "assumptions": "Frozen candidates and independent paired development cases",
    }

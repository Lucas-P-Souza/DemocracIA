import random
from collections.abc import Sequence
from dataclasses import dataclass


def passes_gate(best_rerank_score: float | None, threshold: float) -> bool:
    if best_rerank_score is None:
        return False
    return best_rerank_score >= threshold


@dataclass(frozen=True)
class GatePoint:
    threshold: float
    answerable_pass_rate: float
    trap_block_rate: float

    @property
    def balanced_accuracy(self) -> float:
        return (self.answerable_pass_rate + self.trap_block_rate) / 2


def evaluate_gate(
    answerable_scores: Sequence[float], trap_scores: Sequence[float], threshold: float
) -> GatePoint:
    passed = sum(passes_gate(s, threshold) for s in answerable_scores)
    blocked = sum(not passes_gate(s, threshold) for s in trap_scores)
    return GatePoint(
        threshold=threshold,
        answerable_pass_rate=passed / len(answerable_scores) if answerable_scores else 1.0,
        trap_block_rate=blocked / len(trap_scores) if trap_scores else 1.0,
    )


def calibrate_gate(answerable_scores: Sequence[float], trap_scores: Sequence[float]) -> GatePoint:
    """Pick the threshold maximizing balanced accuracy between answerable and trap queries.

    Candidates are midpoints between consecutive observed scores, so the chosen threshold
    does not sit exactly on a single evaluation sample. Ties favor the lowest threshold,
    which minimizes false abstentions.
    """
    observed = sorted(set(answerable_scores) | set(trap_scores))
    if not observed:
        raise ValueError("Gate calibration requires at least one score.")
    candidates = [observed[0]] + [(a + b) / 2 for a, b in zip(observed, observed[1:], strict=False)]
    points = [evaluate_gate(answerable_scores, trap_scores, t) for t in candidates]
    return max(points, key=lambda p: (p.balanced_accuracy, -p.threshold))


@dataclass(frozen=True)
class HoldoutFold:
    calibration: GatePoint
    held_out: GatePoint


def _halves(scores: Sequence[float], rng: random.Random) -> tuple[list[float], list[float]]:
    shuffled = list(scores)
    rng.shuffle(shuffled)
    middle = (len(shuffled) + 1) // 2
    return shuffled[:middle], shuffled[middle:]


def calibrate_gate_holdout(
    answerable_scores: Sequence[float], trap_scores: Sequence[float], seed: int = 42
) -> list[HoldoutFold]:
    """Two-fold held-out check of `calibrate_gate`.

    Each class is split in two random halves; the threshold calibrated on one half is
    scored on the other, in both directions. In-sample accuracy overstates how the
    threshold generalizes to new questions, the held-out one does not.
    """
    if len(answerable_scores) < 2 or len(trap_scores) < 2:
        raise ValueError("Held-out calibration needs at least two scores per class.")
    rng = random.Random(seed)
    answerable_a, answerable_b = _halves(answerable_scores, rng)
    trap_a, trap_b = _halves(trap_scores, rng)
    folds: list[HoldoutFold] = []
    half_a, half_b = (answerable_a, trap_a), (answerable_b, trap_b)
    for train, test in ((half_a, half_b), (half_b, half_a)):
        chosen = calibrate_gate(*train)
        folds.append(HoldoutFold(chosen, evaluate_gate(*test, chosen.threshold)))
    return folds

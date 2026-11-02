from __future__ import annotations

import random
from typing import Any

from pydantic import BaseModel, Field


class GameQuestion(BaseModel):
    id: str
    masked_text: str
    original_text: str
    correct_candidate: str
    theme: str
    source: dict[str, Any] = Field(default_factory=dict)
    approved: bool = False


class RoundRecord(BaseModel):
    round_index: int
    question_id: str
    theme: str
    guessed_candidate: str
    correct_candidate: str
    is_correct: bool


class GameState(BaseModel):
    total_rounds: int = 10
    current_round: int = 0
    score: int = 0
    history: list[RoundRecord] = Field(default_factory=list)
    is_finished: bool = False

    def record_guess(
        self,
        question: GameQuestion,
        guessed_slug: str,
    ) -> RoundRecord:
        is_correct = bool(guessed_slug == question.correct_candidate)
        if is_correct:
            self.score += 1

        record = RoundRecord(
            round_index=self.current_round + 1,
            question_id=question.id,
            theme=question.theme,
            guessed_candidate=guessed_slug,
            correct_candidate=question.correct_candidate,
            is_correct=is_correct,
        )
        self.history.append(record)
        self.current_round += 1

        if self.current_round >= self.total_rounds:
            self.is_finished = True

        return record

    def get_theme_breakdown(self) -> dict[str, dict[str, int]]:
        breakdown: dict[str, dict[str, int]] = {}
        for rec in self.history:
            if rec.theme not in breakdown:
                breakdown[rec.theme] = {"correct": 0, "total": 0}
            breakdown[rec.theme]["total"] += 1
            if rec.is_correct:
                breakdown[rec.theme]["correct"] += 1
        return breakdown


def select_game_questions(
    questions: list[GameQuestion],
    num_questions: int = 10,
    seed: int | None = None,
) -> list[GameQuestion]:
    approved = [q for q in questions if q.approved]
    if not approved:
        approved = list(questions)

    if not approved:
        return []

    rng = random.Random(seed)
    by_candidate: dict[str, list[GameQuestion]] = {}
    for q in approved:
        by_candidate.setdefault(q.correct_candidate, []).append(q)

    for cand in by_candidate:
        rng.shuffle(by_candidate[cand])

    selected: list[GameQuestion] = []
    candidates = list(by_candidate.keys())
    rng.shuffle(candidates)

    while len(selected) < num_questions:
        added_in_pass = False
        for cand in candidates:
            if by_candidate[cand] and len(selected) < num_questions:
                selected.append(by_candidate[cand].pop())
                added_in_pass = True
        if not added_in_pass:
            break

    rng.shuffle(selected)
    return selected

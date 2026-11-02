from __future__ import annotations

import re
from typing import Any

IDENTITY_LEAK_PATTERNS = [
    r"\bmeu\s+governo\b",
    r"\bnosso\s+governo\b",
    r"\bno\s+meu\s+mandato\b",
    r"\bno\s+nosso\s+mandato\b",
    r"\bquando\s+fui\s+presidente\b",
    r"\bquando\s+fui\s+governador\b",
    r"\bquando\s+governei\b",
    r"\bquando\s+governamos\b",
    r"\bmeu\s+partido\b",
    r"\bnosso\s+partido\b",
    r"\bminas\s+gerais\b",
    r"\bgoverno\s+de\s+minas\b",
    r"\bcidade\s+administrativa\b",
    r"\bpal[aá]cio\s+do\s+planalto\b",
    r"\bsenador\s+pelo\s+rio\b",
    r"\brio\s+de\s+janeiro\b",
    r"\bbolsa\s+fam[ií]lia\b",
    r"\baux[ií]lio\s+brasil\b",
    r"\bminha\s+casa\s+minha\s+vida\b",
]


def mask_entities(text: str, candidates: list[dict[str, Any]]) -> str:
    masked = text

    party_terms: set[str] = set()
    candidate_terms: set[str] = set()
    number_terms: set[str] = set()

    for cand in candidates:
        if cand.get("party"):
            party_terms.add(str(cand["party"]).strip())
        if cand.get("party_acronym"):
            party_terms.add(str(cand["party_acronym"]).strip())

        if cand.get("name"):
            candidate_terms.add(str(cand["name"]).strip())
        if cand.get("ballot_name"):
            candidate_terms.add(str(cand["ballot_name"]).strip())
        for alias in cand.get("aliases", []):
            candidate_terms.add(str(alias).strip())

        if cand.get("number") is not None:
            number_terms.add(str(cand["number"]).strip())

    sorted_candidates = sorted(candidate_terms, key=len, reverse=True)
    for term in sorted_candidates:
        if not term:
            continue
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        masked = pattern.sub("[CANDIDATO]", masked)

    sorted_parties = sorted(party_terms, key=len, reverse=True)
    for term in sorted_parties:
        if not term:
            continue
        pattern = re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE)
        masked = pattern.sub("[PARTIDO]", masked)

    for num in number_terms:
        if not num:
            continue
        pattern = re.compile(rf"\b{re.escape(num)}\b")
        masked = pattern.sub("[NÚMERO]", masked)

    return masked


def has_identity_leak(text: str) -> bool:
    lowered = text.lower()
    for pattern_str in IDENTITY_LEAK_PATTERNS:
        if re.search(pattern_str, lowered, re.IGNORECASE):
            return True
    return False

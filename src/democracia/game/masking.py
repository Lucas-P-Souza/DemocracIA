from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from democracia.textutils import normalize

CANDIDATE_TOKEN = "[CANDIDATO]"
PARTY_TOKEN = "[PARTIDO]"
NUMBER_TOKEN = "[NÚMERO]"
MASK_TOKENS = (CANDIDATE_TOKEN, PARTY_TOKEN, NUMBER_TOKEN)

_ELECTORAL_NUMBER_CONTEXT = (
    r"(?:\b(?:n[úu]mero|vote|votem|votar|legenda|tecle|teclar)\b|\bn\.?[º°])"
    r"\s*:?\s*(?:(?:n[oa]|o|a)\s+)?"
)
# Bill numbers ("PL 2159/2021", "PL nº 2.780") reuse party acronyms and must not be masked.
_NOT_FOLLOWED_BY_NUMBER = r"(?!\s*(?:n\.?[º°o]\.?\s*)?\d)"
# Keeps law numbers ("Lei nº 13.415"), ordinals ("13º salário") and ranges out of the match.
_NUMBER_END = r"(?![\wº°]|[.,/-]\d)"


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def _case_variants(term: str) -> set[str]:
    folded = _strip_accents(term)
    return {term, term.upper(), folded, folded.upper()}


def _whole_word(alternatives: Iterable[str]) -> str:
    ordered = sorted(set(alternatives), key=len, reverse=True)
    return r"(?<!\w)(?:" + "|".join(re.escape(a) for a in ordered) + r")(?!\w)"


class EntityMasker:
    """Replace candidate names, party names and ballot numbers with mask tokens.

    Names and party full names match case-sensitively (plus their all-caps and unaccented
    forms); acronyms match only as whole uppercase words. Terms listed in `common_words`
    are ordinary Portuguese words ("Novo", "Missão"): as aliases they are never masked and
    as party names they are masked only right after "partido". Ballot numbers are masked
    only in an electoral context ("número 13", "vote 22", "nº 30").
    """

    def __init__(self, candidates: list[dict[str, Any]], common_words: Iterable[str] = ()):
        common = frozenset(normalize(w) for w in common_words)
        names: set[str] = set()
        party_names: set[str] = set()
        contextual_party_names: set[str] = set()
        acronyms: set[str] = set()
        numbers: set[str] = set()

        for cand in candidates:
            for key in ("name", "ballot_name"):
                if cand.get(key):
                    names.update(_case_variants(str(cand[key]).strip()))
            for alias in cand.get("aliases", []):
                alias = str(alias).strip()
                if alias and normalize(alias) not in common:
                    names.update(_case_variants(alias))
            if cand.get("party"):
                party = str(cand["party"]).strip()
                target = contextual_party_names if normalize(party) in common else party_names
                target.update(_case_variants(party))
            if cand.get("party_acronym"):
                acronym = str(cand["party_acronym"]).strip().upper()
                acronyms.update({acronym, _strip_accents(acronym)})
            if cand.get("number") is not None:
                numbers.add(str(cand["number"]).strip())

        self._acronym_identifier: re.Pattern[str] | None = None
        if acronyms:
            self._acronym_identifier = re.compile(
                _whole_word(acronyms) + r"\s*(?:n\.?[º°o]\.?\s*)?\d"
            )
        self._substitutions: list[tuple[re.Pattern[str], str]] = []
        if names:
            self._substitutions.append((re.compile(_whole_word(names)), CANDIDATE_TOKEN))
        if party_names:
            self._substitutions.append((re.compile(_whole_word(party_names)), PARTY_TOKEN))
        if contextual_party_names:
            pattern = r"(?<!\w)([Pp]artido|PARTIDO)\s+" + _whole_word(contextual_party_names)
            self._substitutions.append((re.compile(pattern), rf"\1 {PARTY_TOKEN}"))
        if acronyms:
            pattern = _whole_word(acronyms) + _NOT_FOLLOWED_BY_NUMBER
            self._substitutions.append((re.compile(pattern), PARTY_TOKEN))
        if numbers:
            group = "|".join(re.escape(n) for n in sorted(numbers, key=len, reverse=True))
            pattern = rf"({_ELECTORAL_NUMBER_CONTEXT})(?<!\d)(?:{group}){_NUMBER_END}"
            self._substitutions.append((re.compile(pattern, re.IGNORECASE), rf"\1{NUMBER_TOKEN}"))

    def has_ambiguous_identifier(self, text: str) -> bool:
        """Whether a party acronym is followed by a number ("PL 473/2026").

        The acronym is kept unmasked because it may be a bill, but a reader cannot tell a
        bill from the party, so such passages cannot be shown as a masked question.
        """
        return bool(self._acronym_identifier and self._acronym_identifier.search(text))

    def mask(self, text: str) -> str:
        for pattern, replacement in self._substitutions:
            text = pattern.sub(replacement, text)
        return text


def mask_entities(
    text: str,
    candidates: list[dict[str, Any]],
    common_words: Iterable[str] = (),
) -> str:
    return EntityMasker(candidates, common_words).mask(text)


def contains_mask_token(text: str) -> bool:
    return any(token in text for token in MASK_TOKENS)


@lru_cache(maxsize=4096)
def matching_form(text: str) -> str:
    """Lowercase, unaccented text with punctuation and hyphens folded to single spaces."""
    return re.sub(r"[\W_]+", " ", normalize(text)).strip()


def _is_acronym(term: str) -> bool:
    letters = [c for c in term if c.isalpha()]
    return bool(letters) and all(c.isupper() for c in letters) and " " not in term.strip()


def find_identity_leak(text: str, terms: Iterable[str]) -> str | None:
    """Return the first denylisted term found in `text` as a whole-word phrase, or None.

    Both sides go through `matching_form`, so "Pé-de-Meia" also catches "pé de meia".
    A single all-caps term ("FATO", "PIG") is an acronym and matches case-sensitively,
    so the ordinary words "fato" and "pig" do not trigger it.
    """
    haystack = f" {matching_form(text)} "
    for term in terms:
        if _is_acronym(term):
            if re.search(rf"(?<!\w){re.escape(term.strip())}(?!\w)", text):
                return term
            continue
        needle = matching_form(term)
        if needle and f" {needle} " in haystack:
            return term
    return None


@dataclass(frozen=True)
class GameDenylist:
    global_terms: tuple[str, ...] = ()
    candidate_terms: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    global_patterns: tuple[str, ...] = ()
    mask_exempt_terms: tuple[str, ...] = ()
    template_labels: tuple[str, ...] = ()

    def terms_for(self, candidate_slug: str) -> tuple[str, ...]:
        return self.global_terms + self.candidate_terms.get(candidate_slug, ())

    def find_leak(self, text: str, candidate_slug: str) -> str | None:
        """Return the denylisted term or pattern that `text` contains for this candidate."""
        term = find_identity_leak(text, self.terms_for(candidate_slug))
        if term is not None:
            return term
        for pattern in self.global_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return pattern
        return None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> GameDenylist:
        return cls(
            global_terms=tuple(data.get("global") or ()),
            candidate_terms={
                slug: tuple(terms or ()) for slug, terms in (data.get("candidates") or {}).items()
            },
            global_patterns=tuple(data.get("global_patterns") or ()),
            mask_exempt_terms=tuple(data.get("mask_exempt_terms") or ()),
            template_labels=tuple(data.get("template_labels") or ()),
        )

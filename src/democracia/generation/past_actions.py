"""Recognize excerpts that report what a government already did rather than what it proposes."""

from __future__ import annotations

import re

from democracia.textutils import normalize_with_offsets

_AR_STEMS = """
    adot aprov ampli aument conquist cri recri contrat dobr entreg implant implement inaugur
    lanc lev recuper reform retir retom reajust zer alcanc super coloc reorganiz benefici ger
    instal triplic duplic valoriz tir sancion
""".split()
_IR_STEMS = """
    constru reconstru conclu distribu expand invest reduz ating reinstitu institu abr consegu
""".split()
_ER_STEMS = "atend promov venc receb bat".split()
# Present-tense readings of "-amos" ("garantimos o direito") or position verbs ("defendemos")
# are left out: only forms that, in a plan, report a completed action are listed.
PAST_ACTION_VERBS = frozenset(
    {f"{stem}{ending}" for stem in _AR_STEMS for ending in ("amos", "ou", "aram")}
    | {f"{stem}{ending}" for stem in _IR_STEMS for ending in ("imos", "iu", "iram")}
    | {f"{stem}{ending}" for stem in _ER_STEMS for ending in ("eu", "eram")}
    | {"fizemos", "fez", "fizeram", "tivemos", "teve", "tiveram", "garantiu", "garantiram"}
)
_PAST_AUXILIARIES = frozenset({"foi", "foram"})
_PARTICIPLE_RE = re.compile(r"[a-z]{3,}(?:ado|ada|ados|adas|ido|ida|idos|idas)")
_IRREGULAR_PARTICIPLES = frozenset(
    """
    entregue entregues feito feita feitos feitas aberto aberta abertos abertas posto posta
    postos postas
    """.split()
)
_IN_FORCE = frozenset({"esta", "estao", "entrou", "entraram"})
# Verbs that commit to an action, including the obligation a diagnosis ends with ("foi
# revogado e deve ser substituído").
_COMMITMENT_VERBS = frozenset(
    """
    vamos iremos vai ira irao sera serao propomos pretendemos queremos defendemos apoiamos
    faremos daremos teremos poderemos devemos deve devem devera deverao precisa precisam
    precisamos preciso necessario necessaria compromete propoe
    """.split()
)
# Commitment nouns state a proposal only when nothing before them reports a completed action
# ("Criamos o Desenrola, que bateu a meta").
_COMMITMENT_NOUNS = frozenset({"compromisso", "meta", "metas", "proposta", "propostas"})
_FUTURE_RE = re.compile(r"[a-z]{2,}(?:aremos|eremos|iremos|arao|erao|irao)")
_INFINITIVE_RE = re.compile(r"[a-z]{2,}(?:ar|er|ir)")
_MAX_HEADING_WORDS = 6


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", normalize_with_offsets(text)[0])


def _first_past(words: list[str]) -> int | None:
    for idx, word in enumerate(words):
        if word in PAST_ACTION_VERBS:
            return idx
        following = words[idx + 1 : idx + 3]
        if word in _PAST_AUXILIARIES and any(
            _PARTICIPLE_RE.fullmatch(w) or w in _IRREGULAR_PARTICIPLES for w in following
        ):
            return idx
        if word in _IN_FORCE and following[-2:] == ["em", "vigor"]:
            return idx
    return None


def _commits(words: list[str], idx: int, *, nouns: bool) -> bool:
    word = words[idx]
    if idx and words[idx - 1] == "que":
        return False
    if word in _COMMITMENT_VERBS or _FUTURE_RE.fullmatch(word):
        return True
    if word == "tem":
        return words[idx + 1 : idx + 2] in (["de"], ["que"])
    return nouns and word in _COMMITMENT_NOUNS


def is_past_action_account(excerpt: str) -> bool:
    """True when the excerpt reports a completed action and commits to nothing in its own
    clauses.

    Past forms are looked for anywhere ("Em 2023, recriamos", "foi ampliado", "o governo
    ampliou"). A commitment before the first of them ("Vamos ampliar o programa que
    recriamos", an opening infinitive) keeps the excerpt a proposal; after it, only a
    commitment verb in a main clause does ("recriamos o programa e vamos ampliá-lo"), not
    one in a relative clause ("que vai beneficiar") or a commitment noun. A short heading
    before a colon is skipped ("Retomar o crescimento: em 2023 ampliamos").
    """
    heading, colon, body = excerpt.partition(":")
    if colon and body.strip() and len(heading.split()) <= _MAX_HEADING_WORDS:
        excerpt = body
    words = _words(excerpt)
    first_past = _first_past(words)
    if first_past is None:
        return False
    if first_past > 0 and _INFINITIVE_RE.fullmatch(words[0]):
        return False
    return not any(_commits(words, idx, nouns=idx < first_past) for idx in range(len(words)))

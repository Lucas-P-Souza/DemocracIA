"""Recognize excerpts that report what a government already did rather than what it proposes."""

from __future__ import annotations

import re

from democracia.textutils import normalize_with_offsets

_AR_STEMS = """
    adot aprov ampli aument conquist cri recri contrat dobr entreg implant implement inaugur
    lanc lev recuper reform retir retom reajust zer alcanc super coloc reorganiz benefici ger
    instal triplic duplic valoriz
""".split()
_IR_STEMS = """
    constru reconstru conclu distribu expand invest reduz ating reinstitu institu abr
""".split()
# Present-tense readings of "-amos" ("garantimos o direito") or position verbs ("defendemos")
# are left out: only forms that, in a plan, report a completed action are listed.
PAST_ACTION_VERBS = frozenset(
    {f"{stem}{ending}" for stem in _AR_STEMS for ending in ("amos", "ou", "aram")}
    | {f"{stem}{ending}" for stem in _IR_STEMS for ending in ("imos", "iu", "iram")}
    | {"fizemos", "fez", "fizeram", "tivemos", "teve", "tiveram", "garantiu", "garantiram"}
)
_PAST_AUXILIARIES = frozenset({"foi", "foram"})
_PARTICIPLE_RE = re.compile(r"[a-z]{3,}(?:ado|ada|ados|adas|ido|ida|idos|idas)")
_COMMITMENT_WORDS = frozenset(
    """
    vamos iremos vai ira irao sera serao propomos pretendemos queremos defendemos apoiamos
    faremos daremos teremos poderemos devemos compromisso compromete meta metas proposta
    propostas propoe
    """.split()
)
_FUTURE_RE = re.compile(r"[a-z]{2,}(?:aremos|eremos|iremos|arao|erao|irao)")
_INFINITIVE_RE = re.compile(r"[a-z]{2,}(?:ar|er|ir)")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", normalize_with_offsets(text)[0])


def _reports_past(words: list[str]) -> bool:
    for idx, word in enumerate(words):
        if word in PAST_ACTION_VERBS:
            return True
        if word in _PAST_AUXILIARIES and any(
            _PARTICIPLE_RE.fullmatch(following) for following in words[idx + 1 : idx + 3]
        ):
            return True
    return False


def _commits(words: list[str]) -> bool:
    if words and _INFINITIVE_RE.fullmatch(words[0]):
        return True
    return any(word in _COMMITMENT_WORDS or _FUTURE_RE.fullmatch(word) for word in words)


def is_past_action_account(excerpt: str) -> bool:
    """True when the excerpt reports a completed action and states no commitment.

    Past forms are looked for anywhere ("Em 2023, recriamos", "foi ampliado", "o governo
    ampliou"); a commitment anywhere in the excerpt ("vamos", a future form, an opening
    infinitive) keeps it a proposal ("Vamos ampliar o programa que recriamos").
    """
    words = _words(excerpt)
    return _reports_past(words) and not _commits(words)

"""Lexical checks that a statement says what its excerpts say, without an NLI model.

A statement must share most of its content words with its excerpts (allowing inflection and
acronyms), must not negate what the excerpts affirm or affirm what they negate, and must not
swap a policy verb for its opposite on the same object ("ampliar" for "reduzir").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from democracia.textutils import normalize_with_offsets

MIN_SHARED_CONTENT = 0.4
MAX_ACRONYM_LENGTH = 6
MIN_STEM_LENGTH = 4

_FUNCTION_WORDS = frozenset(
    """
    a o as os um uma uns umas de da do das dos em na no nas nos num numa por pela pelo pelas
    pelos para pra pras pro pros com sem e ou nem que se ao aos como mais menos muito muita
    muitos muitas sua seu suas seus sobre entre ate apos ja tambem este esta estes estas isso
    esse essa esses essas aquele aquela todo toda todos todas cada outro outra outros outras
    onde qual quais quando ser sera serao seja sejam sao foi foram ter tem tera terao ha
    haver havera vai vao vamos ira irao iremos nosso nossa nossos nossas meu minha lhe eles
    elas ele ela isto aqui ali assim bem so apenas ainda forma meio partir atraves
    """.split()
)
# Words skipped between a negation and the word it negates ("não vamos permitir aumento").
_AUXILIARIES = frozenset(
    """
    vai vamos vao ira iremos irao sera serao deve devem devera deverao pode podem podera
    poderao permitir permitiremos permitira aceitar aceitaremos aceitara admitir admitiremos
    admitira haver havera mais
    """.split()
)
_ACRONYM_SKIP = frozenset({"de", "da", "do", "das", "dos", "e", "a", "o", "as", "os", "em"})
_STRONG_NEGATIONS = frozenset({"nao", "nunca", "jamais", "nem"})
# Stance against a policy: as strong as "não" when it appears in an excerpt.
_OPPOSITION = frozenset(
    """
    contra rejeita rejeitamos rejeitar rejeitaremos rejeicao opoe opomos opor oposicao veto
    vetar vetamos vetaremos revogar revogaremos revogacao
    """.split()
)
# Action against a problem ("combater a fome") or a diminished degree ("menos atendidas"):
# enough to agree with a negating excerpt, too loose to flag a statement on its own.
_ERADICATION = frozenset(
    """
    sem fim acabar acabaremos combater combate combateremos erradicar erradicacao erradicaremos
    eliminar eliminacao eliminaremos zerar zeraremos zero enfrentar enfrentamento
    enfrentaremos impedir impediremos evitar evitaremos coibir proibir proibicao proibiremos
    vedar vedacao reduzir reducao reduziremos diminuir diminuicao menos pouco pouca poucos
    poucas baixa baixo falta
    """.split()
)
_NOT_A_NEGATION_AFTER = frozenset({"so", "apenas", "somente"})
# Opening verbs of a statement; the ones that reject the proposal act as a negation.
_OPENING_VERBS = (
    ("se", "compromete", "a"),
    ("opoe", "se", "a"),
    ("e", "contra"),
    ("e", "favoravel", "a"),
    ("propoe",),
    ("propoem",),
    ("defende",),
    ("pretende",),
    ("preve",),
    ("apoia",),
    ("planeja",),
    ("rejeita",),
)
_NEGATING_OPENINGS = frozenset({("opoe", "se", "a"), ("e", "contra"), ("rejeita",)})
_MAX_OPENING_WORDS = 8
_OPPOSITE_ACTIONS: tuple[tuple[frozenset[str], frozenset[str]], ...] = tuple(
    (frozenset(first.split()), frozenset(second.split()))
    for first, second in (
        (
            "aumentar aumento aumentaremos aumentara ampliar ampliacao ampliaremos ampliara "
            "expandir expansao expandiremos expandira elevar elevacao elevaremos elevara",
            "reduzir reducao reduziremos reduzira diminuir diminuicao diminuiremos diminuira "
            "cortar cortaremos",
        ),
        (
            "criar criacao criaremos criara instituir instituiremos implantar implantacao "
            "implantaremos",
            "extinguir extincao extinguiremos abolir abolicao",
        ),
        ("abrir abertura abriremos", "fechar fechamento fecharemos"),
        (
            "privatizar privatizacao privatizaremos desestatizar desestatizacao",
            "estatizar estatizacao reestatizar reestatizacao nacionalizar nacionalizacao",
        ),
        (
            "manter manutencao manteremos preservar preservacao preservaremos",
            "revogar revogacao revogaremos",
        ),
        (
            "flexibilizar flexibilizacao flexibilizaremos afrouxar",
            "endurecer endurecimento endureceremos restringir restricao restringiremos",
        ),
        (
            "legalizar legalizacao descriminalizar descriminalizacao liberar liberacao",
            "proibir proibicao proibiremos criminalizar criminalizacao",
        ),
    )
)
# Cues whose scope runs to the end of the clause ("não vamos privatizar a A, a B nem a C"),
# and cues that only govern the noun phrase right after them ("contra a reforma").
_CLAUSE_CUES = frozenset({"nao", "nunca", "jamais", "nem"})
_PHRASE_CUES = frozenset(
    """
    sem contra contrario contraria contrarios contrarias nenhum nenhuma nenhuns nenhumas
    rejeita rejeitamos rejeitar rejeitaremos opoe opomos opor vetamos vetar vetaremos
    revogar revogaremos revogacao
    """.split()
)
_CLAUSE_BREAKS = frozenset(".;:!?")
_CONNECTORS = frozenset(
    "mas porem contudo entretanto todavia pois porque portanto enquanto embora logo".split()
)
# A negation inside a clause opened by these ends with that clause ("enquanto a obra não
# termina, o governo vai ...").
_SUBORDINATORS = frozenset({"enquanto", "quando", "caso", "embora", "porque"})
_FINITE_VERBS = frozenset(
    """
    vamos iremos vai vao ira irao sera serao devemos deve devem precisamos precisa queremos
    pretendemos propomos defendemos apoiamos faremos daremos teremos garantimos
    """.split()
)
_FUTURE_RE = re.compile(r"[a-z]{2,}(?:aremos|eremos|iremos|arao|erao|irao)")
# Words between a cue and the phrase it governs ("contra qualquer forma de privatização").
_FILLERS = frozenset(
    """
    qualquer quaisquer forma formas tipo tipos especie modo maneira hipotese alguma algum
    nenhum nenhuma intencao objetivo
    """.split()
)
MAX_CLAUSE_WORDS = 8
_SUFFIXES = sorted(
    """
    amentos imentos amento imento acoes icoes ucoes acao icao ucao coes cao mente idades idade
    ismos ismo istas ista aveis iveis avel ivel ivos ivas ivo iva aremos eremos iremos ando
    endo indo ados adas idos idas ado ada ido ida amos emos imos ara era ira ar er ir oes aes
    ais eis es os as a o e s
    """.split(),
    key=len,
    reverse=True,
)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", normalize_with_offsets(text)[0])


def _clause_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+|[,.;:!?]", normalize_with_offsets(text)[0])


def _is_finite(word: str) -> bool:
    return word in _FINITE_VERBS or _FUTURE_RE.fullmatch(word) is not None


def _is_cue(tokens: Sequence[str], idx: int) -> bool:
    token = tokens[idx]
    if token == "nao":
        return idx + 1 >= len(tokens) or tokens[idx + 1] not in _NOT_A_NEGATION_AFTER
    return token in _CLAUSE_CUES or token in _PHRASE_CUES


def _scope_end(tokens: Sequence[str], start: int) -> int:
    """Index where the clause running from `start` ends: a sentence break, a connector,
    a new verb shortly after a comma or "e", or too many words."""
    words = 0
    for idx in range(start, len(tokens)):
        token = tokens[idx]
        if token in _CLAUSE_BREAKS or token in _CONNECTORS:
            return idx
        if token in (",", "e", "ou") and any(map(_is_finite, tokens[idx + 1 : idx + 4])):
            return idx
        if token != ",":
            words += 1
            if words > MAX_CLAUSE_WORDS:
                return idx
    return len(tokens)


def excerpt_drops_negation(preceding: str, excerpt: str) -> bool:
    """True when the source text right before an excerpt negates or opposes what the excerpt
    says ("Não vamos | privatizar a Petrobras"), so the excerpt alone reads as the opposite.

    `preceding` is the source text from the start of the excerpt's sentence or list item.
    """
    before = _clause_tokens(preceding)
    breaks = [idx for idx, token in enumerate(before) if token in _CLAUSE_BREAKS]
    before = before[breaks[-1] + 1 :] if breaks else before
    cues = [idx for idx in range(len(before)) if _is_cue(before, idx)]
    if not cues:
        return False
    cue = cues[-1]
    gap = before[cue + 1 :]
    if before[cue] in _PHRASE_CUES:
        return all(token in _FUNCTION_WORDS or token in _FILLERS for token in gap)
    if not gap:
        return True
    if _SUBORDINATORS.intersection(before[:cue]) and "," in gap:
        return False
    tokens = before + _clause_tokens(excerpt)[:3]
    return _scope_end(tokens, cue + 1) > len(before)


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM_LENGTH:
            return word[: -len(suffix)]
    return word


def _same_stem(first: str, second: str) -> bool:
    if first == second:
        return True
    return min(len(first), len(second)) >= MIN_STEM_LENGTH and (
        first.startswith(second) or second.startswith(first)
    )


def _is_content(word: str) -> bool:
    return len(word) >= 3 and word not in _FUNCTION_WORDS


def _strip_opening(tokens: list[str]) -> list[str]:
    """Drop the "<candidate> <verb>" opening; a rejecting verb becomes a leading "não"."""
    for start in range(min(len(tokens), _MAX_OPENING_WORDS)):
        for verb in _OPENING_VERBS:
            if tuple(tokens[start : start + len(verb)]) == verb:
                rest = tokens[start + len(verb) :]
                return ["nao", *rest] if verb in _NEGATING_OPENINGS else rest
    return tokens


def _initials(tokens: Sequence[str]) -> set[str]:
    words = [t for t in tokens if t not in _ACRONYM_SKIP]
    found: set[str] = set()
    for start in range(len(words)):
        for end in range(start + 2, min(len(words), start + MAX_ACRONYM_LENGTH) + 1):
            found.add("".join(w[0] for w in words[start:end]))
    return found


def _acronym_expansions(tokens: Sequence[str], acronyms: set[str]) -> set[int]:
    """Positions of statement words that spell out an acronym used in the excerpts."""
    positions = [i for i, t in enumerate(tokens) if t not in _ACRONYM_SKIP]
    covered: set[int] = set()
    for start in range(len(positions)):
        for end in range(start + 2, min(len(positions), start + MAX_ACRONYM_LENGTH) + 1):
            run = positions[start:end]
            if "".join(tokens[i][0] for i in run) in acronyms:
                covered.update(run)
    return covered


@dataclass(frozen=True)
class _Frame:
    """A word acting on the content word that follows it ("não" -> "privatizar")."""

    trigger: str
    target: str


def _frames(tokens: Sequence[str], triggers: Iterable[str]) -> list[_Frame]:
    trigger_set = frozenset(triggers)
    frames: list[_Frame] = []
    for idx, token in enumerate(tokens):
        if token not in trigger_set:
            continue
        following = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if token == "nao" and following in _NOT_A_NEGATION_AFTER:
            continue
        for candidate in tokens[idx + 1 : idx + 5]:
            if candidate in _AUXILIARIES or not _is_content(candidate):
                continue
            frames.append(_Frame(token, _stem(candidate)))
            break
    return frames


def _acts_on(stem: str, frames: Iterable[_Frame]) -> bool:
    return any(_same_stem(stem, frame.target) for frame in frames)


def _mentions(stem: str, stems: Iterable[str]) -> bool:
    return any(_same_stem(stem, other) for other in stems)


def _contradicts_negation(claim: list[str], evidence: list[str]) -> bool:
    any_negation = _STRONG_NEGATIONS | _OPPOSITION | _ERADICATION
    claim_stems = {_stem(t) for t in claim if _is_content(t)}
    evidence_stems = {_stem(t) for t in evidence if _is_content(t)}
    claim_denials = _frames(claim, _STRONG_NEGATIONS)
    evidence_negations = _frames(evidence, any_negation)
    for frame in claim_denials:
        if _mentions(frame.target, evidence_stems) and not _acts_on(
            frame.target, evidence_negations
        ):
            return True
    claim_negations = _frames(claim, any_negation)
    for frame in _frames(evidence, _STRONG_NEGATIONS | _OPPOSITION):
        if _mentions(frame.target, claim_stems) and not _acts_on(frame.target, claim_negations):
            return True
    return False


def _swaps_opposite_action(claim: list[str], evidence: list[str]) -> bool:
    for first, second in _OPPOSITE_ACTIONS:
        for stated, opposite in ((first, second), (second, first)):
            evidence_same = _frames(evidence, stated)
            evidence_opposite = _frames(evidence, opposite)
            for frame in _frames(claim, stated):
                if _acts_on(frame.target, evidence_opposite) and not _acts_on(
                    frame.target, evidence_same
                ):
                    return True
    return False


def shared_content(claim: list[str], evidence: list[str]) -> float:
    """Share of the claim's content words found in the evidence, by stem or acronym."""
    content = [idx for idx, token in enumerate(claim) if _is_content(token)]
    if not content:
        return 1.0
    evidence_stems = {_stem(t) for t in evidence if _is_content(t)}
    evidence_initials = _initials(evidence)
    evidence_acronyms = {t for t in evidence if 2 <= len(t) <= MAX_ACRONYM_LENGTH}
    expanded = _acronym_expansions(claim, evidence_acronyms)
    supported = sum(
        idx in expanded
        or _mentions(_stem(claim[idx]), evidence_stems)
        or claim[idx] in evidence_initials
        for idx in content
    )
    return supported / len(content)


def statement_supported(text: str, excerpts: Sequence[str]) -> bool:
    """True when the statement is lexically backed by its excerpts and keeps their polarity."""
    claim = _strip_opening(_tokens(text))
    evidence = [token for excerpt in excerpts for token in _tokens(excerpt)]
    if not evidence:
        return False
    return (
        shared_content(claim, evidence) >= MIN_SHARED_CONTENT
        and not _contradicts_negation(claim, evidence)
        and not _swaps_opposite_action(claim, evidence)
    )

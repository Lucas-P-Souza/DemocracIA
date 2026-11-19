"""Lexical checks that a statement says what its excerpts say, without an NLI model.

A statement must share most of its content words with its excerpts (allowing inflection and
acronyms) and all of its names, places and drastic actions, must not negate what the
excerpts affirm or affirm what they negate, and must not swap a policy verb for its opposite
on the same object ("ampliar" for "reduzir").
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from democracia.textutils import normalize_with_offsets

MIN_SHARED_CONTENT = 0.4
MAX_ACRONYM_LENGTH = 6
MIN_STEM_LENGTH = 4
MAX_CLAUSE_WORDS = 10
MAX_TARGET_WORDS = 6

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
# Words skipped between a negation and the word it negates ("não vamos permitir aumento",
# "não é nossa intenção privatizar", "contra qualquer forma de privatização").
_SKIPPED_AFTER_NEGATION = frozenset(
    """
    vai vamos vao ira iremos irao sera serao deve devem devera deverao pode podem podemos
    podera poderao permitir permitiremos permitira aceitar aceitaremos aceitara admitir
    admitiremos admitira tolerar toleraremos haver havera mais pretende pretendemos pretender
    quer queremos querer propoe propomos defende defendemos apoia apoiamos qualquer quaisquer
    formas tipo tipos especie modo maneira hipotese alguma algum nenhum nenhuma intencao
    objetivo
    """.split()
)
_FILLERS = frozenset(
    """
    qualquer quaisquer forma formas tipo tipos especie modo maneira hipotese alguma algum
    nenhum nenhuma intencao objetivo
    """.split()
)
_ACRONYM_SKIP = frozenset({"de", "da", "do", "das", "dos", "e", "a", "o", "as", "os", "em"})
# Negations whose scope runs to the end of the clause ("não vamos privatizar a A, a B nem a
# C"); inside that scope, "nem", "nunca" or "nenhum" repeat the same negation.
_CLAUSE_NEGATIONS = frozenset(
    {"nao", "nunca", "jamais", "nem", "nenhum", "nenhuma", "nenhuns", "nenhumas"}
)
# Stances against the noun phrase right after them ("contra a reforma administrativa").
_PHRASE_NEGATIONS = frozenset(
    """
    sem contra contrario contraria contrarios contrarias rejeita rejeitamos rejeitar
    rejeitaremos rejeicao opoe opomos opor oposicao veto vetar vetamos vetaremos
    """.split()
)
# "Sem" or "fora" inside a negated clause cancel it ("nenhuma família ficará sem moradia").
_CANCELLING = frozenset({"sem", "fora"})
# Cues that make an excerpt cut right after them read as the opposite: the negations above
# and repeal, which is not a negation of the proposal but drops its action.
_GOVERNING_CUES = _CLAUSE_NEGATIONS | _PHRASE_NEGATIONS | {"revogar", "revogaremos", "revogacao"}
# Action against a problem ("combater a fome") or a diminished degree ("menos atendidas"):
# enough to agree with a negating excerpt, too loose to flag a statement on its own.
_ERADICATION = frozenset(
    """
    sem fim acabar acabaremos combater combate combateremos erradicar erradicacao erradicaremos
    eliminar eliminacao eliminaremos zerar zeraremos zero enfrentar enfrentamento
    enfrentaremos impedir impediremos evitar evitaremos coibir proibir proibicao proibiremos
    vedar vedacao reduzir reducao reduziremos diminuir diminuicao menos pouco pouca poucos
    poucas baixa baixo falta limitar limitacao limitaremos restringir restricao restringiremos
    conter controlar
    """.split()
)
# "Não só", "não é apenas", "não basta" add to what follows instead of negating it.
_NOT_A_NEGATION_AFTER = frozenset({"so", "apenas", "somente", "basta"})
_CLAUSE_BREAKS = frozenset(".;:!?-")
_CONNECTORS = frozenset(
    "mas porem contudo entretanto todavia pois porque portanto enquanto embora logo".split()
)
# A negation inside a clause opened by these ends with that clause ("enquanto a obra não
# termina, o governo vai ...").
_SUBORDINATORS = frozenset({"enquanto", "quando", "caso", "embora", "porque"})
_FINITE_VERBS = frozenset(
    """
    vamos iremos vai vao ira irao sera serao devemos deve devem precisamos precisa queremos
    pretendemos propomos defendemos apoiamos faremos daremos teremos garantimos propoe
    propoem defende defendem apoia apoiam pretende planeja preve
    """.split()
)
_FUTURE_RE = re.compile(r"[a-z]{2,}(?:aremos|eremos|iremos|arao|erao|irao)")
# Prepositions that open a new complement and so close the noun phrase a stance governs
# ("contra a fome | com o fortalecimento da agricultura familiar").
_PHRASE_STOPS = frozenset(
    """
    com para pra por pela pelo pelas pelos em na no nas nos num numa que atraves mediante sem
    contra ate apos
    """.split()
)
# Opening verbs of a statement; the ones that reject the proposal act as a negation.
_OPENING_VERBS = (
    ("se", "compromete", "a"),
    ("se", "opoe", "a"),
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
_NEGATING_OPENINGS = frozenset(
    {("se", "opoe", "a"), ("opoe", "se", "a"), ("e", "contra"), ("rejeita",)}
)
_MAX_OPENING_WORDS = 8
_ACTION_CLASSES: dict[str, frozenset[str]] = {
    name: frozenset(words.split())
    for name, words in {
        "grow": "aumentar aumento aumentaremos aumentara ampliar ampliacao ampliaremos ampliara "
        "expandir expansao expandiremos expandira elevar elevacao elevaremos elevara fortalecer "
        "fortalecimento fortaleceremos fortalecera acelerar aceleracao aceleraremos",
        "shrink": "reduzir reducao reduziremos reduzira diminuir diminuicao diminuiremos "
        "diminuira cortar corte cortes cortaremos desacelerar frear",
        "restrict": "restringir restricao restringiremos limitar limitacao limitaremos congelar "
        "congelamento congelaremos enxugar enxugamento enxugaremos",
        "end": "encerrar encerramento encerraremos descontinuar descontinuidade "
        "descontinuaremos acabar acabaremos extinguir extincao extinguiremos eliminar "
        "eliminacao eliminaremos suspender suspensao suspenderemos abolir abolicao aboliremos "
        "fim desmontar desmonte",
        "keep": "manter manutencao manteremos preservar preservacao preservaremos garantir "
        "garantiremos",
        "create": "criar criacao criaremos criara instituir instituiremos implantar implantacao "
        "implantaremos",
        "repeal": "revogar revogacao revogaremos",
        "open": "abrir abertura abriremos",
        "close": "fechar fechamento fecharemos",
        "privatize": "privatizar privatizacao privatizaremos desestatizar desestatizacao",
        "nationalize": "estatizar estatizacao reestatizar reestatizacao nacionalizar "
        "nacionalizacao estatal estatais",
        "loosen": "flexibilizar flexibilizacao flexibilizaremos afrouxar abrandar abrandamento",
        "harden": "endurecer endurecimento endureceremos",
        "legalize": "legalizar legalizacao descriminalizar descriminalizacao",
        "ban": "proibir proibicao proibiremos criminalizar criminalizacao",
    }.items()
}
# Garantir and manter are only opposed to ending: "congelar" or "limitar" a tariff can be how
# a plan keeps it low.
_OPPOSITE_CLASSES = (
    ("grow", "shrink"),
    ("grow", "restrict"),
    ("grow", "end"),
    ("grow", "repeal"),
    ("keep", "end"),
    ("keep", "repeal"),
    ("create", "end"),
    ("open", "close"),
    ("privatize", "nationalize"),
    ("loosen", "harden"),
    ("loosen", "restrict"),
    ("legalize", "ban"),
)
# Actions a statement may not add to its excerpts even when the rest of it matches, with the
# other actions that also back each: ending or banning by combating ("acabar com a fome" for
# "combater a fome"), ending by repealing ("o fim do teto" for "revogar o teto").
_DRASTIC_ACTIONS: dict[str, frozenset[str]] = {
    "privatize": frozenset(),
    "nationalize": frozenset(),
    "end": frozenset({"repeal", "eradicate"}),
    "repeal": frozenset({"end"}),
    "ban": frozenset({"eradicate"}),
    "legalize": frozenset(),
}
# Capitalized words that name the country or the kind of program rather than a specific one.
_GENERIC_NAMES = frozenset(
    """
    brasil brasileiro brasileira brasileiros brasileiras pais governo federal nacional estado
    estados uniao republica programa plano politica sistema fundo lei projeto publico publica
    social
    """.split()
)
# Adjectives naming an action's result after its object ("a Petrobras 100% estatal").
_POSTPOSED_ACTIONS = frozenset({"estatal", "estatais"})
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
    """Words and clause punctuation, including a spaced dash; separators inside numbers
    ("1.500", "3,5") are not punctuation."""
    return re.findall(
        r"[a-z]+|(?<!\d)[,.;:!?]|[,.;:!?](?!\d)|(?<= )-(?= )", normalize_with_offsets(text)[0]
    )


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM_LENGTH:
            return word[: -len(suffix)]
    return word


_CLASS_BY_STEM = {_stem(word): name for name, words in _ACTION_CLASSES.items() for word in words}
_OPPOSITES: dict[str, set[str]] = {}
for _first, _second in _OPPOSITE_CLASSES:
    _OPPOSITES.setdefault(_first, set()).add(_second)
    _OPPOSITES.setdefault(_second, set()).add(_first)


def _same_stem(first: str, second: str) -> bool:
    if first == second:
        return True
    return min(len(first), len(second)) >= MIN_STEM_LENGTH and (
        first.startswith(second) or second.startswith(first)
    )


def _related(first: str, second: str) -> bool:
    """Same stem, or verbs and nouns of the same policy action ("aumento", "elevar")."""
    if _same_stem(first, second):
        return True
    action = _CLASS_BY_STEM.get(first)
    return action is not None and action == _CLASS_BY_STEM.get(second)


def _is_content(word: str) -> bool:
    return len(word) >= 3 and word not in _FUNCTION_WORDS


def _is_finite(word: str) -> bool:
    return word in _FINITE_VERBS or _FUTURE_RE.fullmatch(word) is not None


def _is_cue(tokens: Sequence[str], idx: int, cues: frozenset[str]) -> bool:
    token = tokens[idx]
    if token not in cues:
        return False
    return token != "nao" or not _NOT_A_NEGATION_AFTER.intersection(tokens[idx + 1 : idx + 3])


def _scope_end(tokens: Sequence[str], start: int) -> int:
    """Index where the clause running from `start` ends: a sentence break, a connector,
    a new verb shortly after a comma or "e", or too many content words."""
    words = 0
    for idx in range(start, len(tokens)):
        token = tokens[idx]
        if token in _CLAUSE_BREAKS or token in _CONNECTORS:
            return idx
        if token in (",", "e", "ou") and any(map(_is_finite, tokens[idx + 1 : idx + 4])):
            return idx
        if _is_content(token) and token not in _FILLERS:
            words += 1
            if words > MAX_CLAUSE_WORDS:
                return idx
    return len(tokens)


def _phrase_end(tokens: Sequence[str], start: int) -> int:
    """Index where the noun phrase opening at `start` ends: the clause end, or a preposition
    opening another complement once the phrase has a content word."""
    end = _scope_end(tokens, start)
    seen_content = False
    for idx in range(start, end):
        token = tokens[idx]
        if seen_content and (token in _PHRASE_STOPS or token == ","):
            return idx
        seen_content = seen_content or (_is_content(token) and token not in _FILLERS)
    return end


def _target(tokens: Sequence[str], start: int, end: int) -> int | None:
    words = 0
    for idx in range(start, end):
        token = tokens[idx]
        if token in _SKIPPED_AFTER_NEGATION or not _is_content(token):
            words += token.isalpha()
            if words > MAX_TARGET_WORDS:
                return None
            continue
        return idx
    return None


def excerpt_drops_negation(preceding: str, excerpt: str) -> bool:
    """True when the source text right before an excerpt negates or opposes what the excerpt
    says ("Não vamos | privatizar a Petrobras"), so the excerpt alone reads as the opposite.

    `preceding` is the source text from the start of the excerpt's sentence or list item.
    """
    before = _tokens(preceding)
    breaks = [idx for idx, token in enumerate(before) if token in _CLAUSE_BREAKS]
    before = before[breaks[-1] + 1 :] if breaks else before
    cues = [idx for idx in range(len(before)) if _is_cue(before, idx, _GOVERNING_CUES)]
    if not cues:
        return False
    cue = cues[-1]
    gap = before[cue + 1 :]
    if not gap:
        return True
    if before[cue] not in _CLAUSE_NEGATIONS:
        return all(token in _FUNCTION_WORDS or token in _FILLERS for token in gap)
    if _SUBORDINATORS.intersection(before[:cue]) and "," in gap:
        return False
    tokens = before + _tokens(excerpt)[:3]
    return _scope_end(tokens, cue + 1) > len(before)


@dataclass(frozen=True)
class _Frame:
    target: int
    scope: range


def _negation_frames(tokens: Sequence[str]) -> list[_Frame]:
    """Negated heads with the token span each negation governs.

    A clause negation repeated inside its own scope ("não ... nem", "não ... nenhuma") is the
    same negation, and "sem" or "fora" inside it cancel it.
    """
    frames: list[_Frame] = []
    running_end = -1
    for idx in range(len(tokens)):
        inside = idx < running_end
        if inside and tokens[idx] in _CANCELLING and frames:
            frames.pop()
            running_end = -1
            continue
        if not _is_cue(tokens, idx, _CLAUSE_NEGATIONS | _PHRASE_NEGATIONS):
            continue
        if inside and tokens[idx] in _CLAUSE_NEGATIONS:
            continue
        clause = tokens[idx] in _CLAUSE_NEGATIONS
        end = _scope_end(tokens, idx + 1) if clause else _phrase_end(tokens, idx + 1)
        target = _target(tokens, idx + 1, end)
        if target is None:
            continue
        frames.append(_Frame(target, range(idx + 1, end)))
        if clause:
            running_end = end
    return frames


def _eradication_frames(tokens: Sequence[str]) -> list[_Frame]:
    frames: list[_Frame] = []
    for idx, token in enumerate(tokens):
        if token not in _ERADICATION:
            continue
        end = _phrase_end(tokens, idx + 1)
        target = _target(tokens, idx + 1, end)
        if target is not None:
            frames.append(_Frame(target, range(target, target + 1)))
    return frames


def _negated(idx: int, frames: Iterable[_Frame]) -> bool:
    return any(idx in frame.scope for frame in frames)


def _strip_opening(tokens: list[str]) -> list[str]:
    for start in range(min(len(tokens), _MAX_OPENING_WORDS)):
        for verb in _OPENING_VERBS:
            if tuple(tokens[start : start + len(verb)]) != verb:
                continue
            rest = tokens[start + len(verb) :]
            prefix = tokens[:start]
            denied = any(
                _is_cue(prefix, idx, frozenset({"nao", "nunca", "jamais"}))
                for idx in range(len(prefix))
            )
            return ["nao", *rest] if (verb in _NEGATING_OPENINGS) != denied else rest
    return tokens


def _initials(tokens: Sequence[str]) -> set[str]:
    words = [t for t in tokens if t.isalpha() and t not in _ACRONYM_SKIP]
    found: set[str] = set()
    for start in range(len(words)):
        for end in range(start + 2, min(len(words), start + MAX_ACRONYM_LENGTH) + 1):
            found.add("".join(w[0] for w in words[start:end]))
    return found


def _acronym_expansions(tokens: Sequence[str], acronyms: set[str]) -> set[int]:
    positions = [i for i, t in enumerate(tokens) if t.isalpha() and t not in _ACRONYM_SKIP]
    covered: set[int] = set()
    for start in range(len(positions)):
        for end in range(start + 2, min(len(positions), start + MAX_ACRONYM_LENGTH) + 1):
            run = positions[start:end]
            if "".join(tokens[i][0] for i in run) in acronyms:
                covered.update(run)
    return covered


def _contradicts_negation(claim: list[str], evidence: list[str]) -> bool:
    claim_negations = _negation_frames(claim)
    evidence_negations = _negation_frames(evidence)
    claim_any = claim_negations + _eradication_frames(claim)
    evidence_any = evidence_negations + _eradication_frames(evidence)
    evidence_content = [i for i, t in enumerate(evidence) if _is_content(t)]
    for frame in claim_negations:
        head = _stem(claim[frame.target])
        hits = [i for i in evidence_content if _related(head, _stem(evidence[i]))]
        if hits and not any(_negated(i, evidence_any) for i in hits):
            return True
    for frame in evidence_negations:
        head = _stem(evidence[frame.target])
        governed = [_stem(evidence[i]) for i in frame.scope if _is_content(evidence[i])]
        for idx, token in enumerate(claim):
            if not _is_content(token) or not _related(head, _stem(token)):
                continue
            if _negated(idx, claim_any):
                continue
            obj = _target(claim, idx + 1, _phrase_end(claim, idx + 1))
            if obj is None or any(_related(_stem(claim[obj]), stem) for stem in governed):
                return True
    return False


def _actions(tokens: Sequence[str]) -> list[tuple[str, str]]:
    """(action class, stem of its object) for each policy verb or noun not under a negation."""
    negations = _negation_frames(tokens)
    found: list[tuple[str, str]] = []
    for idx, token in enumerate(tokens):
        action = _CLASS_BY_STEM.get(_stem(token))
        if action is None or _negated(idx, negations):
            continue
        if token == "fim" and idx > 0 and tokens[idx - 1] == "a":
            continue
        if token in _POSTPOSED_ACTIONS:
            before = [i for i in range(max(0, idx - 3), idx) if _is_content(tokens[i])]
            target = before[-1] if before else None
        else:
            target = _target(tokens, idx + 1, _phrase_end(tokens, idx + 1))
        if target is not None:
            found.append((action, _stem(tokens[target])))
    return found


def _swaps_opposite_action(claim: list[str], evidence: list[str]) -> bool:
    evidence_actions = _actions(evidence)
    for action, obj in _actions(claim):
        on_object = {other for other, target in evidence_actions if _related(obj, target)}
        if on_object & _OPPOSITES.get(action, set()) and action not in on_object:
            return True
    return False


def _capitalized(text: str) -> set[str]:
    """Words written with a capital that does not open a sentence: names, places, acronyms."""
    found: set[str] = set()
    for match in re.finditer(r"[^\W\d_]+", text):
        if not match.group()[0].isupper():
            continue
        before = text[max(0, match.start() - 4) : match.start()].rstrip(" *_\"'(\u201c")
        if before and before[-1] not in ".!?:\n":
            found.add(normalize_with_offsets(match.group())[0])
    return found - _GENERIC_NAMES


def _acronyms(text: str) -> set[str]:
    """Acronyms as written ("SUS", "PcD"); none in text set in capitals, where every word
    would look like one."""
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(c.isupper() for c in letters) > len(letters) / 2:
        return set()
    return {
        normalize_with_offsets(word)[0]
        for word in re.findall(r"[^\W\d_]+", text)
        if 2 <= len(word) <= MAX_ACRONYM_LENGTH and sum(c.isupper() for c in word) >= 2
    }


def _supported_words(
    claim: list[str],
    evidence: list[str],
    claim_acronyms: set[str],
    evidence_acronyms: set[str],
) -> set[int]:
    evidence_stems = {_stem(t) for t in evidence if _is_content(t)}
    evidence_initials = _initials(evidence)
    expanded = _acronym_expansions(claim, evidence_acronyms)
    return {
        idx
        for idx, token in enumerate(claim)
        if idx in expanded
        or any(_related(_stem(token), stem) for stem in evidence_stems)
        or (token in claim_acronyms and token in evidence_initials)
    }


def statement_supported(text: str, excerpts: Sequence[str], names: Iterable[str] = ()) -> bool:
    """True when the statement is lexically backed by its excerpts and keeps their polarity.

    Most content words must be found in the excerpts, and every proper name, place, acronym
    and drastic action (privatize, end, repeal, ban) must be. `names` are words of the
    candidate's own name, which the excerpts need not repeat.
    """
    own_names = {normalize_with_offsets(name)[0] for name in names}
    claim = _strip_opening(_tokens(text))
    evidence: list[str] = []
    for excerpt in excerpts:
        evidence.extend([*_tokens(excerpt), "."])
    content = [i for i, t in enumerate(claim) if _is_content(t) and t not in own_names]
    if not content or not any(token.isalpha() for token in evidence):
        return False
    evidence_acronyms = set().union(*map(_acronyms, excerpts))
    supported = _supported_words(claim, evidence, _acronyms(text), evidence_acronyms)
    if len(supported.intersection(content)) < MIN_SHARED_CONTENT * len(content):
        return False
    proper = _capitalized(text)
    evidence_actions = {_CLASS_BY_STEM.get(_stem(token)) for token in evidence}
    if not _ERADICATION.isdisjoint(evidence):
        evidence_actions.add("eradicate")
    for idx in content:
        if idx in supported:
            continue
        action = _CLASS_BY_STEM.get(_stem(claim[idx]))
        backing = _DRASTIC_ACTIONS.get(action or "")
        if claim[idx] in proper or (backing is not None and not backing & evidence_actions):
            return False
    return not _contradicts_negation(claim, evidence) and not _swaps_opposite_action(
        claim, evidence
    )

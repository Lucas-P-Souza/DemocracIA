"""Excerpt extraction for the guessing game.

A chunk is split into Markdown blocks; each block is checked against the rejection rules
and the strongest run of consecutive eligible blocks, ranked by explicit proposal markers,
becomes the excerpt shown to the player.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from democracia.game.masking import (
    EntityMasker,
    GameDenylist,
    contains_mask_token,
    matching_form,
)
from democracia.ingestion.clean import is_readable_text

MAX_EXCERPT_CHARS = 700
MIN_EXCERPT_WORDS = 18
MIN_TITLED_LIST_ITEMS = 3
MIN_LIST_ITEMS = 3

RejectionReason = Literal[
    "table",
    "non_proposal_section",
    "markup_or_garbage",
    "heading_only",
    "style_template",
    "truncated",
    "too_long",
    "mask_token",
    "ambiguous_identifier",
    "denylist",
    "no_proposal_signal",
    "too_short",
    "short_list",
    "connector_start",
    "duplicate",
    "reviewed_reject",
]

PROPOSAL_VERBS = (
    "abrir",
    "acabar",
    "adotar",
    "ampliar",
    "apoiar",
    "assegurar",
    "aumentar",
    "cancelar",
    "combater",
    "concluir",
    "construir",
    "contratar",
    "criar",
    "desburocratizar",
    "desenvolver",
    "desonerar",
    "destinar",
    "dobrar",
    "elevar",
    "eliminar",
    "estabelecer",
    "estatizar",
    "estimular",
    "expandir",
    "extinguir",
    "financiar",
    "fomentar",
    "fortalecer",
    "garantir",
    "implantar",
    "implementar",
    "incentivar",
    "instalar",
    "instituir",
    "integrar",
    "intensificar",
    "investir",
    "lançar",
    "levar",
    "massificar",
    "modernizar",
    "nacionalizar",
    "oferecer",
    "preservar",
    "priorizar",
    "privatizar",
    "proibir",
    "promover",
    "proteger",
    "reajustar",
    "recriar",
    "redimensionar",
    "reduzir",
    "reestatizar",
    "reestruturar",
    "reformar",
    "regulamentar",
    "retomar",
    "revogar",
    "simplificar",
    "taxar",
    "transformar",
    "universalizar",
    "valorizar",
    "zerar",
)

PROPOSAL_NOUNS = (
    "adoção",
    "ampliação",
    "anulação",
    "aumento",
    "cancelamento",
    "construção",
    "contratação",
    "criação",
    "descentralização",
    "desburocratização",
    "desoneração",
    "digitalização",
    "eliminação",
    "estatização",
    "estímulo",
    "expansão",
    "expropriação",
    "extinção",
    "fim",
    "fortalecimento",
    "implantação",
    "implementação",
    "incentivo",
    "instituição",
    "integração",
    "isenção",
    "modernização",
    "nacionalização",
    "obrigatoriedade",
    "plano nacional",
    "privatização",
    "programa",
    "proibição",
    "reajuste",
    "recomposição",
    "redução",
    "reestatização",
    "reestruturação",
    "reformulação",
    "regulamentação",
    "reposição",
    "retomada",
    "reunificação",
    "revisão",
    "revogação",
    "simplificação",
    "taxação",
    "unificação",
    "universalização",
    "valorização",
)

PROPOSAL_AUXILIARIES = (
    "vamos",
    "iremos",
    "vai",
    "irá",
    "irão",
    "propomos",
    "proporemos",
    "pretendemos",
    "deverá",
    "deverão",
    "é preciso",
    "é necessário",
    "é fundamental",
)

ADVOCACY_VERBS = (
    "defendemos",
    "propomos",
    "proporemos",
    "exigimos",
    "lutamos",
    "lutaremos",
)

NON_PROPOSAL_SECTIONS = (
    "sumário",
    "índice",
    "apresentação",
    "introdução",
    "roteiro",
    "carta",
    "mensagem",
    "biografia",
    "trajetória",
    "quem somos",
    "conclusão",
    "considerações finais",
    "referências",
    "agradecimentos",
    "resultados esperados",
    "indicadores",
    "contexto",
    "contextualização",
    "panorama",
    "meta",
    "metas",
    "principais atribuições",
    "atribuições",
)

OPENING_CONNECTORS = (
    "além",
    "ao mesmo tempo",
    "assim",
    "cada um desses",
    "cada uma dessas",
    "com isso",
    "dessa forma",
    "desta forma",
    "diante disso",
    "e",
    "essa",
    "essas",
    "esse",
    "esses",
    "isso",
    "mas",
    "nesse",
    "nessa",
    "neste",
    "nesta",
    "os instrumentos",
    "para isso",
    "para que essa",
    "para que esse",
    "por fim",
    "por isso",
    "portanto",
    "também",
)

# Words that open a sentence but never a proper noun: after an unpunctuated word they mark
# two sentences spliced by the extractor ("trabalhadores A destruição").
_SENTENCE_STARTERS = (
    "A|O|As|Os|Um|Uma|Em|No|Na|Nos|Nas|Para|Com|Por|Se|É|Esse|Essa|Este|Esta|Isso|Não|"
    "Quando|Como|Mas|Hoje|Ao|Aos"
)

_VERBS = "|".join(PROPOSAL_VERBS)
_LEADING_VERB_RE = re.compile(rf"(?:^|[.!?:;]\s+)(?:{_VERBS})\b", re.IGNORECASE | re.MULTILINE)
_AUXILIARY_VERB_RE = re.compile(
    rf"\b(?:{'|'.join(PROPOSAL_AUXILIARIES)})\s+(?:\w+\s+)?(?:{_VERBS})\b", re.IGNORECASE
)
_FUTURE_PLURAL_RE = re.compile(rf"\b(?:{_VERBS})emos\b", re.IGNORECASE)
_FUTURE_THIRD_PERSON_RE = re.compile(rf"\b(?:{_VERBS})(?:á|ão)\b", re.IGNORECASE)
_PARTICIPLES = "|".join(v[:-2] + ("ad" if v.endswith("ar") else "id") for v in PROPOSAL_VERBS)
_FUTURE_PASSIVE_RE = re.compile(
    rf"\bser(?:á|ão)\s+(?:\w+\s+)?(?:{_PARTICIPLES})(?:o|a|os|as)\b", re.IGNORECASE
)
_NOUNS = "|".join(PROPOSAL_NOUNS)
_LEADING_NOUN_RE = re.compile(rf"^(?:{_NOUNS})\b", re.IGNORECASE | re.MULTILINE)
_ADVOCATED_NOUN_RE = re.compile(
    rf"\b(?:{'|'.join(ADVOCACY_VERBS)})\s+(?:(?:o|a|os|as|pela|pelo|pelas|pelos)\s+)?(?:{_NOUNS})\b",
    re.IGNORECASE,
)
_ACTION_START_RE = re.compile(rf"^(?:{_VERBS}|{_NOUNS})\b", re.IGNORECASE)
# Slide layouts extracted column by column glue two bullets into one line
# ("Massificar o esporte de base Fortalecer apoio aos esportistas").
_MERGED_COLUMNS_RE = re.compile(
    r"[a-zà-ÿ]\s+(?:" + "|".join(v.capitalize() for v in PROPOSAL_VERBS) + r")\b"
)

_PICTURE_TEXT_RE = re.compile(
    r"<!--\s*Start of picture text\s*-->.*?<!--\s*End of picture text\s*-->",
    re.DOTALL | re.IGNORECASE,
)
_HTML_RE = re.compile(r"<!--.*?-->|<[^<>]{1,80}>", re.DOTALL)
_LIST_MARKER_RE = re.compile(r"^(?:[-*+•▪●◦➢►]|\d{1,2}[.)])\s+")
_MAX_TITLE_CASE_RATIO = 0.3
_MAX_HEADING_WORDS = 15
# Five capitalized words in a row are a heading or banner glued into running text.
_MAX_CAPS_RUN = 5
# A sentence that resumes in lowercase after a full stop marks two fragments spliced together.
_SPLICED_SENTENCE_RE = re.compile(rf"\b[a-zà-ÿ]{{2,}} (?:{_SENTENCE_STARTERS}) [a-zà-ÿ]")
_OPENING_CONNECTOR_RE = re.compile(rf"^(?:- )?(?:{'|'.join(OPENING_CONNECTORS)})\b", re.IGNORECASE)
_DIAGNOSIS_SECTION_RE = re.compile(r"^diagn[óo]stico\s*(?:$|:|d[oae]s?\b|geral\b)", re.IGNORECASE)
_SECTION_PREFIX_RE = re.compile(
    r"^(?:tema\s+\d+\s*·\s*|[a-z]\)\s*|\d{1,2}(?:\.\d{1,2})*\.?\s+)", re.IGNORECASE
)
_LOWERCASE_AFTER_STOP_RE = re.compile(r"(?<!\betc)(?<!\bex)[.!?] [a-zà-ÿ]{3,}")
_CAPITALIZED_JOINT_RE = re.compile(r"\b([a-zà-ÿ]+) [A-ZÀ-Ý][a-zà-ÿ]+")
_FUNCTION_WORDS = frozenset(
    "a à ao aos as às com como da das de do dos e em entre na nas no nos o os ou para "
    "pela pelas pelo pelos por sem sob sobre um uma".split()
)
_ITEM_ENUMERATOR_RE = re.compile(r"^\d{1,2}[.)]?\s+(?=[A-ZÀ-Ý])")
_HEADING_NUMBER_RE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,5}\.)\s+")
_TERMINAL_RE = re.compile(r"[.!?…][\"'”’)]*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])[\"'”’)]*\s+(?=[\"“(]?[A-ZÀ-Ý0-9])")
_ALLOWED_SYMBOLS = frozenset(".,;:!?()[]\"'“”‘’%$/-–—+&ºª°§…=\n")


@dataclass(frozen=True)
class Block:
    kind: Literal["paragraph", "list", "heading", "markup"]
    lines: tuple[str, ...]
    title: str | None = None

    def render(self) -> str:
        if self.kind != "list":
            return " ".join(self.lines)
        items = "\n".join(f"- {line}" for line in self.lines)
        return f"{self.title}\n{items}" if self.title else items


@dataclass(frozen=True)
class Passage:
    text: str
    score: int
    is_list: bool = False

    @property
    def is_single_sentence(self) -> bool:
        return len(_SENTENCE_SPLIT_RE.split(self.text)) == 1


def _clean_inline(line: str) -> str:
    line = _HTML_RE.sub(" ", line)
    line = re.sub(r"\*+|`", "", line)
    line = re.sub(r"(?<!\w)_+|_+(?!\w)", "", line)
    line = re.sub(r"\s+([.,;:!?)\]])", r"\1", line)
    line = re.sub(r"([(\[])\s+", r"\1", line)
    return re.sub(r"\s+", " ", line).strip()


def _is_unpunctuated_short_line(cleaned: str) -> bool:
    if _TERMINAL_RE.search(cleaned) or cleaned.endswith((":", ";")):
        return False
    return len(cleaned.split()) <= _MAX_HEADING_WORDS


def _continues_previous(previous: str, current: str) -> bool:
    if _TERMINAL_RE.search(previous) or previous.endswith((":", ";")):
        return False
    if _starts_mid_sentence(current):
        return True
    return len(previous.split()) > _MAX_HEADING_WORDS and not _ACTION_START_RE.match(current)


def _source_lines(text: str) -> list[tuple[str, str]]:
    """Return (raw, cleaned) lines, rejoining sentences the PDF extractor broke apart.

    A line that does not end a sentence is the same sentence wrapped across a column or
    page break when the next line starts in lowercase, or when it is a long prose line
    ("... defendendo que a Política" / "Nacional de Desenvolvimento ...").
    """
    lines: list[tuple[str, str]] = []
    for raw in _PICTURE_TEXT_RE.sub("\n", text).splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        cleaned = _clean_inline(stripped.lstrip("#"))
        if not cleaned:
            continue
        if (
            lines
            and not stripped.startswith(("|", "#"))
            and not lines[-1][0].startswith(("|", "#"))
            and not _LIST_MARKER_RE.match(cleaned)
            and _continues_previous(lines[-1][1], cleaned)
        ):
            previous_raw, previous_cleaned = lines[-1]
            lines[-1] = (previous_raw, f"{previous_cleaned} {cleaned}")
            continue
        lines.append((stripped, cleaned))
    return lines


def split_blocks(text: str) -> list[Block]:
    """Split chunk Markdown into paragraphs, grouped list items, headings and markup.

    Headings are "#" lines and short unpunctuated lines set entirely in bold. A bare
    unpunctuated line that opens with a proposal verb or action noun is a list item, since
    slide-style plans write each proposal that way ("Lançar programa nacional de
    cooperativas"); a long one counts only when it does not close the chunk, where it is
    likely cut off.
    """
    blocks: list[Block] = []
    list_items: list[str] = []
    pending_title: str | None = None

    def flush_list() -> None:
        nonlocal pending_title
        if list_items:
            blocks.append(Block("list", tuple(list_items), pending_title))
            list_items.clear()
        pending_title = None

    lines = _source_lines(text)
    for index, (stripped, cleaned) in enumerate(lines):
        if stripped.startswith("|"):
            flush_list()
            blocks.append(Block("markup", (stripped,)))
            continue
        short = _is_unpunctuated_short_line(cleaned)
        is_bold_line = stripped.startswith("**") and stripped.endswith("**")
        if stripped.startswith("#") or (is_bold_line and short):
            flush_list()
            blocks.append(Block("heading", (cleaned,)))
            pending_title = _list_title(cleaned)
            continue
        marker = _LIST_MARKER_RE.match(cleaned)
        if marker:
            item = _ITEM_ENUMERATOR_RE.sub("", cleaned[marker.end() :].strip())
            if item and list_items and _starts_mid_sentence(item):
                list_items[-1] = f"{list_items[-1]} {item}"
            elif item and item not in list_items:
                list_items.append(item)
            continue
        unpunctuated = not _TERMINAL_RE.search(cleaned) and not cleaned.endswith((":", ";"))
        is_last_line = index == len(lines) - 1
        if _ACTION_START_RE.match(cleaned) and (short or (unpunctuated and not is_last_line)):
            list_items.append(cleaned)
            continue
        flush_list()
        blocks.append(Block("paragraph", (cleaned,)))
        if short:
            # A bare unpunctuated line may be a sub-heading or a cut sentence; as a paragraph
            # it fails the completeness check and ends the run instead of joining it.
            pending_title = _list_title(cleaned)
    flush_list()
    return blocks


def _title_case_ratio(line: str) -> float:
    words = re.findall(r"[^\W\d_]{3,}", line)[1:]
    if len(words) < 5:
        return 0.0
    return sum(1 for w in words if w[0].isupper() and not w.isupper()) / len(words)


def _is_glued_labels(line: str) -> bool:
    """Detect slide labels extracted as one run-on line ("Ampliar exportações Janela Única
    de Comércio Exterior").

    Such a line has no closing mark and either many capitalized words without a comma or
    several places where a capitalized word directly follows a content word ("pública
    Escola"). Prose dense in proper nouns still punctuates its clauses.
    """
    if re.search(r"[.;:!?]\W*$", line):
        return False
    if "," not in line and _title_case_ratio(line) > _MAX_TITLE_CASE_RATIO:
        return True
    joints = [m for m in _CAPITALIZED_JOINT_RE.finditer(line) if m.group(1) not in _FUNCTION_WORDS]
    return len(joints) >= 2


def _is_shouting(line: str) -> bool:
    run = 0
    for word in re.findall(r"[^\W\d_]+", line):
        if len(word) == 1:
            continue
        run = run + 1 if word.isupper() else 0
        if run >= _MAX_CAPS_RUN:
            return True
    return False


def _list_title(heading: str) -> str | None:
    title = _HEADING_NUMBER_RE.sub("", heading)
    # All-caps or title-cased run-ons ("Estatais Compras Públicas") are glued slide labels.
    capitalized = [w for w in re.findall(r"[^\W\d_]{3,}", title)[1:] if w[0].isupper()]
    if title.isupper() or len(capitalized) >= 2:
        return None
    return title


def section_headings(section_path: str) -> list[str]:
    parts = (_clean_inline(part.strip().lstrip("#")) for part in section_path.split(">"))
    return [part for part in parts if part]


def _section_label(heading: str) -> str:
    return _SECTION_PREFIX_RE.sub("", heading).strip()


def _opens_with_section_word(heading: str) -> bool:
    label = _section_label(heading)
    if _DIAGNOSIS_SECTION_RE.match(label):
        return True
    form = f"{matching_form(label)} "
    return any(form.startswith(f"{matching_form(word)} ") for word in NON_PROPOSAL_SECTIONS)


def _is_section_word(heading: str) -> bool:
    label = _section_label(heading)
    form = matching_form(label)
    return bool(_DIAGNOSIS_SECTION_RE.match(label)) or any(
        form == matching_form(word) for word in NON_PROPOSAL_SECTIONS
    )


def is_non_proposal_section(section_path: str) -> bool:
    """Tell whether a chunk sits in a section that holds no proposals.

    The deepest heading decides when it opens with a section word ("Diagnóstico do
    Brasil", "Metas nacionais"); an intermediate heading decides only when it is nothing
    but such a word ("Roteiro"). The root heading is ignored unless it is the only one,
    since stale document-level roots ("INTRODUÇÃO") often cover whole plans. Medical
    diagnosis ("Diagnóstico precoce") is not a diagnosis section.
    """
    headings = section_headings(section_path)
    if not headings:
        return False
    if _opens_with_section_word(headings[-1]):
        return True
    return any(_is_section_word(heading) for heading in headings[1:-1])


def proposal_score(text: str) -> int:
    """Count explicit proposal markers.

    Markers are: a listed verb in the infinitive opening a sentence or item ("Criar ..."),
    an auxiliary followed by such a verb ("vamos ampliar"), the future tense of such a verb
    ("garantiremos", "criará", "será ampliado"), an item opened by an action noun
    ("Revogação ...") and an advocacy verb followed by one ("defendemos a redução").
    """
    plain = re.sub(r"(?m)^- ", "", text)
    return (
        len(_LEADING_VERB_RE.findall(plain))
        + len(_AUXILIARY_VERB_RE.findall(plain))
        + len(_FUTURE_PLURAL_RE.findall(plain))
        + len(_FUTURE_THIRD_PERSON_RE.findall(plain))
        + len(_FUTURE_PASSIVE_RE.findall(plain))
        + len(_LEADING_NOUN_RE.findall(plain))
        + len(_ADVOCATED_NOUN_RE.findall(plain))
    )


def _block_score(block: Block, text: str) -> int:
    score = proposal_score(text)
    # A titled list of several items is an agenda even when written as noun phrases
    # ("Atendimento integrado e humanizado"); figures in the items mark statistics instead.
    if (
        block.kind == "list"
        and block.title
        and len(block.lines) >= MIN_TITLED_LIST_ITEMS
        and not any(re.search(r"\d", line) for line in block.lines)
    ):
        score += 1
    return score


def _has_garbage(text: str) -> bool:
    if not is_readable_text(text.replace("-", " "), min_words=3, min_ratio=0.85):
        return True
    if any(not (c.isalnum() or c.isspace() or c in _ALLOWED_SYMBOLS) for c in text):
        return True
    if _MERGED_COLUMNS_RE.search(text) or _LOWERCASE_AFTER_STOP_RE.search(text):
        return True
    if any(_is_glued_labels(line) or _is_shouting(line) for line in text.splitlines()):
        return True
    if _SPLICED_SENTENCE_RE.search(text):
        return True
    words = re.findall(r"[^\W\d_]{3,}", text)
    shouting = [w for w in words if w.isupper()]
    return len(shouting) >= 4 and len(shouting) / len(words) >= 0.5


def _is_style_template(block: Block, template_labels: Sequence[str]) -> bool:
    first = block.lines[0]
    return any(
        re.match(rf"{re.escape(label)}\b[^:.]{{0,60}}[:–—]", first, re.IGNORECASE)
        for label in template_labels
    )


def _normalize_list_item(item: str) -> str:
    """Uniform item punctuation and capitalization.

    Plans differ in how they close bullets (";", ".", nothing) and open them, which would
    identify the author of a list without reading it.
    """
    item = item.rstrip(" ;,.")
    return f"{item[:1].upper()}{item[1:]}." if item else item


def _trim_to_sentences(paragraph: str, max_chars: int) -> str | None:
    kept: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
        if not _TERMINAL_RE.search(sentence):
            break
        if kept and len(" ".join([*kept, sentence])) > max_chars:
            break
        kept.append(sentence)
    return " ".join(kept) if kept else None


def _starts_mid_sentence(text: str) -> bool:
    first = text.lstrip("\"'“(")[:1]
    return first.isalpha() and first.islower()


def evaluate_block(
    block: Block,
    candidate_slug: str,
    masker: EntityMasker,
    denylist: GameDenylist,
) -> tuple[Passage | None, RejectionReason | None]:
    """Return the passage a block contributes to an excerpt, or the rule that rejects it."""
    if block.kind == "markup":
        return None, "markup_or_garbage"
    if block.kind == "heading":
        return None, "heading_only"
    if _is_style_template(block, denylist.template_labels):
        return None, "style_template"
    if _starts_mid_sentence(block.lines[0]):
        return None, "truncated"
    if block.title is not None and _starts_mid_sentence(block.title):
        # A list introduced by a cut sentence ("serão espaços de") is its continuation.
        return None, "truncated"

    if block.kind == "paragraph":
        trimmed = _trim_to_sentences(block.lines[0], MAX_EXCERPT_CHARS)
        if trimmed is None:
            return None, "truncated"
        text = trimmed
    else:
        # A glued slide bullet spoils only itself; the rest of the list stays usable.
        items = [
            item
            for item in block.lines
            if not (_MERGED_COLUMNS_RE.search(item) or _is_glued_labels(item))
        ]
        if not items:
            return None, "markup_or_garbage"
        if len(items) < MIN_LIST_ITEMS:
            return None, "short_list"
        while len(items) > 1 and len(Block("list", tuple(items), block.title).render()) > (
            MAX_EXCERPT_CHARS
        ):
            items.pop()
        block = Block("list", tuple(_normalize_list_item(item) for item in items), block.title)
        text = block.render()
    if len(text) > MAX_EXCERPT_CHARS * 1.5:
        return None, "too_long"

    if _has_garbage(text):
        return None, "markup_or_garbage"
    if contains_mask_token(masker.mask(text)):
        return None, "mask_token"
    if masker.has_ambiguous_identifier(text):
        return None, "ambiguous_identifier"
    if denylist.find_leak(text, candidate_slug):
        return None, "denylist"
    return Passage(text, _block_score(block, text), is_list=block.kind == "list"), None


def _join(passages: Sequence[Passage]) -> str:
    return "\n\n".join(p.text for p in passages)


def _word_count(passages: Sequence[Passage]) -> int:
    return len(_join(passages).split())


def _can_open_window(passages: Sequence[Passage], start: int) -> bool:
    passage = passages[start]
    if _OPENING_CONNECTOR_RE.match(passage.text):
        return False
    if passage.score > 0:
        return True
    # A lead-in without markers must be short context for the passage that follows.
    lead_in = not passage.is_list and passage.is_single_sentence
    return lead_in and start + 1 < len(passages) and passages[start + 1].score > 0


def best_window(passages: Sequence[Passage]) -> tuple[Passage | None, RejectionReason | None]:
    """Pick the contiguous passages with the most proposal markers.

    A window opens at a scoring passage, or at a one-sentence lead-in right before one,
    never at a connector that leans on omitted context ("Por isso", "Além disso"). It grows
    up to `MAX_EXCERPT_CHARS` and drops trailing passages without markers once it is long
    enough.
    """
    if all(p.score == 0 for p in passages):
        return None, "no_proposal_signal"
    best: Passage | None = None
    reason: RejectionReason = "connector_start"
    for start in range(len(passages)):
        if not _can_open_window(passages, start):
            continue
        window: list[Passage] = []
        for passage in passages[start:]:
            if window and len(_join([*window, passage])) > MAX_EXCERPT_CHARS:
                break
            window.append(passage)
        while (
            len(window) > 1
            and window[-1].score == 0
            and _word_count(window[:-1]) >= MIN_EXCERPT_WORDS
        ):
            window.pop()
        score = sum(p.score for p in window)
        if score == 0 or _word_count(window) < MIN_EXCERPT_WORDS:
            reason = "too_short"
            continue
        if best is None or score > best.score:
            best = Passage(_join(window), score)
    return best, None if best else reason


def extract_excerpt(
    text: str,
    candidate_slug: str,
    masker: EntityMasker,
    denylist: GameDenylist,
    rejections: Counter[str],
) -> Passage | None:
    """Return the best excerpt in a chunk, recording every rule that rejects a block.

    Unnumbered headings never end a run of eligible blocks; numbered sub-headings and any
    other rejected block do, so an excerpt never stitches two numbered sub-proposals or
    text across a dropped leak or broken passage.
    """
    runs: list[list[Passage]] = [[]]
    for block in split_blocks(text):
        passage, reason = evaluate_block(block, candidate_slug, masker, denylist)
        if passage is None:
            if reason is not None:
                rejections[reason] += 1
            numbered_heading = reason == "heading_only" and bool(
                _HEADING_NUMBER_RE.match(block.lines[0])
            )
            if (reason != "heading_only" or numbered_heading) and runs[-1]:
                runs.append([])
            continue
        runs[-1].append(passage)

    best: Passage | None = None
    for run in runs:
        if not run:
            continue
        window, window_reason = best_window(run)
        if window is None:
            if window_reason is not None:
                rejections[window_reason] += 1
            continue
        if best is None or window.score > best.score:
            best = window
    return best


def render_full_text(text: str) -> str:
    return "\n\n".join(block.render() for block in split_blocks(text) if block.kind != "markup")

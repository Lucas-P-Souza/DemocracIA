import re
import unicodedata
from typing import Literal

from democracia.schemas import Block, PageText

_TOP_LEVEL_PATTERN = re.compile(
    r"^(?:\*\*)?(?:TEMA|EIXO|DIRETRIZ|CAPÍTULO|CAPITULO|PILAR|PARTE)\s+\d+\b",
    re.IGNORECASE,
)


def is_toc_title(title: str) -> bool:
    decomposed = unicodedata.normalize("NFKD", title)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()
    norm = re.sub(r"[\d\W_]+", "", stripped)
    return norm in (
        "sumario",
        "indice",
        "sumariogeral",
        "indicegeral",
        "indicetematico",
        "indicesumario",
        "sumarioindice",
        "tabeladeconteudo",
        "sumariodeconteudo",
    )


CONTENT_HEADING_MIN_LEVEL = 4
CONTENT_HEADING_MIN_WORDS = 7
CONTENT_COLON_LINE_MIN_WORDS = 8
INFERRED_HEADING_LEVEL = 7


def _is_heuristic_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) >= 120 or stripped.endswith("."):
        return False

    clean = stripped.replace("*", "").strip()
    if _TOP_LEVEL_PATTERN.match(clean):
        return True

    is_upper = stripped.isupper() and any(c.isalpha() for c in stripped) and len(clean) >= 4
    ends_with_colon = (
        stripped.endswith(":")
        and len(clean) >= 4
        and "," not in clean
        and len(clean.split()) < CONTENT_COLON_LINE_MIN_WORDS
    )
    return is_upper or ends_with_colon


def _is_sentence_heading(level: int, title: str) -> bool:
    """Deep headings written as full sentences carry proposals, not section names."""
    return level >= CONTENT_HEADING_MIN_LEVEL and len(title.split()) >= CONTENT_HEADING_MIN_WORDS


class _BlockBuilder:
    def __init__(self, candidate: str) -> None:
        self.candidate = candidate
        self.blocks: list[Block] = []
        self.section_stack: list[tuple[int, str]] = []
        self.lines: list[str] = []
        self.block_type: Literal["paragraph", "list", "table"] = "paragraph"
        self.pending_heading: str | None = None
        self.heading_without_content = False

    def flush(self, page_number: int) -> None:
        text = "\n".join(self.lines).strip()
        self.lines.clear()
        if not text:
            return
        if self.pending_heading and self.block_type != "table":
            text = f"{self.pending_heading}\n{text}"
            self.pending_heading = None
        path = " > ".join(title for _, title in self.section_stack)
        self.blocks.append(
            Block(
                candidate=self.candidate,
                page_number=page_number,
                section_path=path,
                block_type=self.block_type,
                text=text,
            )
        )
        self.heading_without_content = False

    def open_section(self, page_number: int, level: int, title: str) -> None:
        """Push a heading; consecutive headings with no text between them are combined.

        A title broken over several same-level heading lines ("PESSOAS COM DEFICIÊNCIA OU" +
        "DOENÇAS RARAS") becomes one title; a deeper heading right after its parent keeps both
        in the text of the first block.
        """
        self.flush(page_number)
        follows_heading = self.heading_without_content and bool(self.section_stack)
        if follows_heading and self.section_stack[-1][0] == level:
            _, previous = self.section_stack.pop()
            title = f"{previous} {title}"
        if self.section_stack and is_toc_title(self.section_stack[0][1]):
            self.section_stack.clear()
        while self.section_stack and self.section_stack[-1][0] >= level:
            self.section_stack.pop()
        self.section_stack.append((level, title))
        if is_toc_title(title):
            self.pending_heading = None
        elif (
            follows_heading and self.pending_heading and not title.startswith(self.pending_heading)
        ):
            self.pending_heading = f"{self.pending_heading}\n{title}"
        else:
            self.pending_heading = title
        self.heading_without_content = True

    def add_line(
        self, page_number: int, line: str, block_type: Literal["paragraph", "list", "table"]
    ) -> None:
        if self.lines and block_type != self.block_type:
            self.flush(page_number)
        self.block_type = block_type
        self.lines.append(line)


def structure_pages(pages: list[PageText]) -> list[Block]:
    """Segment page Markdown into typed blocks while tracking hierarchical section paths."""
    builder: _BlockBuilder | None = None

    for page in pages:
        if builder is None:
            builder = _BlockBuilder(page.candidate)
        page_number = page.page_number

        for line in page.markdown.split("\n"):
            stripped = line.strip()
            if not stripped:
                builder.flush(page_number)
                builder.block_type = "paragraph"
                continue

            header_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if header_match:
                level = len(header_match.group(1))
                title = header_match.group(2).strip()
                clean_title = title.replace("*", "").strip()
                if _TOP_LEVEL_PATTERN.match(clean_title):
                    level = 1
                if _is_sentence_heading(level, clean_title):
                    builder.add_line(page_number, title, "paragraph")
                else:
                    builder.open_section(page_number, level, title)
                continue

            if _is_heuristic_heading(stripped):
                title = stripped.rstrip(":").strip()
                clean_title = title.replace("*", "").strip()
                level = 1 if _TOP_LEVEL_PATTERN.match(clean_title) else INFERRED_HEADING_LEVEL
                builder.open_section(page_number, level, title)
                continue

            if stripped.startswith("|"):
                builder.add_line(page_number, line, "table")
                continue

            is_list_item = bool(
                re.match(r"^[\*\-\+•]\s", stripped) or re.match(r"^\d+[\.\)]\s", stripped)
            )
            if is_list_item:
                builder.add_line(page_number, line, "list")
            elif builder.block_type == "list" and builder.lines:
                builder.add_line(page_number, line, "list")
            else:
                builder.add_line(page_number, line, "paragraph")

        builder.flush(page_number)

    return builder.blocks if builder else []

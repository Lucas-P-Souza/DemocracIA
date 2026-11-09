import re
import unicodedata
from typing import Literal

from democracia.schemas import Block, PageText

_TOP_LEVEL_PATTERN = re.compile(
    r"^(?:\*\*)?(?:TEMA|EIXO|DIRETRIZ|CAPÍTULO|CAPITULO|PILAR|PARTE)\s+\d+\b",
    re.IGNORECASE,
)


def _is_toc_title(title: str) -> bool:
    decomposed = unicodedata.normalize("NFKD", title)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c)).lower()
    norm = re.sub(r"[\d\W_]+", "", stripped)
    return norm in (
        "sumario",
        "indice",
        "sumariogeral",
        "indicegeral",
        "tabeladeconteudo",
        "sumariodeconteudo",
    )


def _is_heuristic_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) >= 120 or stripped.endswith("."):
        return False

    clean = stripped.replace("*", "").strip()
    if _TOP_LEVEL_PATTERN.match(clean):
        return True

    is_upper = stripped.isupper() and any(c.isalpha() for c in stripped) and len(clean) >= 4
    ends_with_colon = stripped.endswith(":") and len(clean) >= 4
    return is_upper or ends_with_colon


def _flush_block(
    blocks: list[Block],
    candidate: str,
    page_number: int,
    section_stack: list[tuple[int, str]],
    block_type: Literal["paragraph", "list", "table"],
    lines: list[str],
) -> None:
    if not lines:
        return

    text = "\n".join(lines).strip()
    lines.clear()
    if not text:
        return

    path = " > ".join(title for _, title in section_stack) if section_stack else ""
    blocks.append(
        Block(
            candidate=candidate,
            page_number=page_number,
            section_path=path,
            block_type=block_type,
            text=text,
        )
    )


def structure_pages(pages: list[PageText]) -> list[Block]:
    """Segment page Markdown into typed blocks while tracking hierarchical section paths."""
    blocks: list[Block] = []
    section_stack: list[tuple[int, str]] = []

    for page in pages:
        current_lines: list[str] = []
        current_type: Literal["paragraph", "list", "table"] = "paragraph"
        in_table = False

        for line in page.markdown.split("\n"):
            stripped = line.strip()
            if not stripped:
                _flush_block(
                    blocks,
                    page.candidate,
                    page.page_number,
                    section_stack,
                    current_type,
                    current_lines,
                )
                in_table = False
                continue

            header_match = re.match(r"^(#{1,6})\s+(.+)$", stripped)
            if header_match:
                _flush_block(
                    blocks,
                    page.candidate,
                    page.page_number,
                    section_stack,
                    current_type,
                    current_lines,
                )
                level = len(header_match.group(1))
                title = header_match.group(2).strip()
                clean_title = title.replace("*", "").strip()
                if _TOP_LEVEL_PATTERN.match(clean_title):
                    level = 1
                if section_stack and _is_toc_title(section_stack[0][1]):
                    section_stack.clear()
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, title))
                continue

            if _is_heuristic_heading(stripped):
                _flush_block(
                    blocks,
                    page.candidate,
                    page.page_number,
                    section_stack,
                    current_type,
                    current_lines,
                )
                title = stripped.rstrip(":").strip()
                clean_title = title.replace("*", "").strip()
                level = 1 if _TOP_LEVEL_PATTERN.match(clean_title) else 2
                if section_stack and _is_toc_title(section_stack[0][1]):
                    section_stack.clear()
                while section_stack and section_stack[-1][0] >= level:
                    section_stack.pop()
                section_stack.append((level, title))
                continue

            if stripped.startswith("|"):
                if current_type != "table":
                    _flush_block(
                        blocks,
                        page.candidate,
                        page.page_number,
                        section_stack,
                        current_type,
                        current_lines,
                    )
                    current_type = "table"
                in_table = True
                current_lines.append(line)
                continue

            if in_table:
                _flush_block(
                    blocks,
                    page.candidate,
                    page.page_number,
                    section_stack,
                    current_type,
                    current_lines,
                )
                in_table = False
                current_type = "paragraph"

            is_list_item = bool(
                re.match(r"^[\*\-\+]\s", stripped) or re.match(r"^\d+[\.\)]\s", stripped)
            )
            if is_list_item:
                if current_type != "list":
                    _flush_block(
                        blocks,
                        page.candidate,
                        page.page_number,
                        section_stack,
                        current_type,
                        current_lines,
                    )
                    current_type = "list"
                current_lines.append(line)
                continue

            if current_type in ("list", "table"):
                current_lines.append(line)
            else:
                current_type = "paragraph"
                current_lines.append(line)

        _flush_block(
            blocks,
            page.candidate,
            page.page_number,
            section_stack,
            current_type,
            current_lines,
        )

    return blocks

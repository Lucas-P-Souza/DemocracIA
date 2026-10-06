import re
from typing import Literal

from democracia.schemas import Block, PageText


def _is_heuristic_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) >= 80 or stripped.endswith("."):
        return False

    is_upper = stripped.isupper() and any(c.isalpha() for c in stripped)
    ends_with_colon = stripped.endswith(":")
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
                level = 2
                title = stripped.rstrip(":").strip()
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

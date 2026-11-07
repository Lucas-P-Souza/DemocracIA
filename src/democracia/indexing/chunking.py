import hashlib
import re
from functools import lru_cache

from transformers import AutoTokenizer

from democracia.schemas import Block, Candidate, Chunk
from democracia.settings import settings


@lru_cache(maxsize=1)
def _get_tokenizer():
    return AutoTokenizer.from_pretrained(settings.embed_model)


def _generate_chunk_id(slug: str, start_page: int, text: str) -> str:
    payload = f"{slug}|{start_page}|{text}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _count_tokens(text: str) -> int:
    return len(_get_tokenizer().encode(text, add_special_tokens=False))


def _format_embedding_text(candidate: Candidate, section_path: str, text: str) -> str:
    display_name = candidate.ballot_name or candidate.name
    return f"[{display_name} | {section_path}]\n{text}"


def _build_chunk(
    candidate: Candidate,
    start_page: int,
    end_page: int,
    section_path: str,
    chunk_type: str,
    text: str,
) -> Chunk:
    emb_text = _format_embedding_text(candidate, section_path, text)
    return Chunk(
        chunk_id=_generate_chunk_id(candidate.slug, start_page, text),
        candidate=candidate.slug,
        party=candidate.party_acronym,
        start_page=start_page,
        end_page=end_page,
        section_path=section_path,
        chunk_type=chunk_type,  # type: ignore[arg-type]
        text=text,
        embedding_text=emb_text,
        token_count=_count_tokens(emb_text),
    )


def _split_table(block: Block, candidate: Candidate, max_tokens: int) -> list[Chunk]:
    lines = [line.strip() for line in block.text.split("\n") if line.strip()]
    if not lines:
        return []

    if len(lines) == 1:
        return [
            _build_chunk(
                candidate,
                block.page_number,
                block.page_number,
                block.section_path,
                "table",
                lines[0],
            )
        ]

    has_separator = bool(len(lines) > 1 and re.match(r"^\|?[\s\-:|]+\|?$", lines[1]))
    if has_separator:
        header_lines = [lines[0], lines[1]]
        data_rows = lines[2:]
    else:
        header_lines = [lines[0]]
        data_rows = lines[1:]

    if not data_rows:
        return [
            _build_chunk(
                candidate,
                block.page_number,
                block.page_number,
                block.section_path,
                "table",
                "\n".join(lines),
            )
        ]

    header_text = "\n".join(header_lines)
    header_tokens = _count_tokens(header_text)

    chunks: list[Chunk] = []
    current_lines = list(header_lines)
    current_tokens = header_tokens
    start_page = block.page_number

    for row in data_rows:
        row_tokens = _count_tokens(row)
        if current_tokens + row_tokens > max_tokens and len(current_lines) > len(header_lines):
            chunks.append(
                _build_chunk(
                    candidate,
                    start_page,
                    block.page_number,
                    block.section_path,
                    "table",
                    "\n".join(current_lines),
                )
            )
            current_lines = list(header_lines) + [row]
            current_tokens = header_tokens + row_tokens
            start_page = block.page_number
        else:
            current_lines.append(row)
            current_tokens += row_tokens

    if len(current_lines) > len(header_lines):
        chunks.append(
            _build_chunk(
                candidate,
                start_page,
                block.page_number,
                block.section_path,
                "table",
                "\n".join(current_lines),
            )
        )

    return chunks


def _split_list(block: Block, candidate: Candidate, max_tokens: int) -> list[Chunk]:
    lines = block.text.split("\n")
    chunks: list[Chunk] = []
    current_items: list[str] = []
    current_tokens = 0
    start_page = block.page_number

    for line in lines:
        line_tokens = _count_tokens(line)
        if current_tokens + line_tokens > max_tokens and current_items:
            chunks.append(
                _build_chunk(
                    candidate,
                    start_page,
                    block.page_number,
                    block.section_path,
                    "list",
                    "\n".join(current_items),
                )
            )
            current_items = [line]
            current_tokens = line_tokens
            start_page = block.page_number
        else:
            current_items.append(line)
            current_tokens += line_tokens

    if current_items:
        chunks.append(
            _build_chunk(
                candidate,
                start_page,
                block.page_number,
                block.section_path,
                "list",
                "\n".join(current_items),
            )
        )

    return chunks


def _split_paragraph(
    text: str,
    candidate: Candidate,
    block: Block,
    overlap_ratio: float,
    max_tokens: int,
) -> list[Chunk]:
    tokenizer = _get_tokenizer()
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks: list[Chunk] = []

    overlap_tokens = int(max_tokens * overlap_ratio)
    stride = max(1, max_tokens - overlap_tokens)

    for i in range(0, len(tokens), stride):
        chunk_tokens = tokens[i : i + max_tokens]
        chunk_text = str(tokenizer.decode(chunk_tokens))
        chunks.append(
            _build_chunk(
                candidate,
                block.page_number,
                block.page_number,
                block.section_path,
                "text",
                chunk_text,
            )
        )

    return chunks


def chunk_blocks(blocks: list[Block], candidate: Candidate) -> list[Chunk]:
    """Group and split structural blocks into token-bounded chunks with contextual prefixes."""
    chunks: list[Chunk] = []
    current_blocks: list[Block] = []
    current_tokens = 0

    target_tokens = settings.chunk_target_tokens
    max_tokens = settings.chunk_max_tokens
    overlap_ratio = settings.chunk_overlap_ratio

    def flush_paragraph_group() -> None:
        nonlocal current_blocks, current_tokens
        if not current_blocks:
            return

        text = "\n\n".join(b.text for b in current_blocks)
        start_page = current_blocks[0].page_number
        end_page = current_blocks[-1].page_number
        section_path = current_blocks[0].section_path
        total_tokens = _count_tokens(text)

        if total_tokens > max_tokens:
            chunks.extend(
                _split_paragraph(text, candidate, current_blocks[0], overlap_ratio, max_tokens)
            )
        else:
            chunks.append(_build_chunk(candidate, start_page, end_page, section_path, "text", text))

        current_blocks = []
        current_tokens = 0

    for block in blocks:
        block_tokens = _count_tokens(block.text)

        if block.block_type == "table":
            flush_paragraph_group()
            if block_tokens > max_tokens:
                chunks.extend(_split_table(block, candidate, max_tokens))
            else:
                chunks.append(
                    _build_chunk(
                        candidate,
                        block.page_number,
                        block.page_number,
                        block.section_path,
                        "table",
                        block.text,
                    )
                )
            continue

        if block.block_type == "list":
            flush_paragraph_group()
            if block_tokens > max_tokens:
                chunks.extend(_split_list(block, candidate, max_tokens))
            else:
                chunks.append(
                    _build_chunk(
                        candidate,
                        block.page_number,
                        block.page_number,
                        block.section_path,
                        "list",
                        block.text,
                    )
                )
            continue

        if not current_blocks:
            current_blocks.append(block)
            current_tokens = block_tokens
        elif (
            block.section_path == current_blocks[0].section_path
            and current_tokens + block_tokens <= target_tokens
        ):
            current_blocks.append(block)
            current_tokens += block_tokens
        else:
            flush_paragraph_group()
            current_blocks = [block]
            current_tokens = block_tokens

    flush_paragraph_group()

    final_chunks: list[Chunk] = []
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        if chunk.token_count < 35 and chunk.chunk_type in ("text", "list"):
            if re.fullmatch(r"[\d\W_]+", chunk.text.strip()):
                i += 1
                continue

            if (
                final_chunks
                and final_chunks[-1].section_path == chunk.section_path
                and final_chunks[-1].chunk_type in ("text", "list")
            ):
                prev = final_chunks.pop()
                merged_type = (
                    "list" if (prev.chunk_type == "list" and chunk.chunk_type == "list") else "text"
                )
                delimiter = (
                    "\n" if (prev.chunk_type == "list" and chunk.chunk_type == "list") else "\n\n"
                )
                merged_text = f"{prev.text}{delimiter}{chunk.text}"
                final_chunks.append(
                    _build_chunk(
                        candidate,
                        prev.start_page,
                        chunk.end_page,
                        chunk.section_path,
                        merged_type,
                        merged_text,
                    )
                )
            elif (
                i + 1 < len(chunks)
                and chunks[i + 1].section_path == chunk.section_path
                and chunks[i + 1].chunk_type in ("text", "list")
            ):
                nxt = chunks[i + 1]
                merged_type = (
                    "list" if (chunk.chunk_type == "list" and nxt.chunk_type == "list") else "text"
                )
                delimiter = (
                    "\n" if (chunk.chunk_type == "list" and nxt.chunk_type == "list") else "\n\n"
                )
                merged_text = f"{chunk.text}{delimiter}{nxt.text}"
                chunks[i + 1] = _build_chunk(
                    candidate,
                    chunk.start_page,
                    nxt.end_page,
                    chunk.section_path,
                    merged_type,
                    merged_text,
                )
            else:
                final_chunks.append(chunk)
        else:
            final_chunks.append(chunk)
        i += 1

    for idx, chunk in enumerate(final_chunks):
        chunk.chunk_id = f"{chunk.chunk_id}_{idx}"

    return final_chunks

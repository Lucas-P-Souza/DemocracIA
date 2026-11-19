import hashlib
import re
from functools import lru_cache

from transformers import AutoTokenizer

from democracia.ingestion.clean import is_graphic_noise, is_readable_text
from democracia.schemas import Block, Candidate, Chunk
from democracia.settings import settings


@lru_cache(maxsize=1)
def _get_tokenizer():
    return AutoTokenizer.from_pretrained(settings.embed_model)


MIN_CHUNK_TEXT_TOKENS = 35
MIN_TABLE_ALNUM_CHARS = 6


def _generate_chunk_id(slug: str, start_page: int, section_path: str, text: str) -> str:
    payload = f"{slug}|{start_page}|{section_path}|{text}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _count_tokens(text: str) -> int:
    return len(_get_tokenizer().encode(text, add_special_tokens=False))


def _format_embedding_text(candidate: Candidate, section_path: str, text: str) -> str:
    display_name = candidate.ballot_name or candidate.name
    return f"[{display_name} | {section_path}]\n{text}"


def _text_budget(candidate: Candidate, section_path: str, max_tokens: int) -> int:
    """Token room left for the chunk text once the contextual prefix is counted.

    The embedder sees the prefixed text, so the limit applies to that whole string. A very
    long section path cannot squeeze the text below half of the limit.
    """
    prefix_tokens = _count_tokens(_format_embedding_text(candidate, section_path, ""))
    return max(max_tokens - prefix_tokens, max_tokens // 2)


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
        chunk_id=_generate_chunk_id(candidate.slug, start_page, section_path, text),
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
    max_tokens = _text_budget(candidate, block.section_path, max_tokens)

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
    max_tokens = _text_budget(candidate, block.section_path, max_tokens)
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
    max_tokens = _text_budget(candidate, block.section_path, max_tokens)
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


def _chunk_single_block(
    block: Block, candidate: Candidate, overlap_ratio: float, max_tokens: int
) -> list[Chunk]:
    chunk_type = "list" if block.block_type == "list" else "text"
    if _count_tokens(block.text) <= _text_budget(candidate, block.section_path, max_tokens):
        return [
            _build_chunk(
                candidate,
                block.page_number,
                block.page_number,
                block.section_path,
                chunk_type,
                block.text,
            )
        ]
    if block.block_type == "list":
        return _split_list(block, candidate, max_tokens)
    return _split_paragraph(block.text, candidate, block, overlap_ratio, max_tokens)


def chunk_blocks(blocks: list[Block], candidate: Candidate) -> list[Chunk]:
    """Group and split structural blocks into token-bounded chunks with contextual prefixes.

    Paragraph and list blocks of the same section are grouped up to the target size, so
    bullet lists stay together with their introduction instead of becoming one chunk per item.
    Tables are chunked on their own and split by rows with the header repeated.
    """
    chunks: list[Chunk] = []
    current_blocks: list[Block] = []
    current_tokens = 0

    target_tokens = settings.chunk_target_tokens
    max_tokens = settings.chunk_max_tokens
    overlap_ratio = settings.chunk_overlap_ratio

    def flush_group() -> None:
        nonlocal current_blocks, current_tokens
        if not current_blocks:
            return

        text = "\n\n".join(b.text for b in current_blocks)
        start_page = current_blocks[0].page_number
        end_page = current_blocks[-1].page_number
        section_path = current_blocks[0].section_path
        if _count_tokens(text) <= _text_budget(candidate, section_path, max_tokens):
            is_list = all(b.block_type == "list" for b in current_blocks)
            chunk_type = "list" if is_list else "text"
            chunks.append(
                _build_chunk(candidate, start_page, end_page, section_path, chunk_type, text)
            )
        else:
            for block in current_blocks:
                chunks.extend(_chunk_single_block(block, candidate, overlap_ratio, max_tokens))

        current_blocks = []
        current_tokens = 0

    for block in blocks:
        block_tokens = _count_tokens(block.text)

        if block.block_type == "table":
            flush_group()
            if block_tokens > _text_budget(candidate, block.section_path, max_tokens):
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

        if current_blocks and (
            block.section_path != current_blocks[0].section_path
            or current_tokens + block_tokens > target_tokens
        ):
            flush_group()
        current_blocks.append(block)
        current_tokens += block_tokens

    flush_group()

    final_chunks = [c for c in _merge_small_chunks(chunks, candidate) if _has_content(c)]
    return _deduplicate_ids(final_chunks)


def _has_content(chunk: Chunk) -> bool:
    """Drop OCR noise and empty pseudo-tables that carry no searchable language."""
    if chunk.chunk_type == "table":
        return sum(c.isalnum() for c in chunk.text) >= MIN_TABLE_ALNUM_CHARS
    return not is_graphic_noise(chunk.text) and is_readable_text(
        chunk.text, min_words=3, min_ratio=0.5
    )


def _is_merge_target(chunk: Chunk, small: Chunk, *, following: bool) -> bool:
    if chunk.chunk_type not in ("text", "list"):
        return False
    if chunk.section_path == small.section_path:
        return True
    return following and chunk.section_path.startswith(f"{small.section_path} > ")


def _merge_small_chunks(chunks: list[Chunk], candidate: Candidate) -> list[Chunk]:
    """Fold undersized chunks into a neighbour of the same section.

    A chunk that only carries a heading (and maybe a subtitle) is attached to the first
    chunk of its subsection, which keeps the heading text next to the content it introduces.
    """
    final_chunks: list[Chunk] = []
    max_tokens = settings.chunk_max_tokens
    i = 0
    while i < len(chunks):
        chunk = chunks[i]
        is_small = (
            chunk.chunk_type in ("text", "list")
            and _count_tokens(chunk.text) < MIN_CHUNK_TEXT_TOKENS
        )
        if not is_small:
            final_chunks.append(chunk)
            i += 1
            continue

        if re.fullmatch(r"[\d\W_]+", chunk.text.strip()):
            i += 1
            continue

        prev = final_chunks[-1] if final_chunks else None
        nxt = chunks[i + 1] if i + 1 < len(chunks) else None
        if prev and _is_merge_target(prev, chunk, following=False):
            merged = _merge_pair(prev, chunk, candidate)
            if merged.token_count <= max_tokens:
                final_chunks[-1] = merged
                i += 1
                continue
        if nxt and _is_merge_target(nxt, chunk, following=True):
            merged = _merge_pair(chunk, nxt, candidate)
            if merged.token_count <= max_tokens:
                chunks[i + 1] = merged
                i += 1
                continue
        final_chunks.append(chunk)
        i += 1
    return final_chunks


def _merge_pair(first: Chunk, second: Chunk, candidate: Candidate) -> Chunk:
    both_lists = first.chunk_type == "list" and second.chunk_type == "list"
    delimiter = "\n" if both_lists else "\n\n"
    section_path = max(first.section_path, second.section_path, key=len)
    return _build_chunk(
        candidate,
        first.start_page,
        second.end_page,
        section_path,
        "list" if both_lists else "text",
        f"{first.text}{delimiter}{second.text}",
    )


def _deduplicate_ids(chunks: list[Chunk]) -> list[Chunk]:
    """Keep content-derived IDs stable; only identical repeated chunks get an occurrence suffix."""
    seen: dict[str, int] = {}
    for chunk in chunks:
        count = seen.get(chunk.chunk_id, 0)
        seen[chunk.chunk_id] = count + 1
        if count:
            chunk.chunk_id = f"{chunk.chunk_id}_{count}"
    return chunks

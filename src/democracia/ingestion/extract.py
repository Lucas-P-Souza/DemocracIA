import logging
from pathlib import Path
from typing import Literal

import fitz
import pymupdf4llm

from democracia.ingestion.clean import is_readable_text
from democracia.schemas import PageText

logger = logging.getLogger(__name__)

OCR_LANGUAGE = "por"
OCR_DPI = 300


def extract_pdf(path: Path, slug: str, min_chars_for_ocr: int = 200) -> list[PageText]:
    """Extract per-page Markdown from a PDF, falling back to Tesseract OCR on sparse pages."""
    logger.info("Extracting PDF: %s", path)

    md_pages = pymupdf4llm.to_markdown(
        str(path), page_chunks=True, ocr_language=OCR_LANGUAGE, ocr_dpi=OCR_DPI
    )
    pages: list[PageText] = []
    doc = None

    try:
        for idx, page_data in enumerate(md_pages):
            page_number = idx + 1
            text = page_data.get("text", "")
            char_count = len(text.strip())
            extraction_method: Literal["layout", "ocr"] = "layout"

            if char_count < min_chars_for_ocr:
                if doc is None:
                    doc = fitz.open(path)

                try:
                    fitz_page = doc[idx]
                    ocr_text = fitz_page.get_textpage_ocr(
                        flags=fitz.TEXT_PRESERVE_WHITESPACE,
                        language=OCR_LANGUAGE,
                        dpi=OCR_DPI,
                        full=True,
                    ).extractText()

                    if len(ocr_text.strip()) > char_count and is_readable_text(ocr_text):
                        text = ocr_text
                        char_count = len(text.strip())
                        extraction_method = "ocr"
                except Exception as exc:
                    logger.warning("OCR fallback failed on page %d: %s", page_number, exc)

            pages.append(
                PageText(
                    candidate=slug,
                    page_number=page_number,
                    markdown=text,
                    extraction_method=extraction_method,
                    char_count=char_count,
                )
            )
    finally:
        if doc is not None:
            doc.close()

    logger.info("Extracted %d pages from %s", len(pages), path.name)
    return pages

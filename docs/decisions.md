# Architecture Decision Log (ADRs)

## ADR-001: Hybrid PDF Extraction with PyMuPDF4LLM and Selective OCR Fallback
- **Date:** 2026-10-06
- **Status:** Accepted
- **Context:** Candidate government plans registered with the TSE vary significantly in layout quality, ranging from clean digital text to multi-column layouts, embedded tables, and scanned pages.
- **Decision:** Use `pymupdf4llm` as the primary layout-aware extractor (`to_markdown(page_chunks=True)`), falling back to `pymupdf` raw text extraction when a page yields fewer than 80 characters, and invoking `pytesseract` (`por`, 300 DPI) only when digital extraction fails to reach the 80-character threshold.
- **Consequences:** Preserves Markdown heading hierarchy and table structure on digital pages while avoiding slow full-document OCR on clean PDFs.

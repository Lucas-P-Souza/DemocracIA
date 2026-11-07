import re
import unicodedata


def normalize(text: str | None) -> str:
    """Apply NFKC normalization, lowercase, strip accents, dehyphenate, and collapse whitespace."""
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"-\s*\n\s*([a-z])", r"\1", text)
    text = re.sub(r"[*_#`~|]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

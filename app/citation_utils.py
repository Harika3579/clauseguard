import re
import unicodedata

CITATION_PATTERN = re.compile(
    r"[\[\u3010]\s*([^\[\]\u3010\u3011]+?)\s*,\s*(?:p\.?|page)\s*(\d+)\s*[\]\u3011]",
    flags=re.IGNORECASE,
)

DASH_CHARS = {"\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2015", "\u2212"}


def normalize_text(text: str) -> str:
    """Normalize Unicode spaces (Zs category), dashes, brackets, and repeated spaces."""
    if not text:
        return ""

    chars: list[str] = []
    for ch in text:
        if ch in {"\u3010", "\u3011"}:
            chars.append("[" if ch == "\u3010" else "]")
        elif ch in DASH_CHARS:
            chars.append("-")
        elif unicodedata.category(ch) == "Zs":
            chars.append(" ")
        else:
            chars.append(ch)

    normalized = "".join(chars)
    normalized = re.sub(r"[ \t]+", " ", normalized)
    return normalized.strip()


def has_valid_citation_syntax(text: str) -> bool:
    """Check whether normalized text contains at least one [source, p. X] tag."""
    return bool(CITATION_PATTERN.search(normalize_text(text)))


def verify_citations(
    answer: str, retrieved_citations: list
) -> tuple[str, list[tuple[str, int]], list[tuple[str, int]]]:
    """Verify every cited (source_file, page_number) pair against retrieved_citations."""
    allowed_pairs = {
        (normalize_text(c.source_file).lower(), int(c.page_number))
        for c in retrieved_citations
    }
    verified: list[tuple[str, int]] = []
    ungrounded: list[tuple[str, int]] = []

    def _check_match(match: re.Match) -> str:
        raw_source = normalize_text(match.group(1))
        page_num = int(match.group(2))
        key = (raw_source.lower(), page_num)

        if key in allowed_pairs:
            if key not in verified:
                verified.append(key)
            return f"[{raw_source}, p. {page_num}]"

        ungrounded.append(key)
        return ""

    cleaned = CITATION_PATTERN.sub(_check_match, normalize_text(answer))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip(), verified, ungrounded
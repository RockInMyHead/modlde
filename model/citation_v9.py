"""Verify text and positions against an immutable source snapshot."""
from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import unicodedata


class CitationStatus(str, Enum):
    EXACT = "EXACT"
    EXACT_SEGMENTS = "EXACT_SEGMENTS"
    FORMATTING_ONLY = "FORMATTING_ONLY"
    CITATION_NOT_FOUND = "CITATION_NOT_FOUND"
    CITATION_PARTIAL_MATCH = "CITATION_PARTIAL_MATCH"
    CITATION_WRONG_DOCUMENT = "CITATION_WRONG_DOCUMENT"
    CITATION_INVALID_OFFSETS = "CITATION_INVALID_OFFSETS"
    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"


class RejectionCode(str, Enum):
    UNSUPPORTED_LEGAL_CLAIM = "UNSUPPORTED_LEGAL_CLAIM"
    INCOMPLETE_ANSWER = "INCOMPLETE_ANSWER"
    INVALID_RESPONSE_FORMAT = "INVALID_RESPONSE_FORMAT"
    TEMPORAL_LAW_MISMATCH = "TEMPORAL_LAW_MISMATCH"
    VERIFICATION_TIMEOUT = "VERIFICATION_TIMEOUT"
    INTERNAL_VERIFICATION_ERROR = "INTERNAL_VERIFICATION_ERROR"
    UNKNOWN_REJECTION = "UNKNOWN_REJECTION"


@dataclass(frozen=True)
class Source:
    id: str
    text: str

    @property
    def digest(self):
        return sha256(self.text.encode()).hexdigest()


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    presented: str | None = None


@dataclass(frozen=True)
class CitationCheck:
    status: CitationStatus
    source_fragments: tuple[str, ...] = ()


def normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def verify(sources, source_id, digest, spans):
    """Use Python code-point offsets and keep omitted ranges as separate fragments."""
    source = sources.get(source_id)
    if source is None:
        return CitationCheck(CitationStatus.SOURCE_NOT_FOUND)
    if source.id != source_id or source.digest != digest:
        return CitationCheck(CitationStatus.CITATION_WRONG_DOCUMENT)
    if not spans:
        return CitationCheck(CitationStatus.CITATION_INVALID_OFFSETS)
    last = 0
    exact = []
    format_only = False
    for span in spans:
        if (type(span.start) is not int or type(span.end) is not int
                or not last <= span.start < span.end <= len(source.text)):
            return CitationCheck(CitationStatus.CITATION_INVALID_OFFSETS)
        actual = source.text[span.start:span.end]
        claimed = span.presented
        if claimed is not None and claimed != actual:
            if claimed and normalized(claimed) == normalized(actual):
                format_only = True
            elif claimed and claimed in actual:
                return CitationCheck(CitationStatus.CITATION_PARTIAL_MATCH)
            elif claimed and claimed in source.text:
                return CitationCheck(CitationStatus.CITATION_INVALID_OFFSETS)
            elif claimed and any(claimed in other.text for key, other in sources.items() if key != source_id):
                return CitationCheck(CitationStatus.CITATION_WRONG_DOCUMENT)
            else:
                return CitationCheck(CitationStatus.CITATION_NOT_FOUND)
        exact.append(actual)
        last = span.end
    if format_only:
        return CitationCheck(CitationStatus.FORMATTING_ONLY, tuple(exact))
    status = CitationStatus.EXACT_SEGMENTS if len(exact) > 1 else CitationStatus.EXACT
    return CitationCheck(status, tuple(exact))

"""Resolve a model-selected, source-bound citation without rewriting its text."""
from dataclasses import dataclass

from model.citation_v9 import CitationStatus, Span, verify


@dataclass(frozen=True)
class Pointer:
    document_id: str
    document_sha256: str
    start_offset: int
    end_offset: int
    claim_id: str


def resolve_pointer(pointer, sources, claim_ids):
    if pointer.claim_id not in claim_ids:
        raise ValueError(f"Unknown claim: {pointer.claim_id}")
    checked = verify(sources, pointer.document_id, pointer.document_sha256,
                     [Span(pointer.start_offset, pointer.end_offset)])
    if checked.status is not CitationStatus.EXACT:
        raise ValueError(checked.status.value)
    return checked.source_fragments[0]

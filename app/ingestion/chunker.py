from __future__ import annotations

from dataclasses import dataclass
import re

HEADING_PATTERN = re.compile(r"(?m)^#{1,6}\s+.*$")


@dataclass(frozen=True, slots=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    start_offset: int
    end_offset: int


def _trim_span(content: str, start: int, end: int) -> tuple[int, int]:
    """Shrink [start, end) to exclude leading/trailing whitespace without altering indices."""
    while start < end and content[start].isspace():
        start += 1
    while end > start and content[end - 1].isspace():
        end -= 1
    return start, end


def _split_span(
    content: str,
    span_start: int,
    span_end: int,
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[int, int]]:
    """Split a single section span into <= max_chars windows with exact offsets."""
    span_start, span_end = _trim_span(content, span_start, span_end)
    if span_start >= span_end:
        return []
    if span_end - span_start <= max_chars:
        return [(span_start, span_end)]

    windows: list[tuple[int, int]] = []
    cursor = span_start
    while cursor < span_end:
        target_end = min(cursor + max_chars, span_end)
        if target_end < span_end:
            # Prefer paragraph, then line, then word boundary in the second half of the window.
            min_break = cursor + max(1, max_chars // 2)
            break_pos = content.rfind("\n\n", min_break, target_end)
            if break_pos == -1:
                break_pos = content.rfind("\n", min_break, target_end)
            if break_pos == -1:
                break_pos = content.rfind(" ", min_break, target_end)
            if break_pos != -1 and break_pos > cursor:
                target_end = break_pos

        trimmed_start, trimmed_end = _trim_span(content, cursor, target_end)
        if trimmed_start < trimmed_end:
            windows.append((trimmed_start, trimmed_end))

        if target_end >= span_end:
            break

        next_cursor = max(cursor + 1, target_end - overlap_chars)
        # Align next_cursor forward past leading whitespace to avoid starting mid-whitespace
        while next_cursor < span_end and content[next_cursor].isspace():
            next_cursor += 1
        if next_cursor <= cursor:
            next_cursor = target_end
        cursor = next_cursor

    return windows


def chunk_markdown(
    doc_id: str,
    content: str,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> list[Chunk]:
    """Heading-aware Markdown chunker preserving exact [start_offset:end_offset] slices.

    Invariant: For every returned chunk,
        content[chunk.start_offset:chunk.end_offset] == chunk.text
    """
    if not doc_id or not doc_id.strip():
        raise ValueError("doc_id must be a non-empty string")
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
    if not content or not content.strip():
        return []

    heading_starts = [m.start() for m in HEADING_PATTERN.finditer(content)]

    section_bounds: list[tuple[int, int]] = []
    if not heading_starts:
        section_bounds.append((0, len(content)))
    else:
        if heading_starts[0] > 0:
            section_bounds.append((0, heading_starts[0]))
        for idx, h_start in enumerate(heading_starts):
            h_end = heading_starts[idx + 1] if idx + 1 < len(heading_starts) else len(content)
            section_bounds.append((h_start, h_end))

    chunks: list[Chunk] = []
    chunk_idx = 0
    for sec_start, sec_end in section_bounds:
        for start, end in _split_span(content, sec_start, sec_end, max_chars, overlap_chars):
            text = content[start:end]
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}::chunk_{chunk_idx}",
                    text=text,
                    start_offset=start,
                    end_offset=end,
                )
            )
            chunk_idx += 1

    return chunks

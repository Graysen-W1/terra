"""Structure-aware chunking of Terra markdown notes.

Markdown gives us *free, deterministic, semantically meaningful* chunk boundaries:
ATX headers (``#`` … ``######``). We split on those headers rather than on a blind
fixed character window, which the literature shows materially lifts top-of-ranking
precision on structured/professional text (LegalBench-RAG: top-1 precision ~2.7×).

Design notes
------------
* **Atomic, header-scoped chunks.** Each chunk is the body *directly under* one
  header (not its descendants — those become their own chunks). This keeps chunks
  small and precise while every chunk still carries its full heading breadcrumb.
* **Small-to-big.** Each chunk records ``parent_id`` (the owning note) and its
  ``heading_path`` so the retriever can expand a precise child hit back to its
  section/note for the model to read. The win from structure-aware chunking is
  concentrated at the *top* of the ranking and can invert at large K, so callers
  should retrieve a MODEST number of children and expand, rather than flooding the
  model with many chunks.
* **Code-fence safe.** ``#`` inside a fenced code block (``` ``` ``` / ``~~~``) is
  never treated as a header, and we never split inside a fenced block.
* **No source of truth here.** The chunker is a pure function of the markdown body;
  it owns nothing and mutates nothing. Chunks are a derived, rebuildable artifact.

This module deliberately has **no third-party dependencies** beyond pydantic (a core
Terra dependency) so it runs identically in the embedded desktop build and the
server build.
"""

from __future__ import annotations

import hashlib
import re

from pydantic import BaseModel, Field

# ATX header: 1–6 leading '#', at least one space, then the title. A trailing run
# of '#' (closed ATX headers, e.g. ``## Title ##``) is stripped. Up to three leading
# spaces are allowed by CommonMark; four or more makes it an indented code block.
_ATX_HEADER = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$")

# Opening/closing fence for a fenced code block: ``` or ~~~ (>= 3), up to 3 spaces
# of indent. We only match the fence *character* run; info strings are ignored.
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")

# Default chunk budget in characters. bge-small-en-v1.5 accepts 512 tokens; at the
# common ~4 chars/token heuristic that is ~2000 chars, so 1200 leaves head-room and
# keeps children small and precise. Kept conservative on purpose (see "small-to-big").
DEFAULT_MAX_CHARS = 1200
DEFAULT_OVERLAP_CHARS = 100


class Chunk(BaseModel):
    """A single derived chunk of a note, ready to embed and index.

    Carries everything needed to (a) embed and index the text and (b) reconstruct
    full provenance for any retrieval that surfaces it. ``heading_path`` is the
    breadcrumb of ancestor headings (outermost first); combined with the note's path
    and git revision (added downstream by the retriever), it lets every result point
    back to an exact file + revision + heading.
    """

    model_config = {"frozen": True}

    chunk_id: str = Field(description="Stable id: sha1 of note_id + heading_path + ordinal.")
    note_id: str = Field(description="Id of the source note this chunk derives from.")
    parent_id: str = Field(description="Owning note id, for small-to-big expansion.")
    ordinal: int = Field(ge=0, description="0-based position of the chunk within the note.")
    text: str = Field(description="The chunk body (header line excluded).")
    heading_path: tuple[str, ...] = Field(
        default=(), description="Ancestor heading breadcrumb, outermost first."
    )
    heading_anchor: str | None = Field(
        default=None, description="Immediate heading this chunk sits under (None for preamble)."
    )
    level: int = Field(ge=0, description="Header depth (1–6); 0 for pre-header preamble.")
    char_start: int = Field(ge=0, description="Start offset of the chunk body in the note text.")
    char_end: int = Field(ge=0, description="End offset (exclusive) of the chunk body.")

    @property
    def breadcrumb(self) -> str:
        """Human-readable breadcrumb, e.g. ``"Background > Findings"``."""
        return " > ".join(self.heading_path)


class _Section(BaseModel):
    """Internal: a header and the span of body text directly beneath it."""

    model_config = {"frozen": True}

    level: int
    heading_path: tuple[str, ...]
    heading_anchor: str | None
    body_start: int
    body_end: int


def _iter_lines_with_offsets(text: str) -> list[tuple[int, str]]:
    """Return ``(start_offset, line_without_newline)`` for each line, preserving offsets."""
    out: list[tuple[int, str]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\n").rstrip("\r")
        out.append((offset, stripped))
        offset += len(line)
    return out


def _parse_sections(text: str) -> list[_Section]:
    """Split ``text`` into header-scoped sections, honouring fenced code blocks.

    Each section spans from immediately after one header line up to (but not
    including) the next header line of any level — i.e. a header's *own* body, with
    descendants excluded (they form their own sections). A leading preamble before
    the first header becomes a level-0 section with an empty breadcrumb.
    """
    lines = _iter_lines_with_offsets(text)
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []  # (level, title) of open ancestors
    in_fence = False
    fence_marker = ""

    # Preamble: body from 0 until the first header (closed below when we hit one).
    preamble_start = 0
    preamble_open = True

    def close_span(end: int) -> None:
        if sections:
            last = sections[-1]
            sections[-1] = last.model_copy(update={"body_end": end})

    for start, line in lines:
        # Track fenced code blocks so '#' inside code is never a header.
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)[0]  # '`' or '~'
            if not in_fence:
                in_fence, fence_marker = True, marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue

        header = _ATX_HEADER.match(line)
        if not header:
            continue

        level = len(header.group(1))
        title = header.group(2).strip()
        header_end = start + len(line)

        if preamble_open:
            # The preamble runs up to this first header line.
            if start > preamble_start and text[preamble_start:start].strip():
                sections.append(
                    _Section(
                        level=0,
                        heading_path=(),
                        heading_anchor=None,
                        body_start=preamble_start,
                        body_end=start,
                    )
                )
            preamble_open = False
        else:
            close_span(start)

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        sections.append(
            _Section(
                level=level,
                heading_path=tuple(t for _, t in stack),
                heading_anchor=title,
                body_start=header_end,
                body_end=len(text),
            )
        )

    if preamble_open and text[preamble_start:].strip():
        # No headers at all: the whole note is one preamble section.
        sections.append(
            _Section(
                level=0,
                heading_path=(),
                heading_anchor=None,
                body_start=preamble_start,
                body_end=len(text),
            )
        )
    return sections


def _split_oversized(body: str, max_chars: int, overlap: int) -> list[tuple[int, str]]:
    """Split an over-long section body into ``(local_offset, text)`` parts.

    Prefers paragraph (blank-line) boundaries, then falls back to a hard character
    window with overlap. Never used unless a single header's body exceeds the budget.
    """
    if len(body) <= max_chars:
        return [(0, body)]

    parts: list[tuple[int, str]] = []
    paragraphs = re.split(r"(\n\s*\n)", body)  # keep separators to preserve offsets
    cursor = 0
    buf_start = 0
    buf = ""
    for piece in paragraphs:
        if buf and len(buf) + len(piece) > max_chars:
            parts.append((buf_start, buf))
            # Restart the buffer with a small overlap tail for context continuity.
            tail = buf[-overlap:] if overlap else ""
            buf = tail + piece
            buf_start = cursor - len(tail)
        else:
            if not buf:
                buf_start = cursor
            buf += piece
        cursor += len(piece)
    if buf.strip():
        parts.append((buf_start, buf))

    # Any single paragraph still over budget gets a hard windowed split.
    windowed: list[tuple[int, str]] = []
    step = max(1, max_chars - overlap)
    for local, part in parts:
        if len(part) <= max_chars:
            windowed.append((local, part))
            continue
        pos = 0
        while pos < len(part):
            windowed.append((local + pos, part[pos : pos + max_chars]))
            pos += step
    return windowed


def _chunk_id(note_id: str, heading_path: tuple[str, ...], ordinal: int) -> str:
    raw = f"{note_id}\x00{'\x1f'.join(heading_path)}\x00{ordinal}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]  # noqa: S324  (id, not security)


def chunk_markdown(
    text: str,
    *,
    note_id: str,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP_CHARS,
) -> list[Chunk]:
    """Chunk a markdown note **body** into atomic, breadcrumb-tagged chunks.

    Args:
        text: The markdown body (frontmatter already stripped by the caller).
        note_id: Stable id of the source note; flows into every chunk's provenance.
        max_chars: Soft budget per chunk; over-long header bodies are split on
            paragraph boundaries (then hard-windowed) without crossing headers.
        overlap: Character overlap between split parts of an over-long body.

    Returns:
        Chunks in document order. Sections whose body is whitespace-only are skipped
        (their heading still appears in descendants' breadcrumbs). Returns an empty
        list for empty/whitespace-only input.

    Raises:
        ValueError: if ``max_chars`` < 1 or ``overlap`` is negative or >= ``max_chars``.
    """
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap must be in [0, max_chars)")

    chunks: list[Chunk] = []
    ordinal = 0
    for section in _parse_sections(text):
        body = text[section.body_start : section.body_end]
        if not body.strip():
            continue
        for local_offset, part in _split_oversized(body, max_chars, overlap):
            if not part.strip():
                continue
            abs_start = section.body_start + local_offset
            chunks.append(
                Chunk(
                    chunk_id=_chunk_id(note_id, section.heading_path, ordinal),
                    note_id=note_id,
                    parent_id=note_id,
                    ordinal=ordinal,
                    text=part.strip(),
                    heading_path=section.heading_path,
                    heading_anchor=section.heading_anchor,
                    level=section.level,
                    char_start=abs_start,
                    char_end=abs_start + len(part),
                )
            )
            ordinal += 1
    return chunks

"""Terra core data model — the shared, typed contract for the whole system.

Everything an agent "remembers" is an atomic markdown note: YAML frontmatter plus a
markdown body. This module defines that note, the provenance/retrieval types that carry
auditability through the RAG path, and the consistency-ledger types that keep the three
tiers (markdown ↔ relational ↔ vector) from drifting.

Design rules (see ``docs/conventions.md`` and ``docs/note-schema.md``):

* **Markdown is the source of truth.** Every field here either lives in the note's
  frontmatter on disk or is *derived* from the markdown (provenance, chunks, ledger).
* ``content_hash`` is ``sha256`` of the **body only** and is the key the consistency
  ledger uses to decide whether the vector index is up to date.
* ``id`` is a UUIDv7 — time-orderable, so notes sort by creation without a separate field.
* Models are strict (``extra="forbid"``) so a typo in frontmatter fails loudly rather
  than silently dropping data.
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Identifiers, hashing, time
# ---------------------------------------------------------------------------

CONTENT_HASH_PREFIX = "sha256:"


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp.

    Centralized so every ``created``/``updated`` value is consistent and tz-aware;
    naive datetimes are a frequent source of drift between stores.
    """
    return datetime.now(UTC)


def new_note_id() -> str:
    """Generate a UUIDv7 (RFC 9562): 48-bit millisecond timestamp + random bits.

    UUIDv7 is time-orderable, so note ids sort chronologically — useful for stable
    traversal and for human-auditable, monotonic filenames. Implemented inline because
    ``uuid.uuid7`` is not available on the Python 3.12 baseline.
    """
    unix_ms = int(time.time() * 1000) & 0xFFFFFFFFFFFF  # low 48 bits
    rand_a = int.from_bytes(os.urandom(2), "big") & 0x0FFF  # 12 bits
    rand_b = int.from_bytes(os.urandom(8), "big") & 0x3FFFFFFFFFFFFFFF  # 62 bits
    value = unix_ms << 80
    value |= 0x7 << 76  # version 7
    value |= rand_a << 64
    value |= 0b10 << 62  # RFC 4122 variant
    value |= rand_b
    return str(uuid.UUID(int=value))


def canonicalize_body(body: str) -> str:
    """Return the canonical form of a note body: LF line endings, exactly one trailing newline.

    Canonicalization is what makes the content hash *stable across writers and round-trips*.
    Without it, write-time hashing of a raw body and reconcile-time hashing of the on-disk
    bytes (which the serializer terminates with a newline) would disagree, flagging every note
    ``STALE`` on first reconcile — false drift that would break the bounded-drift guarantee.

    Rules: normalize CRLF/CR to ``\\n``; strip trailing newlines; append exactly one ``\\n``
    (an empty body stays empty).
    """
    normalized = body.replace("\r\n", "\n").replace("\r", "\n")
    stripped = normalized.rstrip("\n")
    return f"{stripped}\n" if stripped else ""


def compute_content_hash(body: str) -> str:
    """Return the content hash of a note body (``sha256:<hex>`` of the **canonical** body).

    The body is canonicalized (see :func:`canonicalize_body`) before hashing, so the same
    logical content always yields the same hash regardless of line endings or trailing
    whitespace. The algorithm is prefixed so the ledger stays self-describing and a future
    hash upgrade is unambiguous. Hashing is over the body only — never the frontmatter —
    because frontmatter carries derived fields (``updated``, ``content_hash`` itself) that
    would make the hash self-referential.
    """
    digest = hashlib.sha256(canonicalize_body(body).encode("utf-8")).hexdigest()
    return f"{CONTENT_HASH_PREFIX}{digest}"


# ---------------------------------------------------------------------------
# Note type taxonomy
# ---------------------------------------------------------------------------


class NoteType(StrEnum):
    """The kind of memory a note holds. Drives default rendering and retrieval weighting.

    Kept deliberately small and legible; extend via the spec, not ad hoc.
    """

    note = "note"  # generic atomic note
    memory = "memory"  # distilled saved memory for a conversation
    fact = "fact"  # a single asserted fact
    entity = "entity"  # a person/org/thing profile
    decision = "decision"  # a recorded decision + rationale
    summary = "summary"  # a summary of other notes / a transcript
    document = "document"  # text extracted from an ingested binary (PDF/image)
    reference = "reference"  # pointer to an external resource


class SourceKind(StrEnum):
    """What a :class:`SourceRef` points at."""

    file = "file"  # a file on disk (often an ingested binary in ``assets/``)
    url = "url"
    note = "note"  # another Terra note (by id)
    chat = "chat"  # a raw conversation/transcript this note was distilled from


# ---------------------------------------------------------------------------
# Note and frontmatter
# ---------------------------------------------------------------------------


class SourceRef(BaseModel):
    """A provenance pointer recorded in a note's frontmatter.

    For ingested binaries, ``path`` points at the preserved original (e.g.
    ``assets/contract.pdf``) and ``content_hash`` pins the exact bytes that were parsed,
    so the extracted markdown is always traceable back to the source it came from.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(description="Relative path, URL, or note-id of the source.")
    kind: SourceKind = SourceKind.file
    content_hash: str | None = Field(
        default=None, description="Hash of the referenced source bytes, if hashable."
    )
    locator: str | None = Field(
        default=None, description="Sub-location within the source: page range, heading, line span."
    )


class Note(BaseModel):
    """An atomic, cross-linked markdown note — the unit of memory in Terra.

    On disk this serializes to a single ``<id>.md`` file: YAML frontmatter (every field
    below except ``body``) followed by the markdown ``body``. Use :meth:`frontmatter` to
    get the YAML-bound mapping and :meth:`create` / :meth:`with_body` to construct notes
    with a correctly computed ``content_hash`` and timestamps.
    """

    model_config = ConfigDict(extra="forbid", use_enum_values=False)

    id: str = Field(description="UUIDv7, time-orderable. Stable for the life of the note.")
    type: NoteType = NoteType.note
    created: datetime = Field(description="ISO-8601, UTC. Set once at creation.")
    updated: datetime = Field(description="ISO-8601, UTC. Bumped on every body change.")
    tags: list[str] = Field(default_factory=list)
    links: list[str] = Field(
        default_factory=list,
        description="Outbound links to other note ids (rendered as [[note-id]] in the body).",
    )
    source_refs: list[SourceRef] = Field(default_factory=list)
    content_hash: str = Field(description="sha256 of the body — the consistency-ledger key.")
    title: str | None = Field(default=None, description="Optional human-facing title.")
    body: str = Field(description="Markdown body. NOT part of the frontmatter.")

    @field_validator("created", "updated")
    @classmethod
    def _require_tz_aware(cls, v: datetime) -> datetime:
        # Naive datetimes silently misorder across timezones and corrupt the ledger's
        # notion of "newest"; reject them at the boundary.
        if v.tzinfo is None:
            raise ValueError("created/updated must be timezone-aware (UTC)")
        return v.astimezone(UTC)

    @classmethod
    def create(
        cls,
        *,
        body: str,
        type: NoteType = NoteType.note,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        source_refs: list[SourceRef] | None = None,
        title: str | None = None,
        id: str | None = None,
        now: datetime | None = None,
    ) -> Note:
        """Build a new note with a canonical body, a matching ``content_hash``, and timestamps.

        The body is canonicalized so that what is hashed, what is stored in memory, and what
        the serializer writes to disk are byte-identical — the precondition for stable,
        drift-free hashing.
        """
        ts = now or utcnow()
        canonical = canonicalize_body(body)
        return cls(
            id=id or new_note_id(),
            type=type,
            created=ts,
            updated=ts,
            tags=tags or [],
            links=links or [],
            source_refs=source_refs or [],
            content_hash=compute_content_hash(canonical),
            title=title,
            body=canonical,
        )

    def with_body(self, body: str, *, now: datetime | None = None) -> Note:
        """Return a copy with a new body, recomputed ``content_hash``, and bumped ``updated``.

        The write path uses this so the in-memory note and its hash never disagree. The body
        is canonicalized for the same byte-identity reason as :meth:`create`.
        """
        canonical = canonicalize_body(body)
        return self.model_copy(
            update={
                "body": canonical,
                "content_hash": compute_content_hash(canonical),
                "updated": now or utcnow(),
            }
        )

    def frontmatter(self) -> dict[str, object]:
        """Return the frontmatter mapping (everything except ``body``), JSON-serialized.

        ``mode="json"`` renders datetimes as ISO-8601 strings and enums as their values —
        exactly what gets written into the YAML block on disk.
        """
        return self.model_dump(mode="json", exclude={"body"})

    def hash_matches(self) -> bool:
        """True if ``content_hash`` actually matches the current body (integrity check)."""
        return self.content_hash == compute_content_hash(self.body)


# ---------------------------------------------------------------------------
# Location within the cases → projects → chats hierarchy
# ---------------------------------------------------------------------------


class NoteLocation(BaseModel):
    """Where a note lives in the folder tree ``cases/<case>/projects/<project>/chats/<chat>``.

    The triple ``(case, project, chat)`` is also the metadata pre-filter scope for
    retrieval and the tenancy boundary the relational store enforces. ``filename`` is the
    on-disk basename (defaults to ``<note-id>.md``); slug validation of the path segments
    is owned by the layout module (WS2), not by this model.
    """

    model_config = ConfigDict(extra="forbid")

    case: str
    project: str
    chat: str
    note_id: str
    filename: str | None = None
    is_memory: bool = Field(
        default=False,
        description="True for a distilled memory note under the chat's `memory/` subfolder.",
    )

    @property
    def relpath(self) -> str:
        """Repo/data-root-relative path to the markdown file.

        A memory note lives under the chat's ``memory/`` subfolder; an ordinary note sits
        directly in the chat directory.
        """
        name = self.filename or f"{self.note_id}.md"
        base = f"cases/{self.case}/projects/{self.project}/chats/{self.chat}"
        return f"{base}/memory/{name}" if self.is_memory else f"{base}/{name}"


# ---------------------------------------------------------------------------
# Chunking, provenance, and retrieval
# ---------------------------------------------------------------------------


class Chunk(BaseModel):
    """A structure-aware slice of a note's body, the unit the vector index embeds.

    Boundaries follow markdown structure (headers/sections), so ``heading_breadcrumb``
    is always recoverable and travels into provenance for explainable retrieval.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    note_id: str
    ordinal: int = Field(description="0-based position of this chunk within the note.")
    text: str
    heading_breadcrumb: list[str] = Field(
        default_factory=list,
        description="Header trail, outermost first, e.g. ['# Case', '## Hearing'].",
    )
    char_start: int | None = None
    char_end: int | None = None


class EmbeddedChunk(BaseModel):
    """A chunk paired with its dense embedding, as handed to the :class:`VectorIndex`."""

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    vector: list[float]


class Provenance(BaseModel):
    """The audit trail attached to every retrieval result.

    Auditability is the moat: a result is only trustworthy if you can point at the exact
    file, git revision, note, and heading it came from.
    """

    model_config = ConfigDict(extra="forbid")

    note_id: str
    file_path: str = Field(description="Repo/data-root-relative path to the source markdown file.")
    git_rev: str | None = Field(default=None, description="Git commit the chunk was indexed from.")
    heading_breadcrumb: list[str] = Field(default_factory=list)
    chunk_id: str | None = None


class RetrievalChannel(StrEnum):
    """Which retrieval leg produced a hit — recorded for explainability."""

    dense = "dense"  # vector similarity (the index tier)
    keyword = "keyword"  # BM25/FTS (the relational tier)


class RetrievalFilter(BaseModel):
    """Metadata pre-filter applied before fusion (case/project/chat/tags/type/date).

    Filtering is done in the relational tier, never by the vector index alone — hard
    filters collapse pure-ANN recall, so Postgres/SQLite owns the exact filter and the
    vector index sees only the surviving candidate scope.
    """

    model_config = ConfigDict(extra="forbid")

    case: str | None = None
    project: str | None = None
    chat: str | None = None
    tags: list[str] = Field(
        default_factory=list, description="All listed tags must be present (AND)."
    )
    note_types: list[NoteType] = Field(default_factory=list)
    created_after: datetime | None = None
    created_before: datetime | None = None


class ScoredChunk(BaseModel):
    """A single channel's hit on a chunk, before cross-channel fusion."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    note_id: str
    score: float
    channel: RetrievalChannel
    text: str
    provenance: Provenance


class SearchResult(BaseModel):
    """A fused, note-level retrieval result with full provenance.

    ``score`` is the post-fusion (Reciprocal Rank Fusion) score; ``matched_channels``
    records which legs contributed, so a user can see *why* a note surfaced.
    """

    model_config = ConfigDict(extra="forbid")

    note_id: str
    score: float
    provenance: Provenance
    snippet: str
    matched_channels: list[RetrievalChannel] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Consistency ledger and locking (the operational/relational tier)
# ---------------------------------------------------------------------------


class IndexStatus(StrEnum):
    """Per-note state of the derived vector index relative to the markdown truth.

    Lifecycle: ``pending`` (md+ledger committed, not yet indexed) → ``indexing`` (re-index
    in flight) → ``indexed`` (vectors match ``content_hash``). A subsequent body change
    moves an ``indexed`` row to ``stale``; a re-index failure to ``failed``; deletion to
    ``tombstone`` (vectors purged, ledger row retained for audit until reconciled).

    A row is truly current **iff** ``index_status == indexed and indexed_hash == content_hash``.
    """

    pending = "pending"  # written to markdown + ledger; not yet indexed
    indexing = "indexing"  # re-index in flight (embed/chunk/upsert running)
    indexed = "indexed"  # vector index matches this content_hash + embedder
    stale = "stale"  # body changed (hash mismatch); re-index required
    failed = "failed"  # last index attempt raised; needs retry/inspection
    tombstone = "tombstone"  # note deleted; vectors purged, row kept for audit


class LedgerEntry(BaseModel):
    """One row of the consistency ledger (one per note) — the single source of *operational*
    truth about whether each note's derived index is current.

    Reconciliation compares ``content_hash`` (the hash last committed to markdown) against
    the hash of the note re-read from disk to detect drift; markdown always wins. The index
    is current only when ``index_status == indexed`` **and** ``indexed_hash == content_hash``.
    Recording ``embedder_model``/``embedder_dim`` means a change of embedder forces re-index.
    ``version`` is a monotonic counter for optimistic concurrency — lost updates are
    prevented by the lock + ``version`` check, never by a git merge.
    """

    model_config = ConfigDict(extra="forbid")

    note_id: str
    location: NoteLocation
    content_hash: str = Field(description="Hash of the body as last committed to markdown.")
    index_status: IndexStatus = IndexStatus.pending
    indexed_hash: str | None = Field(
        default=None,
        description="Hash the index was last built for; == content_hash iff current.",
    )
    version: int = Field(
        default=1, description="Monotonic optimistic-concurrency counter; bumped per write."
    )
    embedder_model: str | None = Field(
        default=None, description="Embedder id used to build the current index for this note."
    )
    embedder_dim: int | None = Field(
        default=None, description="Embedding dimensionality; a change forces re-index."
    )
    git_rev: str | None = Field(default=None, description="Git commit of the last committed write.")
    # Advisory single-writer lease, held in this same relational tier (never via git).
    lock_owner: str | None = None
    lock_acquired_at: datetime | None = None
    lock_expires_at: datetime | None = Field(
        default=None,
        description="Lease TTL; an expired lease means a crashed writer and is reclaimable.",
    )
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)
    indexed_at: datetime | None = None
    deleted_at: datetime | None = Field(
        default=None, description="Set when tombstoned; null otherwise."
    )
    error: str | None = Field(
        default=None, description="Last index error, if index_status == failed."
    )


class NoteLock(BaseModel):
    """An advisory single-writer-per-note lock held in the relational tier.

    Concurrency is resolved here — never via git merge. The ``token`` must be presented to
    release the lock, preventing one writer from releasing another's lock; ``expires_at``
    bounds the blast radius of a crashed holder.
    """

    model_config = ConfigDict(extra="forbid")

    note_id: str
    owner: str = Field(
        description="Stable id of the writer holding the lock (e.g. agent/session id)."
    )
    token: str = Field(description="Opaque token required to release/refresh this lock.")
    acquired_at: datetime
    expires_at: datetime


class ReindexJob(BaseModel):
    """A unit of work on the re-index queue: bring this note's index up to ``content_hash``."""

    model_config = ConfigDict(extra="forbid")

    note_id: str
    content_hash: str
    enqueued_at: datetime = Field(default_factory=utcnow)
    attempts: int = 0


__all__ = [
    "CONTENT_HASH_PREFIX",
    "Chunk",
    "EmbeddedChunk",
    "IndexStatus",
    "LedgerEntry",
    "Note",
    "NoteLocation",
    "NoteLock",
    "NoteType",
    "Provenance",
    "ReindexJob",
    "RetrievalChannel",
    "RetrievalFilter",
    "ScoredChunk",
    "SearchResult",
    "SourceKind",
    "SourceRef",
    "canonicalize_body",
    "compute_content_hash",
    "new_note_id",
    "utcnow",
]

"""Binary-asset handling and the ingest write adapter (WS9).

Ingestion (WS4, :mod:`terra.ingest.pipeline`) extracts text from a document or
image and then asks an ``IngestWriter`` to do two things:

1. **Preserve the original bytes verbatim** under the chat's ``assets/`` folder,
   pinned by a sha256 hash, so the extracted-text note is always traceable back
   to the exact source it came from.
2. **Write the extracted-text note** atomically through the consistency-tracked
   write path.

This module implements that ``IngestWriter`` on top of WS1's *async*
:class:`terra.core.write_path.WritePath`. Because the ingest pipeline is
synchronous, the note write bridges sync→async via anyio's thread portal — so a
``BinaryAssetWriter`` method MUST be invoked from within a worker thread started
by ``anyio.to_thread.run_sync`` (see :meth:`terra.core.service.TerraServiceImpl.ingest`).
"""

from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path

import anyio.from_thread

from terra.core import layout
from terra.core.models import Note, NoteLocation
from terra.core.write_path import WritePath
from terra.ingest.pipeline import (
    BinaryRef,
    NoteDraft,
    binary_content_hash,
    safe_filename,
)

__all__ = ["BinaryAssetWriter", "ASSETS_DIRNAME", "sanitize_asset_filename"]

# Originals are preserved alongside the markdown, under each chat's assets/ dir.
ASSETS_DIRNAME = "assets"


def sanitize_asset_filename(filename: str) -> str:
    """Reduce a caller-supplied filename to a single safe path segment.

    Defence-in-depth against path traversal: strips directory components, then
    rejects anything that is still empty, ``.``/``..``, absolute, or contains a
    path separator. The engine NEVER trusts an upload's filename as a path.

    Raises:
        ValueError: if the filename cannot be reduced to a safe segment.
    """

    safe = safe_filename(filename)
    if (
        not safe
        or safe in {".", ".."}
        or "/" in safe
        or "\\" in safe
        or os.path.isabs(safe)
    ):
        raise ValueError(f"Unsafe upload filename: {filename!r}")
    return safe


class BinaryAssetWriter:
    """``IngestWriter`` implementation: preserve binaries + write notes via WritePath.

    The methods are synchronous because the ``IngestWriter`` protocol (and the
    ingest pipeline that calls it) is synchronous. :meth:`write_note` bridges to
    the async :class:`WritePath` using ``anyio.from_thread`` and therefore must
    run inside an ``anyio.to_thread.run_sync`` worker thread.

    Args:
        write_path: WS1 async write path (atomic md write + ledger + re-index).
        data_root: Repo/data-root the markdown tree and ``assets/`` live under.
        owner: Writer id used for the single-writer advisory lock.
    """

    def __init__(
        self, write_path: WritePath, *, data_root: Path | str, owner: str
    ) -> None:
        self._write_path = write_path
        self._data_root = Path(data_root)
        self._owner = owner

    def store_binary(
        self,
        *,
        case: str,
        project: str,
        chat: str,
        filename: str,
        data: bytes,
        content_type: str,
    ) -> BinaryRef:
        """Persist ``data`` verbatim under the chat's ``assets/`` dir, race-free.

        The stored name is **content-addressed** (``<stem>-<sha12><ext>``): bytes,
        not just the filename, decide the path. This makes the write safe under
        concurrent ingests (the server form) — two uploads with the same filename
        but *different* bytes resolve to *different* files, so neither can clobber
        the other and a note's ``source_ref`` sha always matches the bytes on
        disk. Identical bytes resolve to the same file (idempotent dedup). The
        write goes through a unique ``mkstemp`` temp file + atomic ``os.replace``
        (no shared, guessable ``.tmp`` name and no exists()-check window).
        """

        safe = sanitize_asset_filename(filename)
        chat_loc = layout.ChatLocation(case=case, project=project, chat=chat).validate()
        assets_dir = (
            layout.chat_dir(self._data_root, chat_loc.case, chat_loc.project, chat_loc.chat)
            / ASSETS_DIRNAME
        )
        assets_dir.mkdir(parents=True, exist_ok=True)

        sha = binary_content_hash(data)
        stem, ext = os.path.splitext(safe)
        target = assets_dir / f"{stem}-{sha.split(':', 1)[1][:12]}{ext}"

        if not target.exists():  # fast path; the write below is still safe if raced
            # mkstemp creates a unique file with O_EXCL semantics — no two writers
            # ever share a temp path. os.replace is atomic; if two writers race to
            # publish the same content-addressed target, the bytes are identical.
            fd, tmp_name = tempfile.mkstemp(dir=assets_dir, prefix=f".{stem}-", suffix=ext)
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(tmp_name, target)
            except BaseException:
                # Never leave a temp behind on failure.
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise

        return BinaryRef(
            path=target.relative_to(self._data_root).as_posix(),
            link=f"{ASSETS_DIRNAME}/{target.name}",
            sha256=sha,
            size_bytes=len(data),
            content_type=content_type,
        )

    def write_note(
        self, *, case: str, project: str, chat: str, draft: NoteDraft
    ) -> Note:
        """Write the extracted-text note through the async WritePath (sync→async).

        Builds a :class:`Note` from the draft (correct hash + timestamps) and runs
        the async write path on the host event loop via ``anyio.from_thread``.
        """

        note = Note.create(
            body=draft.body,
            type=draft.note_type,
            title=draft.title,
            tags=list(draft.tags),
            links=list(draft.links),
            source_refs=list(draft.source_refs),
        )
        location = NoteLocation(
            case=case, project=project, chat=chat, note_id=note.id
        )
        anyio.from_thread.run(
            functools.partial(
                self._write_path.write_note, note, location, owner=self._owner
            )
        )
        return note

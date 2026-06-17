"""GitCommitter — records each markdown write in git so every memory has an audit trail.

Auditability is Terra's moat (principle 3): every retrieval must be traceable to a *file + git
revision*. The write path already threads a :class:`~terra.core.write_path.Committer` through to
the ledger's ``git_rev``, and WS3 retrieval surfaces it in :class:`~terra.core.models.Provenance`
— this class is the concrete commiter that makes ``git_rev`` real in the live engine.

Design rules:

* Git is the **audit trail, never the durability or concurrency primitive** (consistency-spec).
  The markdown file and the ledger are already durable by the time we commit, so a git failure
  must **never** break a write — on any error (git not installed, index contention, anything)
  we log and return ``None``; ``git_rev`` is simply null for that write and a later write or
  reconciliation can re-establish history.
* It ``git init``s the repo at ``data_root`` on first use and sets a local identity, so it works
  out of the box on a fresh machine and in CI with no global git config.
* Commits are serialized through an async lock so concurrent writes to *different* notes don't
  collide on git's ``index.lock``.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import anyio

logger = logging.getLogger("terra.git")

DEFAULT_AUTHOR_NAME = "Terra"
DEFAULT_AUTHOR_EMAIL = "terra@localhost"


class GitCommitter:
    """A :class:`~terra.core.write_path.Committer` backed by a real git repository at ``data_root``.

    Satisfies the structural ``Committer`` protocol: ``async commit(rel_path, message) -> str | None``
    returning the new commit SHA (or ``None`` if git is unavailable / the commit could not be made).
    """

    def __init__(
        self,
        data_root: Path | str,
        *,
        author_name: str = DEFAULT_AUTHOR_NAME,
        author_email: str = DEFAULT_AUTHOR_EMAIL,
    ) -> None:
        self._root = Path(data_root)
        self._author_name = author_name
        self._author_email = author_email
        self._lock = anyio.Lock()
        self._initialized = False
        # None = not yet probed; True/False = git binary present or not (probed once).
        self._git_available: bool | None = None

    async def commit(self, rel_path: str, message: str) -> str | None:
        """Commit ``rel_path`` (relative to the data root) and return the new commit SHA.

        Returns ``None`` — never raises — if git is absent or the commit fails; the underlying
        write is already durable, so a missing audit commit degrades gracefully.
        """
        async with self._lock:  # serialize git ops; avoid index.lock contention
            return await anyio.to_thread.run_sync(self._commit_sync, rel_path, message)

    # -- synchronous git plumbing (run off the event loop) ------------------

    def _commit_sync(self, rel_path: str, message: str) -> str | None:
        if self._git_available is False:
            return None
        try:
            self._ensure_repo()
            self._run(["add", "--", rel_path])
            result = self._run(["commit", "-m", message, "--", rel_path])
            if result.returncode != 0:
                blob = f"{result.stdout}\n{result.stderr}".lower()
                if "nothing to commit" not in blob and "no changes added" not in blob:
                    logger.warning("git commit failed (audit only): %s", result.stderr.strip())
            head = self._run(["rev-parse", "HEAD"])
            return head.stdout.strip() if head.returncode == 0 and head.stdout.strip() else None
        except FileNotFoundError:
            # git binary not installed — probe result cached so we stop trying.
            if self._git_available is None:
                logger.warning("git not found; Provenance.git_rev will be null for writes")
            self._git_available = False
            return None
        except Exception as exc:  # never let an audit step break a durable write
            logger.warning("git commit error (audit only, write is durable): %r", exc)
            return None

    def _ensure_repo(self) -> None:
        if self._initialized:
            return
        self._root.mkdir(parents=True, exist_ok=True)
        if not (self._root / ".git").exists():
            self._run(["init", "-q"])
        # Local identity so commits succeed without any global git config (fresh box / CI).
        self._run(["config", "user.name", self._author_name])
        self._run(["config", "user.email", self._author_email])
        self._git_available = True
        self._initialized = True

    def _run(self, args: list[str]) -> subprocess.CompletedProcess[str]:
        # check=False everywhere: we inspect returncode and degrade gracefully rather than
        # raising, because git is the audit trail — it must never break a durable write.
        return subprocess.run(
            ["git", *args],
            cwd=self._root,
            capture_output=True,
            text=True,
            check=False,
        )


__all__ = ["GitCommitter"]

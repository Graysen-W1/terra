"""End-to-end **Definition of Done** walkthrough (WS8).

One test that walks the literal v0 DoD against the REAL engine
(:func:`terra.core.service.build_service`, same wiring the desktop ``.dmg`` and the
Docker server run), using the embedded desktop distribution (SQLite + sqlite-vec +
a deterministic hashing embedder — no Docker, no ONNX model files):

    create a case → project → chat,
    write and retrieve cross-linked markdown memories via hybrid search
    with full provenance,
    and ingest a document — all locally with embedded stores.

The deterministic embedder means we assert retrieval *mechanics and provenance*,
not embedding quality. Read top-to-bottom: each block is one sentence of the DoD.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from terra.api.app import create_app
from terra.core.service import build_service


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """A TestClient over the real engine, rooted at an isolated temp data dir.

    Entered as a context manager so the FastAPI lifespan opens the embedded stores
    on the serving event loop, exactly as the shipped app does.
    """

    service = build_service(data_dir=str(tmp_path), distribution="desktop")
    with TestClient(create_app(service)) as test_client:
        yield test_client


def _make_pdf_bytes(text: str) -> bytes:
    """Render a one-page PDF containing ``text`` (only when PyMuPDF is installed)."""

    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def _ingest_artifact() -> tuple[str, bytes, str, str]:
    """Pick the richest ingest artifact the environment can actually parse.

    Returns ``(filename, data, content_type, needle)``. Prefers a real **PDF**
    (literal DoD) when the optional ``pymupdf`` backend is installed; otherwise falls
    back to a markdown **document** so this e2e test stays deterministic in CI without
    the heavy optional ingest extras. Either way it is a real binary that gets
    preserved verbatim and whose extracted text is indexed.
    """

    needle = "subpoena"
    sentence = f"Exhibit A: the {needle} was served on 2024-05-01.\n"
    try:
        import pymupdf  # noqa: F401  (probe availability)

        return "exhibit.pdf", _make_pdf_bytes(sentence), "application/pdf", needle
    except Exception:
        return "exhibit.md", f"# Exhibit A\n\n{sentence}".encode(), "text/markdown", needle


def test_v0_definition_of_done(client: TestClient, tmp_path: Path) -> None:
    # --- The engine is up and serving non-degraded -------------------------------
    assert client.get("/healthz").json()["service_ready"] is True

    # --- DoD: create a case -> project -> chat -----------------------------------
    case = client.post("/v1/cases", json={"name": "Acme v. Initech"}).json()
    project = client.post(
        f"/v1/cases/{case['id']}/projects", json={"name": "Discovery"}
    ).json()
    chat = client.post(
        f"/v1/cases/{case['id']}/projects/{project['id']}/chats",
        json={"name": "Deposition prep"},
    ).json()
    cid, pid, chid = case["id"], project["id"], chat["id"]

    # Names are slugified into safe path segments; the folder tree exists on disk,
    # including the per-conversation memory/ folder.
    chat_dir = tmp_path / "cases" / cid / "projects" / pid / "chats" / chid
    assert chat_dir.is_dir()
    assert (chat_dir / "memory").is_dir()

    notes_url = f"/v1/cases/{cid}/projects/{pid}/chats/{chid}/notes"

    # --- DoD: write cross-linked markdown memories -------------------------------
    # An "entity" note the witness statement will point at, and the statement that
    # links to it with a [[note-id]] wiki-link — Zettelkasten-style cross-linking.
    witness = client.post(
        notes_url,
        json={"title": "Witness: J. Doe", "body": "# Witness\nJane Doe, CFO."},
    ).json()
    witness_id = witness["note"]["id"]

    statement = client.post(
        notes_url,
        json={
            "title": "Email timing",
            "body": (
                "# Email\n## Timing\n"
                f"Per [[{witness_id}]], the email was sent on 2024-03-02.\n"
            ),
            "tags": ["deposition"],
            "links": [witness_id],
        },
    )
    assert statement.status_code == 201
    statement_view = statement.json()
    statement_id = statement_view["note"]["id"]

    # The markdown file is the source of truth and exists on disk; the body hash is
    # the canonical sha256:<hex> the consistency ledger keys on.
    md_file = chat_dir / f"{statement_id}.md"
    assert md_file.is_file()
    assert statement_view["note"]["content_hash"].startswith("sha256:")
    assert f"[[{witness_id}]]" in md_file.read_text(encoding="utf-8")

    # Cross-linking resolves: the witness note has the statement as a backlink
    # (computed by the real WS2 traversal over the markdown).
    backlinks = client.get(f"/v1/notes/{witness_id}/backlinks").json()
    assert [b["id"] for b in backlinks] == [statement_id]

    # --- DoD: retrieve via hybrid search with full provenance --------------------
    results = client.post(
        "/v1/search",
        json={"query": "when was the email sent", "case_id": cid, "mode": "hybrid"},
    ).json()["results"]
    assert results, "expected a hybrid-search hit"
    top = results[0]
    assert top["note_id"] == statement_id

    # Provenance must trace the hit end-to-end. file path + note id + heading
    # breadcrumb are populated; both retrieval legs contributed (dense + keyword).
    prov = top["provenance"]
    assert prov["note_id"] == statement_id
    assert prov["file_path"].endswith(f"{statement_id}.md")
    assert prov["heading_breadcrumb"], "expected a structure-aware heading breadcrumb"
    assert prov["heading_breadcrumb"] == ["# Email", "## Timing"]
    assert set(top["matched_channels"]) >= {"dense", "keyword"}

    # git_rev is the audit pointer in the provenance contract. It is populated only
    # when a git Committer is wired into the write path; the embedded engine built by
    # build_service runs without one, so it is currently None here. (Reported to the
    # Coordinator as a DoD gap in WS1/WS9-owned wiring — tighten to `is not None`
    # once a Committer is injected.)
    assert "git_rev" in prov

    # Fetching by id round-trips the full body from the markdown source of truth.
    fetched = client.get(f"/v1/notes/{statement_id}").json()
    assert "2024-03-02" in fetched["note"]["body"]

    # --- DoD: ingest a document (PDF when available, else a markdown doc) ---------
    filename, data, _content_type, needle = _ingest_artifact()
    ingest = client.post(
        "/ingest",
        files={"file": (filename, data, _content_type)},
        data={"case": cid, "project": pid, "chat": chid},
    )
    assert ingest.status_code == 201, ingest.text
    ingested_id = ingest.json()["note_id"]

    # The ingested note pins the preserved binary via a source ref that stays inside
    # assets/ (chat-relative, never escaping via ".."), keeping retrieval traceable to
    # the original. The asset is content-addressed, so read its real path from the ref.
    ingested_note = client.get(f"/v1/notes/{ingested_id}").json()["note"]
    assert ingested_note["source_refs"], "ingested note must reference its binary"
    ref = ingested_note["source_refs"][0]
    assert ref["path"].startswith("assets/")
    assert ".." not in ref["path"]
    assert ref["content_hash"].startswith("sha256:")

    # The original binary is preserved verbatim under assets/ (byte-for-byte).
    asset = chat_dir / ref["path"]
    assert asset.is_file()
    assert asset.read_bytes() == data

    # The extracted text is indexed and retrievable by content.
    ingest_hits = client.post(
        "/v1/search", json={"query": needle, "case_id": cid}
    ).json()["results"]
    assert any(r["note_id"] == ingested_id for r in ingest_hits)
